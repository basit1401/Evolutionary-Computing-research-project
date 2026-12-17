import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evolog.logger import log_run_checkpoints


def find_latest_checkpoint(output_dir: Path) -> Optional[Path]:
    """Return the highest-numbered checkpoint directory, or None."""
    ckpt_root = output_dir / "checkpoints"
    if not ckpt_root.exists():
        return None
    ckpts = [
        d for d in ckpt_root.iterdir()
        if d.is_dir() and d.name.startswith("checkpoint_") and d.name.split("_")[-1].isdigit()
    ]
    if not ckpts:
        return None
    return max(ckpts, key=lambda d: int(d.name.split("_")[-1]))


def run_single(
    openevolve_dir: Path,
    problem_dir: Path,
    config_path: Path,
    out_root: Path,
    log_root: Path,
    seed: int,
    iterations: int,
    model_name: str,
    resume: bool = True,
) -> Dict:
    run_id = f"{problem_dir.name}_seed{seed}"
    run_out = out_root / run_id
    run_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(openevolve_dir / "openevolve-run.py"),
        str(problem_dir / "initial_program.py"),
        str(problem_dir / "evaluator.py"),
        "--config", str(config_path),
        "--iterations", str(iterations),
        "--output", str(run_out),
    ]

    latest_ckpt = find_latest_checkpoint(run_out) if resume else None
    if latest_ckpt:
        cmd.extend(["--checkpoint", str(latest_ckpt)])
        print(f"[{run_id}] Resuming from {latest_ckpt.name}")
    else:
        print(f"[{run_id}] Starting fresh run (seed={seed}, iterations={iterations})")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"

    proc = subprocess.run(cmd, env=env, capture_output=False)
    status = "ok" if proc.returncode == 0 else f"failed_rc_{proc.returncode}"

    # Automatically parse checkpoints with our standalone evolog logger
    try:
        rows = log_run_checkpoints(
            run_output_dir=run_out,
            out_dir=log_root,
            run_id=run_id,
            seed=seed,
            model_name=model_name,
        )
        logged = len(rows)
    except FileNotFoundError:
        logged = 0

    return {"run_id": run_id, "seed": seed, "status": status, "checkpoints_logged": logged}


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch launcher for OpenEvolve runs with auto-resume.")
    parser.add_argument("--openevolve-dir", type=Path, default=Path("../openevolve"))
    parser.add_argument("--problem-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("results/raw"))
    parser.add_argument("--log-root", type=Path, default=Path("results/logs"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1, help="Number of runs in parallel")
    parser.add_argument("--model-name", type=str, default="openai/gpt-oss-20b")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                run_single,
                args.openevolve_dir.resolve(),
                args.problem_dir.resolve(),
                args.config.resolve(),
                args.out_root.resolve(),
                args.log_root.resolve(),
                seed,
                args.iterations,
                args.model_name,
                not args.no_resume,
            )
            for seed in args.seeds
        ]
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            results.append(res)
            print(f"[{res['run_id']}] Finished -> {res}")

    summary_file = args.log_root / "batch_status.json"
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved batch summary to {summary_file}")


if __name__ == "__main__":
    main()
