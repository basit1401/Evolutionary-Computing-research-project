import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _count_failures(failures_path: Optional[Path]) -> int:
    if not failures_path or not failures_path.exists():
        return 0
    with failures_path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def parse_checkpoint(
    checkpoint_dir: Path,
    run_id: str = "run_0",
    seed: Optional[int] = None,
    model_name: str = "unknown",
    failures_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Read a single OpenEvolve checkpoint directory without modifying OpenEvolve."""
    metadata_file = checkpoint_dir / "metadata.json"
    programs_dir = checkpoint_dir / "programs"

    metadata = _load_json(metadata_file) if metadata_file.exists() else {}
    program_files = sorted(programs_dir.glob("*.json")) if programs_dir.exists() else []

    scores: List[float] = []
    num_failed_programs = 0

    for pf in program_files:
        prog = _load_json(pf)
        metrics = prog.get("metrics", {}) or {}
        if metrics.get("runs_successfully", 1) == 0:
            num_failed_programs += 1
        score = metrics.get("combined_score")
        if isinstance(score, (int, float)):
            scores.append(float(score))

    island_feature_maps = metadata.get("island_feature_maps", [])
    if isinstance(island_feature_maps, list):
        map_elites_coverage = sum(len(m) for m in island_feature_maps if isinstance(m, dict))
    elif isinstance(island_feature_maps, dict):
        map_elites_coverage = len(island_feature_maps)
    else:
        map_elites_coverage = 0

    return {
        "run_id": run_id,
        "seed": seed,
        "model_name": model_name,
        "checkpoint": checkpoint_dir.name,
        "iteration": metadata.get("last_iteration", 0),
        "population_size": len(program_files),
        "best_score": max(scores) if scores else None,
        "mean_score": round(statistics.mean(scores), 6) if scores else None,
        "median_score": round(statistics.median(scores), 6) if scores else None,
        "std_score": round(statistics.pstdev(scores), 6) if len(scores) > 1 else 0.0,
        "map_elites_coverage": map_elites_coverage,
        "num_failed_programs": num_failed_programs,
        "num_trace_failures": _count_failures(failures_path),
    }


def log_run_checkpoints(
    run_output_dir: Path,
    out_dir: Path,
    run_id: str,
    seed: Optional[int] = None,
    model_name: str = "openai/gpt-oss-20b",
    failures_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Scan all checkpoints in an OpenEvolve output dir and write CSV + JSONL logs."""
    checkpoints_root = run_output_dir / "checkpoints"
    if not checkpoints_root.exists():
        raise FileNotFoundError(f"No checkpoints directory found at {checkpoints_root}")

    ckpt_dirs = sorted(
        (d for d in checkpoints_root.iterdir() if d.is_dir() and d.name.startswith("checkpoint_")),
        key=lambda d: int(d.name.split("_")[-1]) if d.name.split("_")[-1].isdigit() else 0,
    )

    rows: List[Dict[str, Any]] = []
    best_so_far: Optional[float] = None
    stagnation_count = 0

    for ckpt in ckpt_dirs:
        row = parse_checkpoint(
            ckpt,
            run_id=run_id,
            seed=seed,
            model_name=model_name,
            failures_path=failures_path,
        )
        score = row["best_score"]
        if score is not None and (best_so_far is None or score > best_so_far):
            best_so_far = score
            stagnation_count = 0
        else:
            stagnation_count += 1

        row["best_so_far"] = best_so_far
        row["stagnation_count"] = stagnation_count
        rows.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{run_id}_summary.csv"
    jsonl_path = out_dir / f"{run_id}_summary.jsonl"

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    return rows
