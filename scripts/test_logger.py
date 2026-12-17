import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evolog.logger import log_run_checkpoints


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ckpt = root / "checkpoints" / "checkpoint_5" / "programs"
        ckpt.mkdir(parents=True)

        # Known metadata
        (root / "checkpoints" / "checkpoint_5" / "metadata.json").write_text(
            json.dumps({"last_iteration": 5, "island_feature_maps": [{"c1": "p1", "c2": "p2"}]}),
            encoding="utf-8",
        )

        # 3 known programs: scores 0.0 (failed), 1.0, and 2.0
        known_programs = [
            {"id": "p0", "metrics": {"runs_successfully": 0, "combined_score": 0.0}},
            {"id": "p1", "metrics": {"runs_successfully": 1, "combined_score": 1.0}},
            {"id": "p2", "metrics": {"runs_successfully": 1, "combined_score": 2.0}},
        ]
        for prog in known_programs:
            (ckpt / f"{prog['id']}.json").write_text(json.dumps(prog), encoding="utf-8")

        out_dir = root / "logs"
        rows = log_run_checkpoints(
            run_output_dir=root,
            out_dir=out_dir,
            run_id="known_test",
            seed=42,
            model_name="test-model",
        )

        assert len(rows) == 1
        r = rows[0]
        assert r["iteration"] == 5
        assert r["population_size"] == 3
        assert r["best_score"] == 2.0
        assert r["mean_score"] == 1.0
        assert r["median_score"] == 1.0
        assert r["map_elites_coverage"] == 2
        assert r["num_failed_programs"] == 1
        assert r["stagnation_count"] == 0

        print("PASS: evolog logger matched all known test values!")
        print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
