"""Compare a v2 Type checkpoint with the frozen baseline on validation."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.run_type_v2_lexical import targets
from scripts.score_type_v2_round import (
    bagged_thresholds, group_bootstrap, metrics, read_json, saved_scores, write_json,
)
from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import dataset_rows


def run(baseline, candidate):
    runs = {"baseline": baseline, "candidate": candidate}
    baseline_config = read_json(baseline / "config.json")
    root = Path(baseline_config["dataset_root"])
    partition_path = Path(baseline_config["partition"])
    verify_release(root)
    partition_sha = file_sha256(partition_path)
    split_sha = file_sha256(root / "split_assignments.csv")
    partition = read_csv(partition_path)
    rows = dataset_rows(root, "validation")
    ids = [row["article_id"] for row in rows]
    if ids != [row["article_id"] for row in partition]:
        raise ValueError("Partition order differs from dataset")
    cal = np.array([row["partition"] == "calibration" for row in partition])
    sel = np.array([row["partition"] == "selection" for row in partition])
    groups = np.array([row["leakage_group_id"] for row in rows])
    if not np.all(cal | sel) or set(groups[cal]) & set(groups[sel]):
        raise ValueError("Invalid validation partition")
    truth = targets(rows)
    levels = np.array([row["source_level"] for row in rows])
    source_subsets = {level: sel & (levels == level) for level in np.unique(levels[sel])}
    predictions = {}
    report = {
        "partition_sha256": partition_sha,
        "split_sha256": split_sha,
        "calibration_rows": int(cal.sum()),
        "selection_rows": int(sel.sum()),
    }
    for name, directory in runs.items():
        config = read_json(directory / "config.json")
        if config["partition_sha256"] != partition_sha or config["split_sha256"] != split_sha:
            raise ValueError(f"Mismatched split or partition for {directory}")
        score_path = directory / "validation.npz"
        values = saved_scores(score_path, ids)
        cuts = bagged_thresholds(truth[cal], values[cal], groups[cal])
        predictions[name] = values[sel] >= cuts
        report[name] = {
            "directory": str(directory),
            "checkpoint_sha256": file_sha256(directory / "trainable.pt"),
            "scores_sha256": file_sha256(score_path),
            "thresholds": cuts.tolist(),
            "selection": metrics(truth[sel], values[sel], cuts),
            "selection_by_source_level": {
                level: metrics(truth[subset], values[subset], cuts)
                for level, subset in source_subsets.items()
            },
        }
    report["paired"] = group_bootstrap(
        truth[sel], predictions["baseline"], predictions["candidate"], groups[sel],
    )
    write_json(candidate / "matched_validation_comparison.json", report)
    for name in runs:
        result = report[name]["selection"]
        print(name, result["macro_f1"], result["per_label"]["misleading_presentation"], flush=True)
    print(report["paired"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args()
    run(args.baseline, args.candidate)
