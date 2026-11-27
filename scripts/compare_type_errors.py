"""Measure which baseline errors a candidate fixes or introduces."""

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from src.common.contracts import TYPES
from src.common.dataset import read_csv
from src.type_classification.features import dataset_rows


def compare(dataset, baseline, candidate, variant, output):
    partition = read_csv(baseline / "validation_partition.csv")
    rows = dataset_rows(dataset, "validation")
    ids = [row["article_id"] for row in partition]
    if ids != [row["article_id"] for row in rows]:
        raise ValueError("Validation IDs do not match the partition")
    use = np.asarray([row["partition"] == "selection" for row in partition])
    rows = [row for row, keep in zip(rows, use) if keep]
    true = np.asarray([[int(row["type_" + t]) for t in TYPES] for row in rows], dtype=bool)
    base_cut = json.loads((baseline / "comparison.json").read_text())["winner"]["thresholds"]
    before = np.load(baseline / "fusion-mlp-0-ensemble.npy")[use] >= base_cut
    cut = json.loads((candidate / "metrics.json").read_text())[variant]["thresholds"]
    with np.load(candidate / f"{variant}.npz") as saved:
        if saved["ids"].tolist() != ids:
            raise ValueError("Candidate prediction IDs do not match")
        after = saved["probabilities"][use] >= cut
    wrong_before, wrong_after = before != true, after != true
    fixed, introduced = wrong_before & ~wrong_after, ~wrong_before & wrong_after
    report = {}
    for j, label in enumerate(TYPES):
        residual_fp = after[:, j] & ~true[:, j]
        report[label] = {
            "fixed_fp": int((fixed[:, j] & ~true[:, j]).sum()),
            "fixed_fn": int((fixed[:, j] & true[:, j]).sum()),
            "introduced_fp": int((introduced[:, j] & ~true[:, j]).sum()),
            "introduced_fn": int((introduced[:, j] & true[:, j]).sum()),
            "still_wrong": int((wrong_before[:, j] & wrong_after[:, j]).sum()),
            "residual_fp_other_reference_type": {
                name: int((residual_fp & true[:, k]).sum())
                for k, name in enumerate(TYPES)
                if k != j
            },
        }
    output.mkdir(parents=True, exist_ok=False)
    payload = {
        "rows": int(use.sum()),
        "label_origin": "pseudo",
        "total_fixed": int(fixed.sum()),
        "total_introduced": int(introduced.sum()),
        "by_label": report,
    }
    (output / "transitions.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with (output / "transitions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["article_id", "source", "label", "direction", "error"])
        for direction, flags in [("fixed", fixed), ("introduced", introduced)]:
            for i, j in np.argwhere(flags):
                writer.writerow(
                    [
                        rows[i]["article_id"],
                        rows[i]["source"],
                        TYPES[j],
                        direction,
                        "FN" if true[i, j] else "FP",
                    ]
                )
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset-root", "baseline", "candidate", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--variant", choices=("shared_weights", "per_type_weights"), required=True)
    a = p.parse_args()
    compare(a.dataset_root, a.baseline, a.candidate, a.variant, a.output)
