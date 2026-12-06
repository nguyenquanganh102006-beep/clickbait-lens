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
from src.common.dataset import file_sha256, read_csv
from src.type_classification.features import dataset_rows


def load_run(directory, variant, ids):
    metrics = json.loads((directory / "metrics.json").read_text())
    selected = metrics[variant] if variant else metrics
    with np.load(directory / (f"{variant}.npz" if variant else "validation.npz")) as saved:
        if saved["ids"].tolist() != ids or not np.isfinite(saved["probabilities"]).all():
            raise ValueError(f"Invalid validation predictions in {directory}")
        return saved["probabilities"] >= selected["thresholds"]


def paired_delta(actual, before, after, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    totals = []
    for pred in (before, after):
        counts = np.zeros((len(unique), len(TYPES), 3), dtype=np.int32)
        np.add.at(
            counts, inverse, np.stack((actual & pred, ~actual & pred, actual & ~pred), axis=-1)
        )
        totals.append(counts)

    def macro(row_counts):
        tp, fp, fn = row_counts.T
        return float(np.mean(2 * tp / np.maximum(1, 2 * tp + fp + fn)))

    rng = np.random.default_rng(42)
    delta = []
    for _ in range(2000):
        sample = rng.integers(len(unique), size=len(unique))
        delta.append(macro(totals[1][sample].sum(0)) - macro(totals[0][sample].sum(0)))
    return {
        "delta": float(macro(totals[1].sum(0)) - macro(totals[0].sum(0))),
        "paired_group_percentile_95": np.percentile(delta, [2.5, 97.5]).tolist(),
        "groups": len(unique),
        "resamples": len(delta),
        "seed": 42,
    }


def compare(
    dataset, baseline, candidate, variant, output, partition_path=None, baseline_variant=None
):
    partition = read_csv(partition_path or baseline / "validation_partition.csv")
    rows = dataset_rows(dataset, "validation")
    ids = [row["article_id"] for row in partition]
    if ids != [row["article_id"] for row in rows]:
        raise ValueError("Validation IDs do not match the partition")
    use = np.asarray([row["partition"] == "selection" for row in partition])
    rows = [row for row, keep in zip(rows, use) if keep]
    true = np.asarray([[int(row["type_" + t]) for t in TYPES] for row in rows], dtype=bool)
    if partition_path:
        before = load_run(baseline, baseline_variant, ids)[use]
    else:
        base_cut = json.loads((baseline / "comparison.json").read_text())["winner"]["thresholds"]
        before = np.load(baseline / "fusion-mlp-0-ensemble.npy")[use] >= base_cut
    after = load_run(candidate, variant, ids)[use]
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
        "macro_f1_delta": paired_delta(
            true, before, after, [r["leakage_group_id"] for r, keep in zip(partition, use) if keep]
        ),
        "partition_sha256": file_sha256(partition_path or baseline / "validation_partition.csv"),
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
    p.add_argument("--variant", choices=("shared_weights", "per_type_weights"))
    p.add_argument("--baseline-variant", choices=("shared_weights", "per_type_weights"))
    p.add_argument("--partition", type=Path)
    a = p.parse_args()
    compare(
        a.dataset_root,
        a.baseline,
        a.candidate,
        a.variant,
        a.output,
        a.partition,
        a.baseline_variant,
    )
