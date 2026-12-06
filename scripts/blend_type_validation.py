"""Fit a cross-encoder ensemble on calibration and score the fixed selection rows."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from scripts.optimize_type_macro import calibrate, f1_columns
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv
from src.type_classification.features import dataset_rows


def blend(dataset, partition_path, base, inputs, output):
    partition = read_csv(partition_path)
    ids = [r["article_id"] for r in partition]
    records = dataset_rows(dataset, "validation")
    if ids != [r["article_id"] for r in records]:
        raise ValueError("Partition is out of order")
    true = np.asarray([[int(r["type_" + t]) for t in TYPES] for r in records], dtype=bool)
    cal = np.asarray([r["partition"] == "calibration" for r in partition])
    raw = [np.load(base)]
    for path in inputs:
        with np.load(path) as source:
            if source["ids"].tolist() != ids:
                raise ValueError(f"Out-of-order predictions: {path}")
            raw.append(source["probabilities"])
    if any(p.shape != true.shape or not np.isfinite(p).all() for p in raw):
        raise ValueError("Invalid predictions")
    calibration_scores = [np.sort(p[cal], axis=0) for p in raw]
    ranks = [
        np.column_stack(
            [
                np.searchsorted(reference[:, j], p[:, j], side="right") / cal.sum()
                for j in range(len(TYPES))
            ]
        )
        for p, reference in zip(raw, calibration_scores)
    ]
    # Keep the grid small: individual models and a few base/encoder blends.
    recipes = [(1.0, *([0.0] * len(inputs)))]
    for i in range(1, len(raw)):
        for weight in (0.25, 0.5, 0.75, 1.0):
            recipe = [1 - weight] + [0.0] * len(inputs)
            recipe[i] = weight
            recipes.append(tuple(recipe))
    recipes.append(tuple([1.0 / len(raw)] * len(raw)))
    # Encoders can complement each other without the original ensemble.
    for left, right in combinations(range(1, len(raw)), 2):
        recipes.append(tuple(0.5 if i in (left, right) else 0.0 for i in range(len(raw))))
    combos = [(w, sum(weight * rank for weight, rank in zip(w, ranks))) for w in recipes]
    scores = []
    for weights, values in combos:
        cut = calibrate(true[cal], values[cal])
        f1 = f1_columns(true[cal], values[cal] >= cut)
        scores.append((weights, values, cut, f1))
    global_mix = max(scores, key=lambda r: r[3].mean())
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "calibration_scores.npz", scores=np.stack(calibration_scores))
    winners = np.argmax([r[3] for r in scores], axis=0)
    label_values = np.column_stack([scores[i][1][:, j] for j, i in enumerate(winners)])
    label_cuts = np.asarray([scores[i][2][j] for j, i in enumerate(winners)])
    report = {
        "split": "validation_selection",
        "label_origin": "pseudo",
        "calibration_rows": int(cal.sum()),
        "selection_rows": int((~cal).sum()),
        "provenance": [{"path": str(p), "sha256": file_sha256(p)} for p in [base, *inputs]],
        "partition_sha256": file_sha256(partition_path),
    }
    for name, values, cuts, weights in [
        ("shared_weights", global_mix[1], global_mix[2], [global_mix[0]] * len(TYPES)),
        ("per_type_weights", label_values, label_cuts, [scores[i][0] for i in winners]),
    ]:
        f1 = f1_columns(true[~cal], values[~cal] >= cuts)
        report[name] = {
            "selection_macro_f1": float(f1.mean()),
            "selection_per_label": dict(zip(TYPES, f1.tolist())),
            "weights": weights,
            "thresholds": cuts.tolist(),
        }
        np.savez(output / f"{name}.npz", probabilities=values, ids=ids)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--partition", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--encoders", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    blend(a.dataset_root, a.partition, a.base, a.encoders, a.output)
