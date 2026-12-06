"""Fit regularized cross-label stacking on calibration with OOF thresholds."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.optimize_type_macro import calibrate, f1_columns
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv
from src.type_classification.features import dataset_rows


def stack(dataset, partition_file, base, encoders, output):
    partition = read_csv(partition_file)
    ids = [r["article_id"] for r in partition]
    articles = dataset_rows(dataset, "validation")
    if ids != [r["article_id"] for r in articles]:
        raise ValueError("Partition does not match validation IDs")
    cal = np.array([r["partition"] == "calibration" for r in partition])
    group = np.array([r["leakage_group_id"] for r in partition])
    if set(group[cal]) & set(group[~cal]):
        raise ValueError("Calibration and selection share leakage groups")
    y = np.array([[int(row[f"type_{t}"]) for t in TYPES] for row in articles], dtype=bool)
    arrays = [np.load(base)]
    for path in encoders:
        with np.load(path) as bundle:
            if bundle["ids"].tolist() != ids:
                raise ValueError(f"Out of order: {path}")
            arrays.append(bundle["probabilities"])
    if any(a.shape != y.shape or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Malformed probabilities")
    prob = np.clip(np.stack(arrays, axis=1), 1e-5, 1 - 1e-5)
    logits = np.log(prob / (1 - prob))
    x_cal, y_cal = logits[cal], y[cal]
    folds = list(GroupKFold(5).split(x_cal, y_cal, group[cal]))
    candidates = []

    def features(values, index, cross_label):
        return values.reshape(len(values), -1) if cross_label else values[:, :, index]

    def model(strength):
        return make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=300))

    for cross_label in (False, True):
        for strength in (0.01, 0.1, 1):
            oof = np.empty(y_cal.shape, dtype=float)
            for j in range(len(TYPES)):
                values = features(x_cal, j, cross_label)
                for fit, hold in folds:
                    fitted = model(strength).fit(values[fit], y_cal[fit, j])
                    oof[hold, j] = fitted.predict_proba(values[hold])[:, 1]
            cuts = calibrate(y_cal, oof)
            score = f1_columns(y_cal, oof >= cuts).mean()
            candidates.append(
                {
                    "C": strength,
                    "cross_label": cross_label,
                    "thresholds": cuts.tolist(),
                    "calibration_oof_macro_f1": float(score),
                }
            )
    winner = max(candidates, key=lambda state: state["calibration_oof_macro_f1"])
    models, probabilities = [], np.empty(y.shape, dtype=float)
    for j in range(len(TYPES)):
        values = features(logits, j, winner["cross_label"])
        fitted = model(winner["C"]).fit(values[cal], y_cal[:, j])
        probabilities[:, j] = fitted.predict_proba(values)[:, 1]
        models.append(fitted)
    f1 = f1_columns(y[~cal], probabilities[~cal] >= winner["thresholds"])
    winner.update(
        selection_macro_f1=float(f1.mean()), selection_per_label=dict(zip(TYPES, f1.tolist()))
    )
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "validation.npz", ids=ids, probabilities=probabilities)
    joblib.dump(
        {"models": models, "config": winner, "input_order": [str(p) for p in [base, *encoders]]},
        output / "stack.joblib",
    )
    report = {
        "winner": winner,
        "candidates": candidates,
        "split": "validation_selection",
        "label_origin": "pseudo",
        "selection_rows": int((~cal).sum()),
        "partition_sha256": file_sha256(partition_file),
        "inputs": {str(p): file_sha256(p) for p in [base, *encoders]},
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(winner), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("dataset-root", "partition", "base", "output"):
        parser.add_argument("--" + argument, required=True, type=Path)
    parser.add_argument("--encoders", required=True, nargs="+", type=Path)
    args = parser.parse_args()
    stack(args.dataset_root, args.partition, args.base, args.encoders, args.output)
