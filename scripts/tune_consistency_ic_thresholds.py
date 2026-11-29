from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.metrics import classification_metrics

LABEL_MAP = {"Consistent": 0, "Inconsistent": 1, "Insufficient Evidence": 2}


def _roc_auc(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact rank-based ROC-AUC for binary targets."""
    pos = int((y_bin == 1).sum())
    neg = int((y_bin == 0).sum())
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    rank_sum_pos = ranks[y_bin == 1].sum()
    return float((rank_sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


def _pr_auc(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact Average Precision (PR-AUC) for binary targets."""
    pos = int((y_bin == 1).sum())
    if pos == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_bin[order]
    tp = np.cumsum(y_sorted == 1)
    precisions = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(precisions[y_sorted == 1].sum() / pos)


def _load_labels(dataset_root: Path) -> dict[str, int]:
    csv.field_size_limit(10_000_000)
    labels: dict[str, int] = {}
    with (dataset_root / "data.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            val = row.get("consistency_ic", "")
            if val in LABEL_MAP:
                labels[row["article_id"]] = LABEL_MAP[val]
    return labels


def _load_probs(pred_path: Path, labels: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    y_list: list[int] = []
    p_list: list[list[float]] = []
    with pred_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            aid = row["article_id"]
            if aid not in labels:
                continue
            y_list.append(labels[aid])
            p_list.append(row["outputs"]["consistency"]["ic"]["probabilities"])
    return np.asarray(y_list, dtype=np.int64), np.asarray(p_list, dtype=np.float64)


def _predict_with_multipliers(probs: np.ndarray, w1: float, w2: float) -> np.ndarray:
    scaled = probs * np.array([1.0, w1, w2], dtype=np.float64)
    return scaled.argmax(axis=1)


def _summarize_split(y: np.ndarray, probs: np.ndarray, w1: float, w2: float) -> dict:
    preds = _predict_with_multipliers(probs, w1, w2)
    m = classification_metrics(y, preds, [0, 1, 2])
    return {
        "n": int(len(y)),
        "multipliers": [1.0, round(w1, 4), round(w2, 4)],
        "accuracy": round(float(m["accuracy"]), 4),
        "macro_f1": round(float(m["macro_f1"]), 4),
        "f1_consistent": round(float(m["per_class"]["0"]["f1"]), 4),
        "f1_inconsistent": round(float(m["per_class"]["1"]["f1"]), 4),
        "f1_insufficient": round(float(m["per_class"]["2"]["f1"]), 4),
        "roc_auc_inconsistent": round(_roc_auc((y == 1).astype(int), probs[:, 1]) or 0.0, 4),
        "pr_auc_inconsistent": round(_pr_auc((y == 1).astype(int), probs[:, 1]) or 0.0, 4),
        "roc_auc_insufficient": round(_roc_auc((y == 2).astype(int), probs[:, 2]) or 0.0, 4),
        "pr_auc_insufficient": round(_pr_auc((y == 2).astype(int), probs[:, 2]) or 0.0, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ROC/PR-AUC diagnostic and val threshold tuning.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-root", required=True)
    args = parser.parse_args()

    res_dir = ROOT / "results" / args.run_id
    val_pred_path = res_dir / "predictions.jsonl"
    test_pred_path = res_dir / "test_predictions.jsonl"
    if not val_pred_path.exists():
        raise FileNotFoundError(f"Missing validation predictions: {val_pred_path}")

    labels = _load_labels(Path(args.dataset_root))
    y_val, p_val = _load_probs(val_pred_path, labels)

    val_default = _summarize_split(y_val, p_val, 1.0, 1.0)

    # Grid search multipliers strictly on validation
    grid = np.geomspace(0.25, 25.0, 45)
    best_f1 = -1.0
    best_w = (1.0, 1.0)
    for w1 in grid:
        for w2 in grid:
            preds = _predict_with_multipliers(p_val, float(w1), float(w2))
            f1 = classification_metrics(y_val, preds, [0, 1, 2])["macro_f1"]
            if f1 is not None and f1 > best_f1:
                best_f1 = float(f1)
                best_w = (float(w1), float(w2))

    val_tuned = _summarize_split(y_val, p_val, best_w[0], best_w[1])
    report = {
        "run_id": args.run_id,
        "validation_default": val_default,
        "validation_tuned": val_tuned,
    }

    if test_pred_path.exists():
        y_test, p_test = _load_probs(test_pred_path, labels)
        report["test_default"] = _summarize_split(y_test, p_test, 1.0, 1.0)
        report["test_with_val_multipliers"] = _summarize_split(y_test, p_test, best_w[0], best_w[1])

    out_path = res_dir / "threshold_tuning.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
