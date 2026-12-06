"""Multi-label metrics shared by the whole branch (numpy only, no sklearn needed).

Conventions
- y_true: (n, K) with 1 / 0 / NaN. NaN = unknown label -> excluded for that label.
- probs:  (n, K) probabilities in [0, 1], column order = labels.TYPE_LABELS.
- thresholds: float or (K,) array; prediction = probs >= threshold.
- Sample-level metrics (Hamming, exact match) use only rows where all K labels are known.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .labels import TYPE_LABELS


def _as_arrays(y_true, probs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(probs, dtype="float64")
    if y.shape != p.shape or y.ndim != 2:
        raise ValueError(f"y_true {y.shape} và probs {p.shape} phải cùng dạng (n, K)")
    known = ~np.isnan(y)
    return np.nan_to_num(y, nan=0.0).astype(int), p, known


def _f1(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def average_precision(y: np.ndarray, scores: np.ndarray) -> float:
    """AP for one label (area under the step PR curve, same definition as sklearn)."""
    y = np.asarray(y, dtype=int)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores), kind="mergesort")
    y_sorted = y[order]
    s_sorted = np.asarray(scores)[order]
    # Evaluate only at the last index of each tied score block.
    distinct = np.r_[np.where(np.diff(s_sorted))[0], len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (distinct + 1) - tps
    precision = tps / (tps + fps)
    recall = tps / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def multilabel_report(
    y_true,
    probs,
    thresholds: float | Sequence[float] = 0.5,
    labels: Sequence[str] = TYPE_LABELS,
    detection_probs: Sequence[float] | None = None,
    detection_threshold: float = 0.5,
) -> dict:
    """Return micro/macro F1, per-label P/R/F1/AP/support, Hamming, exact match, mAP.

    If detection_probs is given, also report the Detection–Type logic violation rate:
    share of rows with at least one predicted type while detection is predicted 0.
    """
    y, p, known = _as_arrays(y_true, probs)
    k = y.shape[1]
    if len(labels) != k:
        raise ValueError("Số nhãn không khớp số cột")
    thr = np.broadcast_to(np.asarray(thresholds, dtype="float64"), (k,))
    pred = (p >= thr).astype(int)

    per_label = {}
    tp_sum = fp_sum = fn_sum = 0.0
    f1s, aps = [], []
    for j, name in enumerate(labels):
        m = known[:, j]
        yt, yp = y[m, j], pred[m, j]
        tp = float(((yt == 1) & (yp == 1)).sum())
        fp = float(((yt == 0) & (yp == 1)).sum())
        fn = float(((yt == 1) & (yp == 0)).sum())
        precision, recall, f1 = _f1(tp, fp, fn)
        ap = average_precision(yt, p[m, j])
        per_label[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ap": ap,
            "support_pos": int(yt.sum()),
            "n_known": int(m.sum()),
            "threshold": float(thr[j]),
        }
        tp_sum, fp_sum, fn_sum = tp_sum + tp, fp_sum + fp, fn_sum + fn
        f1s.append(f1)
        if not np.isnan(ap):
            aps.append(ap)

    micro_p, micro_r, micro_f1 = _f1(tp_sum, fp_sum, fn_sum)
    full_rows = known.all(axis=1)
    if full_rows.any():
        hamming = float((y[full_rows] != pred[full_rows]).mean())
        exact = float((y[full_rows] == pred[full_rows]).all(axis=1).mean())
    else:
        hamming = exact = float("nan")

    report = {
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_f1": float(np.mean(f1s)),
        "mAP": float(np.mean(aps)) if aps else float("nan"),
        "hamming_loss": hamming,
        "exact_match": exact,
        "n_rows": int(y.shape[0]),
        "n_full_rows": int(full_rows.sum()),
        "per_label": per_label,
    }
    if detection_probs is not None:
        det = np.asarray(detection_probs, dtype="float64") >= detection_threshold
        report["logic_violation_rate"] = float((pred.any(axis=1) & ~det).mean())
    return report


def flatten_report(report: dict, prefix: str = "") -> dict:
    """One flat dict (for a results.csv row): micro_f1, ..., f1_curiosity_gap, ..."""
    flat = {f"{prefix}{k}": v for k, v in report.items() if k != "per_label"}
    for name, stats in report["per_label"].items():
        for key in ("precision", "recall", "f1", "ap", "threshold"):
            flat[f"{prefix}{key}_{name}"] = stats[key]
    return flat
