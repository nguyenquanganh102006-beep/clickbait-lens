"""T2.5 – Chọn ngưỡng trên validation, áp lên test (numpy, chạy CPU được).

Ba chiến lược:
  fixed     : 0.5 cho mọi nhãn
  global    : một ngưỡng chung, tối đa Macro-F1 trên val
  per_label : mỗi nhãn một ngưỡng, tối đa F1 của nhãn đó trên val
Hoà điểm -> chọn ngưỡng gần 0.5 nhất (ổn định hơn).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.type_classification.labels import TYPE_LABELS
from src.type_classification.metrics import multilabel_report

GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def _f1_curve(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """F1 của một nhãn tại từng ngưỡng trong grid (y, p đã bỏ dòng chưa biết)."""
    pred = p[None, :] >= grid[:, None]  # (T, n)
    pos = y[None, :] == 1
    tp = (pred & pos).sum(1)
    fp = (pred & ~pos).sum(1)
    fn = (~pred & pos).sum(1)
    denom = 2 * tp + fp + fn
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)


def _best(grid: np.ndarray, scores: np.ndarray) -> float:
    best = scores.max()
    candidates = grid[np.isclose(scores, best)]
    return float(candidates[np.argmin(np.abs(candidates - 0.5))])


def tune_per_label(y_true, probs, grid: np.ndarray = GRID) -> np.ndarray:
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(probs, dtype="float64")
    out = np.full(y.shape[1], 0.5)
    for j in range(y.shape[1]):
        known = ~np.isnan(y[:, j])
        if known.any() and (y[known, j] == 1).any():
            out[j] = _best(grid, _f1_curve(y[known, j].astype(int), p[known, j], grid))
    return out


def tune_global(y_true, probs, grid: np.ndarray = GRID) -> float:
    y = np.asarray(y_true, dtype="float64")
    p = np.asarray(probs, dtype="float64")
    curves = []
    for j in range(y.shape[1]):
        known = ~np.isnan(y[:, j])
        curves.append(_f1_curve(y[known, j].astype(int), p[known, j], grid))
    return _best(grid, np.mean(curves, axis=0))


def compare_strategies(
    y_val, p_val, y_test, p_test, labels: Sequence[str] = TYPE_LABELS, grid: np.ndarray = GRID
) -> dict[str, dict]:
    """{strategy: {"thresholds": [...], "val": report, "test": report}}. Ngưỡng chỉ học từ val."""
    k = np.asarray(y_val).shape[1]
    strategies = {
        "fixed": np.full(k, 0.5),
        "global": np.full(k, tune_global(y_val, p_val, grid)),
        "per_label": tune_per_label(y_val, p_val, grid),
    }
    return {
        name: {
            "thresholds": thr.round(2).tolist(),
            "val": multilabel_report(y_val, p_val, thr, labels),
            "test": multilabel_report(y_test, p_test, thr, labels),
        }
        for name, thr in strategies.items()
    }
