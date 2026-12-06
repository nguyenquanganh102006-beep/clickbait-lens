"""Numpy-only helpers for the tc branch (no torch, no sklearn)."""

import numpy as np

from src.common.metrics import classification_metrics

CLASSES = [0, 1, 2]


def average_precision(y_true, score):
    """PR-AUC as average precision. Returns None when there is no positive sample."""
    y = np.asarray(y_true).astype(bool)
    if y.sum() == 0:
        return None
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    hits = y[order]
    precision = np.cumsum(hits) / (np.arange(len(hits)) + 1)
    return float(precision[hits].mean())


def class_weights(y, alpha=0.5):
    """(N / (3 * n_c)) ** alpha over valid labels; alpha=0.5 is a softened inverse frequency."""
    y = np.asarray(y)
    counts = np.bincount(y[y >= 0], minlength=3).astype(np.float64)
    return ((counts.sum() / (3.0 * np.maximum(counts, 1.0))) ** alpha).astype(np.float32)


def trivial_macro_f1(y):
    """Macro-F1 (3 classes) of predicting Consistent for everything: the bar to beat."""
    y = np.asarray(y)
    y = y[y >= 0]
    return classification_metrics(y, np.zeros_like(y), CLASSES)["macro_f1"]


def tune_offsets(logits, y, lo=-3.0, hi=6.0, step=0.25):
    """Choose additive logit offsets for classes 1 and 2 (Consistent stays at 0) that maximise
    3-class macro-F1 on VALIDATION. Ties go to the smallest offsets. Returns (f1, b1, b2).

    Offsets live inside the model (buffer), so metrics.json and predictions.jsonl, which both
    use argmax, always agree. With few minority samples this overfits validation a little."""
    logits = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y)
    keep = y >= 0
    lg, yy = logits[keep], y[keep]
    grid = sorted(np.arange(lo, hi + 1e-9, step).tolist(), key=abs)
    best = (-1.0, 0.0, 0.0)
    for b1 in grid:
        for b2 in grid:
            pred = (lg + np.array([0.0, b1, b2])).argmax(1)
            f1 = classification_metrics(yy, pred, CLASSES)["macro_f1"]
            if f1 > best[0]:
                best = (f1, b1, b2)
    return best
