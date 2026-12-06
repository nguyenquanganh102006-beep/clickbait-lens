"""Metrics and baselines for the dataset-v2 evaluation (numpy + scikit-learn only)."""

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

THRESHOLDS = np.arange(0.2, 0.8, 0.05)  # same grid as fit.py
MIN_SOURCE_N = 100


def best_threshold(y, p):
    return float(max(THRESHOLDS, key=lambda t: f1_score(y, p > t, zero_division=0)))


def summarize(y, p, thr):
    """Threshold-free metrics first: the clickbait rate differs between v1 and v2."""
    y, p = np.asarray(y).astype(int), np.asarray(p)
    out = {"n": int(len(y)), "pos_rate": float(y.mean()) if len(y) else None, "thr": float(thr)}
    if len(y) == 0 or y.min() == y.max():
        return out | {"f1": None, "macro": None, "prauc": None, "roc_auc": None, "prauc_lift": None}
    pred = p > thr
    out["f1"] = float(f1_score(y, pred, zero_division=0))
    out["macro"] = float(f1_score(y, pred, average="macro", zero_division=0))
    out["prauc"] = float(average_precision_score(y, p))
    out["roc_auc"] = float(roc_auc_score(y, p))
    out["prauc_lift"] = out["prauc"] / out["pos_rate"]
    return out


def per_source(y, p, thr, src, min_n=MIN_SOURCE_N):
    y, p, src = np.asarray(y).astype(int), np.asarray(p), np.asarray(src)
    rows = []
    for s in sorted(set(src.tolist())):
        m = src == s
        if m.sum() < min_n:
            continue
        ys, ps = y[m], p[m]
        pos, neg = int(ys.sum()), int((1 - ys).sum())
        rows.append(
            {
                "source": s,
                "n": int(m.sum()),
                "pos_rate": float(ys.mean()),
                "mean_prob": float(ps.mean()),
                "pred_pos_rate": float((ps > thr).mean()),
                "roc_auc": float(roc_auc_score(ys, ps)) if min(pos, neg) >= 20 else None,
            }
        )
    return rows


def source_only_scores(train_src, train_y, eval_src, k=20):
    """Clickbait rate per source from train, smoothed toward the global rate (weight k articles)."""
    train_src, train_y = np.asarray(train_src), np.asarray(train_y).astype(int)
    g = float(train_y.mean())
    rate = {}
    for s in set(train_src.tolist()):
        m = train_src == s
        rate[s] = (train_y[m].sum() + k * g) / (m.sum() + k)
    return np.array([rate.get(s, g) for s in np.asarray(eval_src).tolist()])
