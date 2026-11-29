"""Train and evaluate one fusion configuration on cached embeddings.

Rules kept from the shared contract: normalization is fit on train only,
early stopping and the decision threshold use validation only, and the test
split is only scored once at the end (diagnostic while it is pseudo-labelled).
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from torch import nn

from .heads import ConcatHead, GatedFusion

THRESHOLDS = np.arange(0.2, 0.8, 0.05)


def _standardize(a, train_idx):
    a = torch.as_tensor(np.asarray(a), dtype=torch.float32)
    return (a - a[train_idx].mean(0)) / (a[train_idx].std(0) + 1e-6)


def _best_threshold(y_val, p_val):
    return float(max(THRESHOLDS, key=lambda t: f1_score(y_val, p_val > t)))


def _report(y_test, p_test, thr):
    pred = p_test > thr
    return {
        "f1": float(f1_score(y_test, pred)),
        "macro": float(f1_score(y_test, pred, average="macro")),
        "prauc": float(average_precision_score(y_test, p_test)),
        "thr": float(thr),
    }


def _fit_late(names, feats, y, tr, va, te, seed):
    """Late fusion: one linear head per modality, logits combined by LR fit on validation."""
    tr_t = torch.as_tensor(tr, dtype=torch.long)
    lv, lt = [], []
    for n in names:
        a = _standardize(feats[n], tr_t).numpy()
        clf = LogisticRegression(
            C=0.05, max_iter=300, class_weight="balanced", random_state=seed
        ).fit(a[tr], y[tr])
        lv.append(clf.decision_function(a[va]))
        lt.append(clf.decision_function(a[te]))
    lv, lt = np.stack(lv, 1), np.stack(lt, 1)
    comb = LogisticRegression(C=1.0, class_weight="balanced").fit(lv, y[va])
    pv, pt = comb.predict_proba(lv)[:, 1], comb.predict_proba(lt)[:, 1]
    thr = _best_threshold(y[va], pv)
    out = _report(y[te], pt, thr)
    out.update(pt=pt, combiner_weights=comb.coef_[0].tolist())
    return out


def fit_predict(
    fusion,
    feats,
    y,
    tr,
    va,
    te,
    seed,
    *,
    epochs=40,
    hidden=512,
    dropout=0.3,
    lr=1e-3,
    weight_decay=1e-2,
    batch_size=256,
    patience=5,
):
    """feats: {name: (N, d) array}; y: (N,) 0/1; tr/va/te: index arrays into N.

    fusion in {"concat", "gated", "late"}. Returns metrics plus test probabilities `pt`
    (and gate weights `gate` for "gated").
    """
    names = list(feats)
    y = np.asarray(y).astype(int)
    tr, va, te = (np.asarray(i) for i in (tr, va, te))
    if fusion == "late":
        return _fit_late(names, feats, y, tr, va, te, seed)

    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_t, va_t, te_t = (torch.as_tensor(i, dtype=torch.long) for i in (tr, va, te))
    X = [_standardize(feats[n], tr_t) for n in names]
    dims = [x.shape[1] for x in X]
    yt = torch.tensor(y, dtype=torch.float32)
    net = (ConcatHead if fusion == "concat" else GatedFusion)(dims, hidden, dropout)
    pos_weight = (yt[tr_t] == 0).sum() / (yt[tr_t] == 1).sum()
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=weight_decay)

    def logits(idx):
        return net([x[idx] for x in X])

    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        net.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for i in range(0, len(perm), batch_size):
            b = perm[i : i + batch_size]
            opt.zero_grad()
            lossf(logits(b), yt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.sigmoid(logits(va_t)).numpy()
        f1 = max(f1_score(y[va], pv > t) for t in THRESHOLDS)
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pv = torch.sigmoid(logits(va_t)).numpy()
        pt = torch.sigmoid(logits(te_t)).numpy()
    thr = _best_threshold(y[va], pv)
    out = _report(y[te], pt, thr)
    out["pt"] = pt
    if fusion == "gated":
        out["gate"] = net.gate_weights([x[te_t] for x in X]).numpy()
    return out
