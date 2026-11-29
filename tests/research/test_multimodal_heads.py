"""Offline tests for the multimodal fusion heads; synthetic data only."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from src.detection.multimodal.fit import fit_predict  # noqa: E402
from src.detection.multimodal.heads import ConcatHead, GatedFusion  # noqa: E402


def _data(n=240, d=8, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    feats = {k: rng.normal(size=(n, d)) + y[:, None] * 0.8 for k in ("a", "b", "c")}
    idx = rng.permutation(n)
    return feats, y, idx[:160], idx[160:200], idx[200:]


def test_heads_return_logits_shape_and_gate_sums_to_one():
    xs = [torch.randn(5, 8) for _ in range(3)]
    assert ConcatHead([8, 8, 8], 16)(xs).shape == (5,)
    g = GatedFusion([8, 8, 8], 16)
    assert g(xs).shape == (5,)
    assert torch.allclose(g.gate_weights(xs).sum(-1), torch.ones(5), atol=1e-5)


@pytest.mark.parametrize("fusion", ["concat", "gated", "late"])
def test_fit_predict_runs_and_is_reproducible(fusion):
    feats, y, tr, va, te = _data()
    kw = dict(epochs=3, hidden=16, batch_size=64)
    r1 = fit_predict(fusion, feats, y, tr, va, te, 0, **kw)
    r2 = fit_predict(fusion, feats, y, tr, va, te, 0, **kw)
    assert r1["pt"].shape == (len(te),)
    assert 0 <= r1["prauc"] <= 1 and 0 <= r1["macro"] <= 1
    assert np.allclose(r1["pt"], r2["pt"])


def test_signal_beats_chance():
    feats, y, tr, va, te = _data()
    r = fit_predict("late", feats, y, tr, va, te, 0)
    assert r["prauc"] > y[te].mean()
