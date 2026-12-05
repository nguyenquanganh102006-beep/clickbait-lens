"""Offline tests for the dataset-v2 metrics helpers; synthetic data only."""

import numpy as np

from src.detection.multimodal.v2_metrics import (
    best_threshold,
    per_source,
    source_only_scores,
    summarize,
)


def test_summarize_perfect_and_degenerate():
    y = np.array([0, 0, 1, 1])
    s = summarize(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert s["prauc"] == 1.0 and s["roc_auc"] == 1.0 and s["f1"] == 1.0
    assert abs(s["prauc_lift"] - 2.0) < 1e-9  # base rate 0.5
    one = summarize(np.zeros(5), np.linspace(0, 1, 5), 0.5)
    assert one["prauc"] is None and one["n"] == 5  # single class: no ranking metrics


def test_source_only_smooths_and_falls_back_to_global():
    src = np.array(["a"] * 80 + ["b"] * 20)
    y = np.array([1] * 40 + [0] * 40 + [0] * 20)  # a: 0.5, b: 0.0, global 0.4
    p = source_only_scores(src, y, ["a", "b", "unseen"], k=20)
    assert p[2] == 0.4 and p[0] > p[2] > p[1] > 0  # b is pulled toward global, not 0


def test_per_source_min_n_and_best_threshold():
    rng = np.random.default_rng(0)
    src = np.array(["big"] * 200 + ["tiny"] * 10)
    y = rng.integers(0, 2, 210)
    p = np.clip(y * 0.4 + rng.random(210) * 0.6, 0, 1)
    rows = per_source(y, p, 0.5, src, min_n=100)
    assert [r["source"] for r in rows] == ["big"] and rows[0]["n"] == 200
    assert 0.2 <= best_threshold(y, p) < 0.8
