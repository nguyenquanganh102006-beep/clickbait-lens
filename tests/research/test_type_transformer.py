"""Tests cho src/type_classification/transformer. Phần cần torch tự bỏ qua nếu máy không cài torch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

# CI research chỉ cài torch/numpy/PyYAML; bỏ qua cả file nếu máy không có pandas.
pd = pytest.importorskip("pandas")

from src.type_classification.labels import MASK_COLUMNS, TYPE_COLUMNS, TYPE_LABELS
from src.type_classification.transformer.run_utils import (
    finish_run,
    label_arrays,
    load_config,
    take_limit,
)
from src.type_classification.transformer.text import build_text_pairs
from src.type_classification.transformer.thresholds import (
    compare_strategies,
    tune_global,
    tune_per_label,
)

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "type_classification"


def _frame(n=8):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        row = {
            "article_id": f"id{i}",
            "split": ["train", "validation", "test"][i % 3],
            "title": f"Tiêu đề {i}",
            "lead": "Sapo" if i % 2 else "",
            "content_head": "Nội dung bài",
            "title_seg": f"Tiêu_đề {i}",
            "lead_seg": "Sapo" if i % 2 else "",
            "content_head_seg": "Nội_dung bài",
            "annotation_prompt_version": "v4.1",
            "clickbait_label": 1.0,
        }
        for column in TYPE_COLUMNS:
            row[column] = float(rng.integers(0, 2))
        for column in MASK_COLUMNS:
            row[column] = 1
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.loc[0, "mask_exaggeration"] = 0
    return frame


# ---------- text ----------


def test_build_text_pairs_modes():
    frame = _frame(2)
    a, b = build_text_pairs(frame, "title", segmented=False)
    assert a == ["Tiêu đề 0", "Tiêu đề 1"] and b is None
    a, b = build_text_pairs(frame, "full", segmented=True)
    assert a[0] == "Tiêu_đề 0"
    assert b == ["Nội_dung bài", "Sapo Nội_dung bài"]  # sapo rỗng thì bỏ, không thừa khoảng trắng
    with pytest.raises(KeyError, match="pyvi"):
        build_text_pairs(frame.drop(columns="title_seg"), "full", segmented=True)
    with pytest.raises(ValueError):
        build_text_pairs(frame, "image", segmented=False)


# ---------- thresholds ----------


def test_tune_per_label_finds_separating_threshold():
    y = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], dtype=float)
    p = np.array([[0.30, 0.1], [0.25, 0.2], [0.10, 0.9], [0.05, 0.4]])
    thr = tune_per_label(y, p)
    assert 0.10 < thr[0] <= 0.25  # chỉ ngưỡng trong (0.10, 0.25] tách đúng nhãn 0
    assert 0.40 < thr[1] <= 0.90
    assert 0.05 <= tune_global(y, p) <= 0.95


def test_tune_ignores_unknown_and_label_without_positive():
    y = np.array([[1, 0], [np.nan, 0], [0, 0]], dtype=float)
    p = np.array([[0.8, 0.9], [0.99, 0.9], [0.2, 0.9]])
    thr = tune_per_label(y, p)
    assert thr[1] == 0.5  # không có mẫu dương -> giữ 0.5


def test_compare_strategies_uses_val_only():
    rng = np.random.default_rng(1)
    y_val = rng.integers(0, 2, (50, 3)).astype(float)
    p_val = np.clip(y_val * 0.3 + rng.random((50, 3)) * 0.5, 0, 1)
    out = compare_strategies(y_val, p_val, y_val, p_val, labels=["a", "b", "c"])
    assert set(out) == {"fixed", "global", "per_label"}
    assert out["fixed"]["thresholds"] == [0.5, 0.5, 0.5]
    assert out["per_label"]["val"]["macro_f1"] >= out["fixed"]["val"]["macro_f1"]


# ---------- run_utils ----------


def test_all_configs_load():
    names = sorted(p.name for p in CONFIG_DIR.glob("*.yaml"))
    assert len(names) >= 8
    for path in CONFIG_DIR.glob("*.yaml"):
        cfg = load_config(path)
        assert cfg["exp_id"] == path.stem
        assert cfg["input"] in ("title", "full")


def test_label_arrays_and_take_limit():
    frame = _frame(9)
    y, mask = label_arrays(frame)
    assert np.isnan(y[0, 1]) and mask[0, 1] == 0
    small = take_limit(frame, 2, seed=0)
    assert small["split"].value_counts().max() == 2 and "split" in small.columns


def test_finish_run_writes_probs_and_results(tmp_path):
    frame = _frame(9)
    val, test = frame[frame.split == "validation"], frame[frame.split == "test"]
    rng = np.random.default_rng(0)
    p_val, p_test = rng.random((len(val), 5)), rng.random((len(test), 5))
    cfg = {"exp_id": "t_demo", "encoder": "x", "input": "full", "loss": {"name": "bce"}}
    for seed in (1, 2):
        finish_run(
            cfg,
            seed,
            tmp_path,
            val,
            p_val,
            test,
            p_test,
            {"method": "test", "best_epoch": 1, "history": []},
        )
    results = pd.read_csv(tmp_path / "results.csv")
    assert results["run"].tolist() == ["t_demo_s1", "t_demo_s2"]
    probs = pd.read_csv(tmp_path / "runs" / "t_demo_s1" / "probs_test.csv")
    assert [c for c in probs.columns if c.startswith("p_")] == [f"p_{n}" for n in TYPE_LABELS]
    metrics = json.loads(
        (tmp_path / "runs" / "t_demo_s1" / "metrics.json").read_text(encoding="utf-8")
    )
    assert len(metrics["per_label_thresholds"]) == 5


# ---------- losses (cần torch) ----------


def test_losses_respect_mask_and_shapes():
    torch = pytest.importorskip("torch")
    from src.type_classification.transformer.losses import build_loss

    logits = torch.tensor([[2.0, -1.0], [0.5, 3.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    full = torch.ones_like(targets)
    masked = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    for cfg in ({"name": "bce"}, {"name": "focal"}, {"name": "asl"}, {"name": "weighted_bce"}):
        loss_fn = build_loss(cfg, [4.0, 20.0])
        a, b = loss_fn(logits, targets, full), loss_fn(logits, targets, masked)
        assert a.ndim == 0 and torch.isfinite(a) and a > 0
        # đổi target ở ô bị mask không được làm đổi loss
        changed = targets.clone()
        changed[1, 1] = 0.0
        assert torch.allclose(b, loss_fn(logits, changed, masked))


def test_weighted_bce_caps_pos_weight():
    pytest.importorskip("torch")
    from src.type_classification.transformer.losses import build_loss

    loss_fn = build_loss({"name": "weighted_bce", "pos_weight_cap": 10.0}, [3.9, 20.3])
    assert loss_fn.pos_weight.tolist() == pytest.approx([3.9, 10.0])
