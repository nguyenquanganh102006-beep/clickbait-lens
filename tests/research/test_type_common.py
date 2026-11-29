"""Tests for src/type_classification and the Type data preparation (synthetic data, no real dataset)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

# CI research chỉ cài torch/numpy/PyYAML; bỏ qua cả file nếu máy không có pandas.
pd = pytest.importorskip("pandas")

from src.type_classification.data import (
    DataCheckError,
    check_label_logic,
    load_labeled_data,
    load_splits,
)
from src.type_classification.labels import TYPE_COLUMNS, TYPE_LABELS
from src.type_classification.metrics import average_precision, flatten_report, multilabel_report
from src.type_classification.transformer import prepare_data


# ---------- synthetic dataset ----------


def _row(aid, det, types, mask=None, prompt="v4.1"):
    row = {
        "article_id": aid,
        "title": f"Tiêu đề {aid}",
        "lead": "Sapo ngắn",
        "content": " ".join(f"w{i}" for i in range(30)),
        "clickbait_label": det,
        "label_mask_json": json.dumps(mask) if mask is not None else "",
        "annotation_prompt_version": prompt,
        "annotation_model": "m",
        "category_normalized": "Thời sự",
        "duplicate_group_id": "",
        "source": "x.vn",
    }
    for column, value in zip(TYPE_COLUMNS, types):
        row[column] = value
    return row


@pytest.fixture()
def dataset(tmp_path):
    rows = [
        _row("a1", "1", ["1", "1", "0", "0", "0"]),
        _row("a2", "0", ["0", "0", "0", "0", "0"]),
        _row("a3", "1", ["0", "0", "1", "0", "0"], prompt="fast"),
        _row("a4", "0", ["0", "0", "0", "0", "0"], mask={"exaggeration": False}),
        _row("a5", "1", ["0", "0", "0", "1", "1"]),
        _row("a6", "0", ["0", "0", "0", "0", ""]),
        _row("extra", "", ["", "", "", "", ""]),  # not in any split
    ]
    data_csv = tmp_path / "data.csv"
    pd.DataFrame(rows).to_csv(data_csv, index=False, encoding="utf-8-sig")
    splits = tmp_path / "splits"
    splits.mkdir()
    layout = {"train": ["a1", "a2", "a3", "a4"], "validation": ["a5"], "test": ["a6"]}
    for name, ids in layout.items():
        pd.DataFrame(
            {"article_id": ids, "leakage_group_id": [f"g_{i}" for i in ids], "split": name}
        ).to_csv(splits / f"{name}.csv", index=False)
    return data_csv, splits


# ---------- data ----------


def test_load_labeled_data_keeps_split_rows_and_unknowns(dataset):
    data_csv, splits = dataset
    frame = load_labeled_data(data_csv, splits)
    assert sorted(frame["article_id"]) == ["a1", "a2", "a3", "a4", "a5", "a6"]
    a4 = frame.set_index("article_id").loc["a4"]
    assert a4["mask_exaggeration"] == 0 and a4["mask_curiosity_gap"] == 1
    a6 = frame.set_index("article_id").loc["a6"]
    assert math.isnan(a6["type_misleading_presentation"])  # empty stays unknown, not 0
    assert a6["mask_misleading_presentation"] == 0
    assert check_label_logic(frame) == {"type1_but_detection0": 0, "detection1_but_all_types0": 0}


def test_splits_reject_group_leak(dataset):
    _, splits = dataset
    test = pd.read_csv(splits / "test.csv")
    test["leakage_group_id"] = "g_a1"  # same group as a train article
    test.to_csv(splits / "test.csv", index=False)
    with pytest.raises(DataCheckError, match="leakage_group_id"):
        load_splits(splits)


def test_missing_article_in_data_is_error(dataset):
    data_csv, splits = dataset
    pd.DataFrame({"article_id": ["zzz"], "leakage_group_id": ["g"], "split": ["test"]}).to_csv(
        splits / "test.csv", index=False
    )
    with pytest.raises(DataCheckError, match="không có trong data.csv"):
        load_labeled_data(data_csv, splits)


def test_bad_label_value_is_error(dataset):
    data_csv, splits = dataset
    frame = pd.read_csv(data_csv, dtype=str, keep_default_na=False)
    frame.loc[0, "type_curiosity_gap"] = "yes"
    frame.to_csv(data_csv, index=False)
    with pytest.raises(DataCheckError, match="giá trị lạ"):
        load_labeled_data(data_csv, splits)


# ---------- metrics ----------


def test_average_precision_matches_known_value():
    # sklearn.average_precision_score([1,0,1,1],[0.9,0.8,0.7,0.1]) == 0.80555...
    assert average_precision(
        np.array([1, 0, 1, 1]), np.array([0.9, 0.8, 0.7, 0.1])
    ) == pytest.approx(0.8055555)


def test_multilabel_report_perfect_and_unknown_excluded():
    y = np.array([[1, 0], [0, 1], [1, np.nan]])
    p = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.99]])
    rep = multilabel_report(y, p, 0.5, labels=["a", "b"])
    assert rep["micro_f1"] == 1.0 and rep["macro_f1"] == 1.0
    assert rep["per_label"]["b"]["n_known"] == 2
    assert rep["n_full_rows"] == 2 and rep["exact_match"] == 1.0 and rep["hamming_loss"] == 0.0


def test_multilabel_report_per_label_thresholds_and_logic():
    y = np.array([[1, 0], [0, 0], [1, 1], [0, 1]])
    p = np.array([[0.4, 0.1], [0.3, 0.2], [0.45, 0.9], [0.1, 0.6]])
    rep_global = multilabel_report(y, p, 0.5, labels=["a", "b"])
    rep_tuned = multilabel_report(
        y, p, [0.35, 0.5], labels=["a", "b"], detection_probs=[0.9, 0.1, 0.9, 0.2]
    )
    assert rep_global["per_label"]["a"]["f1"] == 0.0
    assert rep_tuned["per_label"]["a"]["f1"] == 1.0
    # row 4 predicts type b while detection predicted 0
    assert rep_tuned["logic_violation_rate"] == pytest.approx(0.25)
    flat = flatten_report(rep_tuned, prefix="val_")
    assert flat["val_f1_a"] == 1.0 and "val_per_label" not in flat


# ---------- prepare_data ----------


def test_prepare_data_writes_outputs_and_refuses_overwrite(dataset, tmp_path):
    data_csv, splits = dataset
    out_dir = tmp_path / "out"
    args = [
        "--data-csv",
        str(data_csv),
        "--splits-dir",
        str(splits),
        "--out-dir",
        str(out_dir),
        "--content-words",
        "10",
    ]
    assert prepare_data.main(args) == 0

    out = pd.read_parquet(out_dir / "type_data.parquet")
    assert len(out) == 6 and "source" not in out.columns
    assert out["content_head"].str.split().str.len().max() == 10
    report = json.loads((out_dir / "prepare_report.json").read_text(encoding="utf-8"))
    assert report["rows"] == {"train": 4, "validation": 1, "test": 1, "all": 6}
    assert report["unknown_labels"]["exaggeration"] == 1
    # train curiosity_gap: 1 pos (a1), 3 neg
    assert report["pos_weight_train"]["curiosity_gap"] == 3.0
    stats = pd.read_csv(out_dir / "label_stats.csv")
    assert set(stats["group"]) >= {"train", "validation", "test", "all", "fast", "v4.1"}

    assert prepare_data.main(args) == 1  # refuses to overwrite
    assert prepare_data.main(args + ["--overwrite"]) == 0
