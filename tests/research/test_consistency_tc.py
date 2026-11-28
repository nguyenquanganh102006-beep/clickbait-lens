import zlib

import numpy as np
import torch

from src.common.contracts import prediction_record
from src.common.metrics import compute_metrics
from src.consistency.data import load_tc, release_hashes
from src.consistency.encode import article_features, encode_rows, split_chunks
from src.consistency.train import TCModel, make_targets
from src.consistency.tuning import average_precision, class_weights, trivial_macro_f1, tune_offsets


def fake_embed(texts, kind):
    out = []
    for t in texts:
        v = np.random.default_rng(zlib.crc32(t.encode())).normal(size=8).astype(np.float32)
        out.append(v / np.linalg.norm(v))
    return np.stack(out)


def test_split_chunks_keeps_last_paragraph_and_limits_count():
    text = "\n".join(f"Doan {i} " + "chu " * 60 for i in range(60)) + "\nZZZ cuoi bai"
    chunks = split_chunks(text, target=500, max_chunks=8)
    assert 1 <= len(chunks) <= 8
    assert "ZZZ" in chunks[-1]
    assert split_chunks("", 500, 8) == [""]


def test_encode_rows_shape_and_cache(tmp_path):
    rows = [{"title": f"t{i}", "content": f"noi dung {i}\n" * 30} for i in range(5)]
    calls = []

    def counting(texts, kind):
        calls.append(kind)
        return fake_embed(texts, kind)

    a = encode_rows(rows, counting, tmp_path, "train", shard=2)
    n_calls = len(calls)
    b = encode_rows(rows, counting, tmp_path, "train", shard=2)
    assert a.shape == (5, 3 * 8 + 6) and np.array_equal(a, b) and len(calls) == n_calls


def test_article_features_dim():
    rng = np.random.default_rng(0)
    t = rng.normal(size=8).astype(np.float32)
    C = rng.normal(size=(3, 8)).astype(np.float32)
    assert article_features(t, C).shape == (30,)


def test_average_precision():
    assert average_precision([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert average_precision([0, 0], [0.5, 0.4]) is None


def test_tune_offsets_not_worse_than_zero():
    rng = np.random.default_rng(1)
    y = rng.choice([0, 1, 2], size=400, p=[0.9, 0.07, 0.03])
    lg = rng.normal(size=(400, 3)) + np.eye(3)[y] * 1.0
    f1, b1, b2 = tune_offsets(lg, y)
    zero = trivial_macro_f1(y)
    assert f1 >= 0 and np.isfinite(b1) and np.isfinite(b2) and zero is not None
    assert class_weights(y).shape == (3,)


def test_model_outputs_follow_contract():
    m = TCModel(10, 16, 0.0)
    x = torch.randn(4, 10)
    base = m(x)["consistency"]
    m.bias_tc.copy_(torch.tensor([0.0, 5.0, 0.0]))
    shifted = m(x)["consistency"]
    assert base.shape == (4, 3, 3)
    assert torch.allclose(shifted[:, 0, 1] - base[:, 0, 1], torch.tensor(5.0))
    assert torch.equal(shifted[:, 1:], base[:, 1:])
    targets, masks = make_targets([0, 1, 2, -100])
    out = {"consistency": m(x)["consistency"]}
    metrics = compute_metrics(out, targets, masks, "consistency")
    assert metrics["consistency"]["tc"]["n"] == 3
    assert metrics["consistency"]["ti"]["n"] == 0
    rec = prediction_record(
        "a",
        out,
        0,
        run_id="r",
        dataset_version="1.0",
        split="validation",
        task="consistency",
        label_origin="pseudo",
    )
    assert set(rec["outputs"]["consistency"]) == {"tc", "ti", "ic"}


def test_load_tc_reads_labels_and_limit(tmp_path):
    import csv

    (tmp_path / "splits").mkdir()
    ids = {"train": ["a1", "a2", "a3", "a4"], "validation": ["b1"], "test": ["c1"]}
    for s, lst in ids.items():
        with (tmp_path / "splits" / f"{s}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["article_id", "leakage_group_id", "split"])
            for i in lst:
                w.writerow([i, i, s])
    labels = {
        "a1": "Consistent",
        "a2": "Inconsistent",
        "a3": "Insufficient Evidence",
        "a4": "Consistent",
        "b1": "Consistent",
        "c1": "Inconsistent",
        "zz": "Consistent",
    }
    with (tmp_path / "data.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            ["article_id", "title", "content", "consistency_tc", "split", "annotation_model", "x"]
        )
        for i, lab in labels.items():
            w.writerow([i, "T " + i, "C\n" + i, lab, "train", "gpt-6-luna", "junk"])
    data, info = load_tc(tmp_path / "data.csv", tmp_path / "splits")
    assert [r["label"] for r in data["train"]] == [0, 1, 2, 0]
    assert info["split_column_mismatch"] == 2 and "zz" not in str(data)
    small, _ = load_tc(tmp_path / "data.csv", tmp_path / "splits", limit=2)
    assert len(small["train"]) == 2 and any(r["label"] > 0 for r in small["train"])
    assert release_hashes(tmp_path / "splits")["manifest"] == "unavailable"
