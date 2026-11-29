"""Offline unit and integration tests for `src.detection.text_dl`."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from src.common.dataset import file_sha256
from src.detection.text_dl.dataset import (
    TextClickbaitDataset,
    TrainFittedBM25,
    encode_chunks,
    encode_pair,
    load_eval_metadata,
    select_lead_plus_rpr,
    select_relevant_passages,
)
from src.detection.text_dl.features import cache_title_embeddings, load_cached_title_embeddings
from src.detection.text_dl.models import TextBackbone
from src.detection.text_dl.run_experiments import render_comparison
from src.detection.text_dl.trainer import (
    evaluate_frozen,
    load_config,
    pr_auc_np,
    predict_article,
    roc_auc_np,
    run_experiment,
    run_source_folds,
    tune_threshold,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "detection_text_dl.yaml"


class DummyTokenizer:
    cls_token_id, pad_token_id, sep_token_id = 0, 1, 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [3 + (abs(hash(w)) % 97) for w in text.split()]
        return [0, *ids, 2] if add_special_tokens else ids


class DummyTransformer(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(128, hidden, padding_idx=1)
        self.encoder = SimpleNamespace(
            layer=nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(3)])
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        x = self.emb(input_ids)
        for layer in self.encoder.layer:
            x = torch.tanh(layer(x))
        return SimpleNamespace(last_hidden_state=x)


def _dummy_backbone(hidden: int = 16) -> TextBackbone:
    return TextBackbone(DummyTransformer(hidden), hidden_size=hidden, pooling="mean")


def _make_mini_dataset(tmp_path: Path, *, source_mode: bool = True) -> tuple[Path, Path]:
    mdir = tmp_path / "manifest"
    (mdir / "splits").mkdir(parents=True)
    schema = {
        "dataset_version": "1.0",
        "seed": 20261124,
        "type_columns": [
            "type_curiosity_gap",
            "type_exaggeration",
            "type_emotional_bait",
            "type_question_based",
            "type_misleading_presentation",
        ],
        "consistency_columns": ["consistency_tc", "consistency_ti", "consistency_ic"],
        "consistency_classes": {"Consistent": 0, "Inconsistent": 1, "Insufficient Evidence": 2},
    }
    (mdir / "label_schema.json").write_text(json.dumps(schema), encoding="utf-8")

    filler = " ".join(f"noi_dung_{i}" for i in range(150))
    sources = ["kenh14.vn", "vnexpress.net", "soha.vn"]
    rows, assigns = [], []
    by_split = {"train": [], "validation": [], "test": []}
    for i in range(14):
        sp = "train" if i < 8 else ("validation" if i < 12 else "test")
        aid, lbl = f"art_{i}", i % 2
        row = {
            "article_id": aid,
            "title": f"Sốc bí mật {i}" if lbl else f"Báo cáo kinh tế {i}",
            "content": f"Mở bài {i}. {filler}\n\nĐoạn liên quan bí mật {i} cuối bài.\n\nKết luận {i}.",
            "source": sources[i % len(sources)],
            "consistency_tc": "Inconsistent" if i % 4 == 1 else "Consistent",
            "clickbait_label": str(lbl),
            "type_curiosity_gap": str(lbl),
            "type_exaggeration": "0",
            "type_emotional_bait": "0",
            "type_question_based": "0",
            "type_misleading_presentation": "0",
        }
        if not source_mode:
            row["split"] = sp
        rows.append(row)
        rec = {"article_id": aid, "leakage_group_id": f"g_{i}", "split": sp}
        assigns.append(rec)
        by_split[sp].append(rec)

    csv_path = tmp_path / "data.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for rel, data in [
        ("split_assignments.csv", assigns),
        *[(f"splits/{sp}.csv", srows) for sp, srows in by_split.items()],
    ]:
        with (mdir / rel).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["article_id", "leakage_group_id", "split"])
            w.writeheader()
            w.writerows(data)

    d_sha = file_sha256(csv_path)
    manifest = {
        "dataset_version": "1.0",
        "seed": 20261124,
        "source_sha256": d_sha if source_mode else "other-src",
        "protected_sha256": {
            "data.csv": "other-rel" if source_mode else d_sha,
            "label_schema.json": file_sha256(mdir / "label_schema.json"),
            "split_assignments.csv": file_sha256(mdir / "split_assignments.csv"),
            "splits/train.csv": file_sha256(mdir / "splits/train.csv"),
            "splits/validation.csv": file_sha256(mdir / "splits/validation.csv"),
            "splits/test.csv": file_sha256(mdir / "splits/test.csv"),
        },
    }
    (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return csv_path, mdir


def test_all_yaml_presets_and_source_folds_valid():
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    assert len(raw["presets"]) >= 16
    assert sum(len(v) for v in raw["source_folds"].values()) == 21
    for preset in raw["presets"]:
        cfg = load_config(CONFIG_PATH, preset=preset)
        assert cfg["task"] == "detection" and cfg["seed"] == 20261124


def test_dataset_contract_no_forbidden_features_and_gold_gate(tmp_path):
    csv_path, mdir = _make_mini_dataset(tmp_path, source_mode=True)
    tr = TextClickbaitDataset(csv_path, "train", manifest_dir=mdir)
    assert tr.provenance["csv_mode"] == "source" and len(tr) == 8
    assert "source" not in tr[0] and "consistency_tc" not in tr[0]
    assert len(load_eval_metadata(tr)["source"]) == 8

    with pytest.raises(ValueError, match="not human gold"):
        TextClickbaitDataset(csv_path, "test", manifest_dir=mdir)
    assert (
        len(TextClickbaitDataset(csv_path, "test", manifest_dir=mdir, allow_pseudo_test=True)) == 2
    )


def test_long_text_methods_p1_p2_p3_p4():
    tok = DummyTokenizer()
    t_ids, c_ids = [10, 11, 12], list(range(20, 80))

    p1, s1 = encode_pair(t_ids, c_ids, tokenizer=tok, max_length=20, strategy="head_only")
    assert len(p1) == 20 and s1["truncated"] and p1[-2] == c_ids[13]

    p2, s2 = encode_pair(
        t_ids, c_ids, tokenizer=tok, max_length=20, strategy="head_tail", head_ratio=0.5
    )
    assert len(p2) == 20 and s2["truncated"] and p2[5] == c_ids[0] and p2[-2] == c_ids[-1]

    chunks, s3 = encode_chunks(
        t_ids, c_ids, tokenizer=tok, chunk_length=24, max_chunks=5, chunk_stride=4
    )
    assert 2 <= len(chunks) <= 5 and s3["n_chunks"] == len(chunks)

    doc = "Thời tiết bình thường.\n\nGiá vàng tăng mạnh hôm nay.\n\nLịch thi đấu.\n\nPhân tích giá vàng."
    bm25 = TrainFittedBM25().fit([doc])
    picked = select_relevant_passages(
        "Giá vàng tăng",
        doc,
        budget_tokens=16,
        tokenizer=tok,
        bm25=bm25,
        passage_words=20,
        overlap_words=4,
    )
    assert "vàng" in picked.lower()

    lead_rpr = select_lead_plus_rpr(
        "Giá vàng tăng",
        f"Mở bài {'tin ' * 120} giá vàng tăng mạnh {'tin ' * 60}",
        lead_words=10,
        window_words=20,
    )
    assert lead_rpr.startswith("Mở bài") and "vàng" in lead_rpr.lower()


def test_auc_and_threshold():
    y, s = np.array([0, 0, 1, 1]), np.array([0.1, 0.3, 0.7, 0.9])
    assert roc_auc_np(y, s) == pytest.approx(1.0) and pr_auc_np(y, s) == pytest.approx(1.0)
    thr = tune_threshold(
        torch.tensor([-2.0, -0.3, 0.8, 2.2]), torch.tensor([0.0, 0.0, 1.0, 1.0]), torch.ones(4)
    )
    assert 0.3 <= thr <= 0.7


def test_sharded_cache_multiseed_and_source_folds(tmp_path):
    csv_path, mdir = _make_mini_dataset(tmp_path / "d", source_mode=True)
    cdir = cache_title_embeddings(
        csv_path,
        tmp_path / "cache",
        backbone_id="dummy",
        max_length=24,
        shard_size=4,
        batch_size=4,
        device=torch.device("cpu"),
        manifest_dir=mdir,
        tokenizer=DummyTokenizer(),
        backbone=_dummy_backbone(16),
    )
    vecs, _ = load_cached_title_embeddings(
        cdir, TextClickbaitDataset(csv_path, "train", manifest_dir=mdir)
    )
    assert vecs.shape == (8, 16)

    out_root = tmp_path / "out"
    for seed in (42, 123):
        cfg = load_config(
            CONFIG_PATH,
            preset="d2_1_phobert",
            overrides={
                "train_seed": seed,
                "data": {"manifest_dir": str(mdir)},
                "text": {"word_segment": False, "max_length": 24},
                "model": {
                    "name": f"dummy-d2-1-s{seed}",
                    "hidden_dim": 16,
                    "feature_cache_dir": str(cdir),
                },
                "training": {
                    "epochs": 2,
                    "batch_size": 4,
                    "eval_batch_size": 4,
                    "precision": "fp32",
                    "num_workers": 0,
                },
                "evaluation": {"benchmark_latency_samples": 2},
            },
        )
        res = run_experiment(cfg, dataset_root=csv_path, output_root=out_root)
        assert Path(res["thresholds_path"]).is_file()

    md = render_comparison(out_root / "results", csv_path=out_root / "summary.csv")
    assert "Multi-Seed Summary" in md and "PR-AUC" in md and (out_root / "summary.csv").is_file()

    sf_cfg = load_config(
        CONFIG_PATH,
        preset="d2_1_phobert",
        overrides={
            "data": {"manifest_dir": str(mdir)},
            "source_folds": {"A": ["kenh14.vn"], "B": ["vnexpress.net"], "C": ["soha.vn"]},
            "model": {"hidden_dim": 16, "feature_cache_dir": str(cdir)},
            "training": {
                "epochs": 2,
                "batch_size": 4,
                "eval_batch_size": 4,
                "precision": "fp32",
                "num_workers": 0,
            },
        },
    )
    sf = run_source_folds(sf_cfg, dataset_root=csv_path, output_dir=out_root / "sf", seeds=(42,))
    assert len(sf["per_fold"]) == 3 and sf["mean_over_folds"]["macro_f1"] is not None


@pytest.mark.parametrize(
    "preset",
    [
        "d2_2_xlmr",
        "d2_3_p2_headtail_xlmr",
        "d2_3_p4a_bm25_xlmr",
        "d2_3_p4c_leadrpr_phobert",
        "d2_4_dual_me5",
        "d2_5_chunk_meanmax_xlmr",
        "d2_5_chunk_attn_xlmr",
    ],
)
def test_experiments_d2_2_to_d2_5_and_frozen_eval(tmp_path, preset):
    csv_path, mdir = _make_mini_dataset(tmp_path / "d", source_mode=True)
    out_root = tmp_path / "out"
    cfg = load_config(
        CONFIG_PATH,
        preset=preset,
        overrides={
            "data": {"manifest_dir": str(mdir)},
            "text": {
                "word_segment": False,
                "max_length": 32,
                "max_title_tokens": 12,
                "chunk_length": 24,
                "max_chunks": 3,
                "chunk_stride": 4,
            },
            "model": {"hidden_dim": 16, "gradient_checkpointing": False},
            "training": {
                "epochs": 2,
                "batch_size": 4,
                "eval_batch_size": 4,
                "grad_accum_steps": 1,
                "precision": "fp32",
                "num_workers": 0,
            },
            "evaluation": {"benchmark_latency_samples": 2},
        },
    )
    res = run_experiment(
        cfg,
        dataset_root=csv_path,
        output_root=out_root,
        tokenizer=DummyTokenizer(),
        backbone=_dummy_backbone(16),
    )
    metrics = json.loads(Path(res["metrics_path"]).read_text(encoding="utf-8"))
    assert "fixed_0_5" in metrics and "confusion_matrix" in metrics["tuned_on_validation"]
    assert "long_659_1496" in metrics["error_analysis"]["by_content_word_length"]
    assert (
        "by_source" in metrics["error_analysis"]
        and "by_consistency_tc" in metrics["error_analysis"]
    )

    ev = evaluate_frozen(
        res["best_checkpoint"],
        dataset_root=csv_path,
        output_dir=out_root / "test_eval",
        split="test",
        allow_pseudo_test=True,
        manifest_dir=mdir,
        device_pref="cpu",
        tokenizer=DummyTokenizer(),
        backbone=_dummy_backbone(16),
    )
    assert ev["n"] == 2 and ev["label_origin"] == "pseudo"

    pred = predict_article(
        res["best_checkpoint"],
        title="Sốc bí mật",
        content="Nội dung bài viết kiểm thử.",
        device_pref="cpu",
        tokenizer=DummyTokenizer(),
        backbone=_dummy_backbone(16),
    )
    assert 0.0 <= pred["probability"] <= 1.0 and pred["label"] in (0, 1)
