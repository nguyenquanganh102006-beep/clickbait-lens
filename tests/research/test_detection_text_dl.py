"""Offline unit tests for `src.detection.text_dl`."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from torch import nn

from src.common.dataset import file_sha256
from src.detection.text_dl.dataset import (
    BM25Scorer,
    TextClickbaitDataset,
    encode_chunks,
    encode_pair,
    select_rpr,
)
from src.detection.text_dl.models import TextBackbone
from src.detection.text_dl.run_experiments import render_comparison
from src.detection.text_dl.trainer import evaluate_frozen, load_config, run_experiment

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "detection_text_dl.yaml"


class _DummyTok:
    cls_token_id, pad_token_id, sep_token_id = 0, 1, 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [3 + (abs(hash(w)) % 97) for w in text.split()]
        return [0, *ids, 2] if add_special_tokens else ids


class _DummyEnc(nn.Module):
    def __init__(self, h: int = 16) -> None:
        super().__init__()
        self.emb, self.fc = nn.Embedding(128, h, padding_idx=1), nn.Linear(h, h)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        return SimpleNamespace(last_hidden_state=torch.tanh(self.fc(self.emb(input_ids))))


def _mini_dataset(tmp: Path) -> tuple[Path, Path]:
    mdir = tmp / "manifest"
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
    }
    (mdir / "label_schema.json").write_text(json.dumps(schema), encoding="utf-8")

    rows, assigns, by_sp = [], [], {"train": [], "validation": [], "test": []}
    for i in range(12):
        sp = "train" if i < 6 else ("validation" if i < 10 else "test")
        aid, lbl = f"a{i}", i % 2
        rows.append(
            {
                "article_id": aid,
                "title": f"Sốc bí mật {i}" if lbl else f"Tin kinh tế {i}",
                "content": f"Mở bài {i}. " + "nội dung " * 80 + f"\n\nBí mật {i} cuối bài.",
                "source": "kenh14.vn" if i % 2 else "vnexpress.net",
                "consistency_tc": "Consistent",
                "clickbait_label": str(lbl),
                "type_curiosity_gap": str(lbl),
                "type_exaggeration": "0",
                "type_emotional_bait": "0",
                "type_question_based": "0",
                "type_misleading_presentation": "0",
            }
        )
        rec = {"article_id": aid, "leakage_group_id": f"g{i}", "split": sp}
        assigns.append(rec)
        by_sp[sp].append(rec)

    csv_p = tmp / "data.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for rel, data in [
        ("split_assignments.csv", assigns),
        *[(f"splits/{k}.csv", v) for k, v in by_sp.items()],
    ]:
        with (mdir / rel).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["article_id", "leakage_group_id", "split"])
            w.writeheader()
            w.writerows(data)

    d_sha = file_sha256(csv_p)
    manifest = {
        "dataset_version": "1.0",
        "seed": 20261124,
        "source_sha256": d_sha,
        "protected_sha256": {
            "data.csv": "rel",
            "label_schema.json": file_sha256(mdir / "label_schema.json"),
            "split_assignments.csv": file_sha256(mdir / "split_assignments.csv"),
            "splits/train.csv": file_sha256(mdir / "splits/train.csv"),
            "splits/validation.csv": file_sha256(mdir / "splits/validation.csv"),
            "splits/test.csv": file_sha256(mdir / "splits/test.csv"),
        },
    }
    (mdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return csv_p, mdir


def test_presets_and_long_text_strategies():
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    for name in raw["presets"]:
        assert load_config(CONFIG_PATH, preset=name)["seed"] == 20261124

    tok, t_ids, c_ids = _DummyTok(), [10, 11], list(range(20, 80))
    p1, _, tr1 = encode_pair(t_ids, c_ids, tok, 20, strategy="head_only")
    p2, _, tr2 = encode_pair(t_ids, c_ids, tok, 20, strategy="head_tail", head_ratio=0.5)
    ch, _, _ = encode_chunks(t_ids, c_ids, tok, chunk_len=24, max_chunks=5, stride=4)
    assert tr1 and tr2 and p1[-2] != c_ids[-1] and p2[-2] == c_ids[-1] and 2 <= len(ch) <= 5
    doc = "Thời tiết bình thường.\n\nGiá vàng tăng mạnh hôm nay.\n\nLịch thi đấu."
    assert (
        "vàng"
        in select_rpr(
            "Giá vàng tăng", doc, budget=16, tok=tok, bm25=BM25Scorer().fit([doc])
        ).lower()
    )


def test_dataset_gold_gate_and_no_forbidden_features(tmp_path):
    csv_p, mdir = _mini_dataset(tmp_path)
    tr = TextClickbaitDataset(csv_p, "train", manifest_dir=mdir)
    assert tr.provenance["csv_mode"] == "source" and "source" not in tr[0]
    with pytest.raises(ValueError, match="not human gold"):
        TextClickbaitDataset(csv_p, "test", manifest_dir=mdir)


@pytest.mark.parametrize(
    "preset",
    [
        "d2_1_phobert",
        "d2_2_xlmr",
        "d2_3_p2_headtail_xlmr",
        "d2_3_p4a_bm25_xlmr",
        "d2_4_dual_me5",
        "d2_5_chunk_meanmax_xlmr",
        "d2_5_chunk_attn_xlmr",
    ],
)
def test_experiments_and_frozen_eval(tmp_path, preset):
    csv_p, mdir = _mini_dataset(tmp_path / "d")
    out = tmp_path / "out"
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
            },
        },
    )
    res = run_experiment(
        cfg,
        dataset_root=csv_p,
        output_root=out,
        tokenizer=_DummyTok(),
        backbone=TextBackbone(_DummyEnc(16), 16),
    )
    assert Path(res["best_checkpoint"]).is_file() and Path(res["metrics_path"]).is_file()
    assert res["run_id"] in render_comparison(out / "results", csv_path=out / "summary.csv")
    ev = evaluate_frozen(
        res["best_checkpoint"],
        dataset_root=csv_p,
        output_dir=out / "te",
        allow_pseudo_test=True,
        manifest_dir=mdir,
        tokenizer=_DummyTok(),
        backbone=TextBackbone(_DummyEnc(16), 16),
    )
    assert ev["n"] == 2 and ev["label_origin"] == "pseudo"
