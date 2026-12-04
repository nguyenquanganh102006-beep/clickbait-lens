"""Frozen title embedding cache (`.npy`) for D2.1 and dense E5 RPR cache (`.jsonl`) for P4b."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from src.detection.text_dl.dataset import (
    TextClickbaitDataset,
    format_e5,
    normalize_text,
    pad_1d,
    split_passages,
    word_segmenter,
)
from src.detection.text_dl.models import TextBackbone


def load_tokenizer(model_id: str, revision: str | None = None) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id, **({"revision": revision} if revision else {}))


@torch.inference_mode()
def extract_title_embeddings(
    ds: TextClickbaitDataset,
    backbone: TextBackbone,
    tok: Any,
    *,
    max_len: int = 96,
    word_segment: bool = False,
    use_e5_prefix: bool = False,
    batch_size: int = 128,
    device: torch.device,
) -> torch.Tensor:
    """Encode all titles in `ds` into `FloatTensor[N, D]` on `device`."""
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 1
    seg = word_segmenter(word_segment)
    seqs = [
        tok.encode(
            format_e5(seg(normalize_text(ds[i]["title"])), "query", use_e5_prefix),
            add_special_tokens=True,
        )[:max_len]
        for i in range(len(ds))
    ]
    backbone.to(device).eval()
    use_fp16 = device.type == "cuda"
    out = []
    for s in range(0, len(seqs), batch_size):
        x, m = pad_1d(seqs[s : s + batch_size], pad_id)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
            out.append(
                backbone(torch.from_numpy(x).to(device), torch.from_numpy(m).to(device))
                .float()
                .cpu()
            )
    return torch.cat(out, dim=0)


def load_rpr_cache(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load JSONL dense passage relevance cache keyed by `article_id`."""
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"RPR cache not found: {p}")
    return {
        rec["article_id"]: rec
        for line in p.read_text(encoding="utf-8").splitlines()
        if line.strip() and (rec := json.loads(line))
    }


@torch.inference_mode()
def precompute_rpr_e5(
    dataset_root: str | Path,
    output_path: str | Path,
    *,
    retriever_id: str = "intfloat/multilingual-e5-base",
    splits: Sequence[str] = ("train", "validation"),
    manifest_dir: str | Path | None = None,
    batch_size: int = 64,
    max_samples: int | None = None,
) -> Path:
    """Compute E5 cosine relevance (`query: title` vs `passage: p_i`) and save JSONL."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = dev.type == "cuda"
    tok = load_tokenizer(retriever_id)
    enc = TextBackbone.from_pretrained(retriever_id, pooling="mean", l2_norm=True).to(dev).eval()

    def _enc(texts: list[str], max_len: int) -> torch.Tensor:
        vecs = []
        for s in range(0, len(texts), batch_size):
            tk = tok(
                texts[s : s + batch_size],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_fp16):
                vecs.append(
                    enc(tk["input_ids"].to(dev), tk["attention_mask"].to(dev)).float().cpu()
                )
        return torch.cat(vecs, dim=0)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for i, sp in enumerate(splits):
            ds = TextClickbaitDataset(
                dataset_root,
                sp,
                manifest_dir=manifest_dir,
                verify_checksums=(i == 0),
                allow_pseudo_test=(sp == "test"),
                max_samples=max_samples,
            )
            for s in range(0, len(ds), 128):
                rows = [ds[j] for j in range(s, min(len(ds), s + 128))]
                plists = [split_passages(r["content"]) for r in rows]
                qv = _enc([f"query: {normalize_text(r['title'])}" for r in rows], 96)
                pv = _enc([f"passage: {p}" for pl in plists for p in pl], 256)
                off = 0
                for j, r in enumerate(rows):
                    pl = plists[j]
                    sc = F.cosine_similarity(qv[j : j + 1], pv[off : off + len(pl)]).tolist()
                    off += len(pl)
                    f.write(
                        json.dumps(
                            {
                                "article_id": r["article_id"],
                                "passages": pl,
                                "scores": [round(float(v), 6) for v in sc],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
    os.replace(tmp, out)
    return out
