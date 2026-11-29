"""Sharded FP16 title embedding cache (D2.1) and dense E5 passage relevance cache (P4b)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from src.detection.text_dl.dataset import (
    TextClickbaitDataset,
    format_e5,
    make_word_segmenter,
    normalize_text,
    split_into_passages,
)
from src.detection.text_dl.models import TextBackbone


def load_hf_tokenizer(backbone_id: str, revision: str | None = None) -> Any:
    """Load a HuggingFace AutoTokenizer pinned to an optional commit `revision`."""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("`transformers` is required to load tokenizers") from exc
    return AutoTokenizer.from_pretrained(
        backbone_id, **({"revision": revision} if revision else {})
    )


def cache_title_embeddings(
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    backbone_id: str,
    revision: str | None = None,
    pooling: str = "mean",
    max_length: int = 96,
    word_segment: bool = False,
    use_e5_prefix: bool = False,
    splits: Sequence[str] = ("train", "validation"),
    shard_size: int = 512,
    batch_size: int = 128,
    device: torch.device | None = None,
    manifest_dir: str | Path | None = None,
    max_samples: int | None = None,
    tokenizer: Any | None = None,
    backbone: TextBackbone | None = None,
) -> Path:
    """Extract and atomically cache frozen title embeddings `(N, D)` fp16 in resumable shards."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    first_ds = TextClickbaitDataset(
        dataset_root, splits[0], manifest_dir=manifest_dir, max_samples=max_samples
    )
    prov = first_ds.provenance
    settings = {
        "version": 1,
        "backbone_id": backbone_id,
        "revision": revision,
        "pooling": pooling,
        "max_length": int(max_length),
        "word_segment": bool(word_segment),
        "use_e5_prefix": bool(use_e5_prefix),
        "data_csv_sha256": prov["data_csv_sha256"],
        "split_assignments_sha256": prov["split_assignments_sha256"],
        "limit": max_samples,
    }
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    cache_dir = Path(output_dir) / f"title-{key}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )

    tok = tokenizer or load_hf_tokenizer(backbone_id, revision)
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 1
    enc = (
        (
            backbone
            or TextBackbone.from_pretrained(
                backbone_id, revision=revision, pooling=pooling, l2_normalize=use_e5_prefix
            )
        )
        .to(dev)
        .eval()
    )
    seg = make_word_segmenter(word_segment)
    use_fp16 = dev.type == "cuda"

    for idx, split in enumerate(splits):
        ds = (
            first_ds
            if idx == 0
            else TextClickbaitDataset(
                dataset_root,
                split,
                manifest_dir=manifest_dir,
                verify_checksums=False,
                allow_pseudo_test=(split == "test"),
                max_samples=max_samples,
            )
        )
        rows = [ds[i] for i in range(len(ds))]
        for start in range(0, len(rows), shard_size):
            shard = rows[start : start + shard_size]
            ids = [r["article_id"] for r in shard]
            shard_path = cache_dir / f"{split}-{start:06d}.npz"
            if shard_path.is_file():
                with np.load(shard_path) as cached:
                    if cached["ids"].tolist() != ids:
                        raise ValueError(f"Cached shard IDs mismatch: {shard_path}")
                continue

            seqs = [
                tok.encode(
                    format_e5(
                        seg(normalize_text(r["title"])), role="query", use_prefix=use_e5_prefix
                    ),
                    add_special_tokens=True,
                )[:max_length]
                for r in shard
            ]
            # Sort by sequence length and pad to multiples of 8 for tensor-core efficiency.
            order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
            vecs = np.empty((len(shard), enc.hidden_size), dtype=np.float16)
            for b0 in range(0, len(order), batch_size):
                b_idx = order[b0 : b0 + batch_size]
                pad_len = max(8, ((max(len(seqs[i]) for i in b_idx) + 7) // 8) * 8)
                x = np.full((len(b_idx), pad_len), pad_id, dtype=np.int64)
                m = np.zeros((len(b_idx), pad_len), dtype=np.int64)
                for bi, oi in enumerate(b_idx):
                    x[bi, : len(seqs[oi])] = seqs[oi]
                    m[bi, : len(seqs[oi])] = 1
                with (
                    torch.inference_mode(),
                    torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_fp16),
                ):
                    emb = (
                        enc(torch.from_numpy(x).to(dev), torch.from_numpy(m).to(dev))
                        .float()
                        .cpu()
                        .numpy()
                    )
                if not np.isfinite(emb).all():
                    raise ValueError(f"Non-finite embeddings in shard {shard_path}")
                for bi, oi in enumerate(b_idx):
                    vecs[oi] = emb[bi].astype(np.float16)

            tmp = shard_path.with_suffix(".tmp.npz")
            np.savez(tmp, ids=np.asarray(ids), embeddings=vecs)
            tmp.replace(shard_path)
    return cache_dir


def load_cached_title_embeddings(
    cache_dir: str | Path, dataset: TextClickbaitDataset
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load sharded embeddings `FloatTensor[N, D]` after verifying SHA-256 and exact ID order."""
    cdir = Path(cache_dir)
    settings = json.loads((cdir / "settings.json").read_text(encoding="utf-8"))
    prov = dataset.provenance
    if (
        settings["split_assignments_sha256"] != prov["split_assignments_sha256"]
        or settings["data_csv_sha256"] != prov["data_csv_sha256"]
    ):
        raise ValueError("Title embedding cache belongs to another dataset or split")

    shards = sorted(cdir.glob(f"{dataset.split}-*.npz"))
    if not shards:
        raise FileNotFoundError(f"No shards found for split '{dataset.split}' in {cdir}")
    all_ids, parts = [], []
    for path in shards:
        with np.load(path) as data:
            all_ids.extend(data["ids"].tolist())
            parts.append(data["embeddings"].astype(np.float32))
    expected = [dataset[i]["article_id"] for i in range(len(dataset))]
    if all_ids != expected:
        raise ValueError(f"Cached IDs misaligned with split '{dataset.split}'")
    return torch.from_numpy(np.concatenate(parts, axis=0)), settings


def load_rpr_cache(cache_path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load JSONL dense passage relevance cache keyed by `article_id`."""
    if not cache_path:
        return {}
    path = Path(cache_path)
    if not path.is_file():
        raise FileNotFoundError(f"RPR cache not found: {path}")
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                out[rec["article_id"]] = rec
    return out


@torch.inference_mode()
def precompute_e5_rpr_cache(
    dataset_root: str | Path,
    output_path: str | Path,
    *,
    retriever_id: str = "intfloat/multilingual-e5-base",
    splits: Sequence[str] = ("train", "validation"),
    passage_words: int = 90,
    overlap_words: int = 20,
    batch_size: int = 64,
    max_samples: int | None = None,
) -> Path:
    """Compute cosine similarity between `query: title` and each `passage: p_i`, writing JSONL."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = dev.type == "cuda"
    tok = load_hf_tokenizer(retriever_id)
    enc = (
        TextBackbone.from_pretrained(retriever_id, pooling="mean", l2_normalize=True).to(dev).eval()
    )

    def _encode(texts: list[str], max_len: int) -> torch.Tensor:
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
    with out.open("w", encoding="utf-8") as f:
        for idx, split in enumerate(splits):
            ds = TextClickbaitDataset(
                dataset_root,
                split,
                verify_checksums=(idx == 0),
                allow_pseudo_test=(split == "test"),
                max_samples=max_samples,
            )
            for s in range(0, len(ds), 128):
                rows = [ds[i] for i in range(s, min(len(ds), s + 128))]
                titles = [f"query: {normalize_text(r['title'])}" for r in rows]
                passages_all = [
                    split_into_passages(
                        r["content"], passage_words=passage_words, overlap_words=overlap_words
                    )
                    for r in rows
                ]
                q_vecs = _encode(titles, 96)
                p_vecs = _encode([f"passage: {p}" for pl in passages_all for p in pl], 256)
                offset = 0
                for j, r in enumerate(rows):
                    pl = passages_all[j]
                    sc = F.cosine_similarity(
                        q_vecs[j : j + 1], p_vecs[offset : offset + len(pl)]
                    ).tolist()
                    offset += len(pl)
                    rec = {
                        "article_id": r["article_id"],
                        "split": split,
                        "passages": pl,
                        "scores": [round(float(v), 6) for v in sc],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out
