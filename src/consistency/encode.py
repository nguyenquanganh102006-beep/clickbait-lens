"""Stage 1 (Title-Content): chunk each article, embed with a frozen encoder, cache features.

  python -m src.consistency.encode --data-csv DATA.csv --splits-dir SPLITS --out FEATURES_DIR

Resumable: finished shards are kept in FEATURES_DIR/cache_<key>/, rerun the same command to
continue. The same command runs on a GPU machine (Kaggle/Colab) with --device cuda; copy
features.npz and meta.json back afterwards. Outputs contain article-derived data, so keep
them OUTSIDE Git.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from src.consistency.data import SPLITS, load_tc, release_hashes

DEFAULT_ENCODER = "intfloat/multilingual-e5-small"


def split_chunks(text, target=500, max_chunks=16):
    """Paragraph-aware chunks of ~target characters. Over max_chunks, keep evenly spaced
    chunks (always including first and last) so details near the end of the article stay visible."""
    pieces = []
    for p in (q.strip() for q in (text or "").split("\n")):
        while len(p) > 2 * target:
            cut = p.rfind(" ", 0, 2 * target)
            cut = cut if cut > target else 2 * target
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            pieces.append(p)
    chunks, cur = [], ""
    for p in pieces:
        cur = f"{cur}\n{p}" if cur else p
        if len(cur) >= target:
            chunks.append(cur)
            cur = ""
    if cur:
        if chunks and len(cur) < target // 3:
            chunks[-1] = f"{chunks[-1]}\n{cur}"
        else:
            chunks.append(cur)
    if not chunks:
        chunks = [""]
    if len(chunks) > max_chunks:
        idx = np.unique(np.linspace(0, len(chunks) - 1, max_chunks).round().astype(int))
        chunks = [chunks[i] for i in idx]
    return chunks


def article_features(t, C):
    """t: [d] title embedding, C: [m,d] chunk embeddings (both L2-normalised) -> [3d+6]."""
    sims = C @ t
    top = C[int(sims.argmax())]
    mean = C.mean(axis=0)
    stats = np.array(
        [sims.max(), sims.mean(), sims.min(), sims[0], sims[-1], np.log1p(len(C))],
        dtype=np.float32,
    )
    return np.concatenate([t * top, np.abs(t - top), t * mean, stats]).astype(np.float32)


def make_embedder(model_id, revision, device, max_seq_length, batch_size):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, device=device, revision=revision)
    model.max_seq_length = max_seq_length
    try:
        resolved = getattr(model[0].auto_model.config, "_commit_hash", None)
    except Exception:
        resolved = None

    def embed(texts, kind):
        prefix = "query: " if kind == "query" else "passage: "
        out = model.encode(
            [prefix + t for t in texts],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return out.astype(np.float32)

    return embed, resolved


def encode_rows(rows, embed, cache_dir, tag, *, target=500, max_chunks=16, shard=256):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for k in range(0, len(rows), shard):
        f = cache_dir / f"{tag}_{k:07d}.npy"
        if f.exists():
            parts.append(np.load(f))
            continue
        part = rows[k : k + shard]
        chunks = [split_chunks(r["content"], target, max_chunks) for r in part]
        T = embed([r["title"] for r in part], "query")
        C = embed([c for cs in chunks for c in cs], "passage")
        out, pos = [], 0
        for i, cs in enumerate(chunks):
            out.append(article_features(T[i], C[pos : pos + len(cs)]))
            pos += len(cs)
        arr = np.stack(out).astype(np.float32)
        tmp = f.parent / (f.name + ".tmp")
        with open(tmp, "wb") as h:
            np.save(h, arr)
        os.replace(tmp, f)
        parts.append(arr)
        print(f"[{tag}] {min(k + shard, len(rows))}/{len(rows)}", flush=True)
    return np.concatenate(parts) if parts else np.zeros((0, 0), dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-csv", required=True)
    ap.add_argument("--splits-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="pipeline check only: rows per split")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--encoder-id", default=DEFAULT_ENCODER)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max-seq-length", type=int, default=192)
    ap.add_argument("--target-chars", type=int, default=500)
    ap.add_argument("--max-chunks", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261124)
    a = ap.parse_args()

    settings = {
        "encoder": a.encoder_id,
        "revision": a.revision,
        "target_chars": a.target_chars,
        "max_chunks": a.max_chunks,
        "max_seq_length": a.max_seq_length,
        "limit": a.limit,
        "seed": a.seed,
    }
    key = hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Reading data.csv (can take a minute)...", flush=True)
    data, info = load_tc(a.data_csv, a.splits_dir, limit=a.limit, seed=a.seed)
    if info["split_column_mismatch"]:
        print(
            f"WARNING: {info['split_column_mismatch']} rows have a different split in data.csv; "
            "official split files are used."
        )
    embed, resolved = make_embedder(
        a.encoder_id, a.revision, a.device, a.max_seq_length, a.batch_size
    )
    print(f"Encoder {a.encoder_id} revision={resolved}", flush=True)

    arrays, counts = {}, {}
    for s in SPLITS:
        rows = data[s]
        X = encode_rows(
            rows, embed, out / f"cache_{key}", s, target=a.target_chars, max_chunks=a.max_chunks
        )
        arrays[f"X_{s}"] = X
        arrays[f"y_{s}"] = np.array([r["label"] for r in rows], dtype=np.int64)
        arrays[f"ids_{s}"] = np.array([r["article_id"] for r in rows])
        arrays[f"group_{s}"] = np.array([r["group"] for r in rows])
        counts[s] = {str(c): int((arrays[f"y_{s}"] == c).sum()) for c in (0, 1, 2, -100)}

    tmp = out / "features.tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, out / "features.npz")
    meta = {
        "encoder_id": a.encoder_id,
        "encoder_revision_requested": a.revision,
        "encoder_revision_resolved": resolved,
        "settings": settings,
        "settings_key": key,
        "chunking": {
            "target_chars": a.target_chars,
            "max_chunks": a.max_chunks,
            "max_seq_length": a.max_seq_length,
        },
        "subset_limit": a.limit,
        "feature_dim": int(arrays["X_train"].shape[1]),
        "label_counts": counts,
        "hashes": release_hashes(a.splits_dir),
        "split_column_mismatch": info["split_column_mismatch"],
        "label_origin": "pseudo",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Done:", out / "features.npz")


if __name__ == "__main__":
    main()
