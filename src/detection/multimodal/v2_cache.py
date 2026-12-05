"""Embedding cache for dataset v2, reusing the v1 cache wherever an article is unchanged.

Reads data_v2.csv and the v2 split files directly (no manifest or label schema needed), so it
works with any file names. Only articles that are new in v2, or whose title/content/image
hash changed since v1, are embedded again. Output has the same layout as the v1 cache (one
folder per split) plus, in meta.json, `groups` (leakage_group_id) and `v1_split` (the v1 split
of an article, or null if it is new in v2); the evaluation uses them to avoid leakage.

    python -m src.detection.multimodal.v2_cache --v1-cache <cache_by_split> \
        --v1-csv <data.csv> --v2-csv <data_v2.csv> --splits-dir <v2 splits folder> \
        --image-root <folder holding the image files> --out-dir <cache_v2>
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from src.common.dataset import read_csv

from .extract_embeddings import FEATURES, SPLITS, _chunks, _ImageTf, _mean_pool

NEED = ("article_id", "title", "content", "image_path", "clickbait_label", "source")


def _scan_csv(csv_path, wanted=None):
    """One pass over a big csv: fingerprint of every article, and the NEED columns of `wanted`."""
    csv.field_size_limit(10_000_000)
    fps, rows = {}, {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        absent = [c for c in ("article_id", "title", "content") if c not in reader.fieldnames]
        if wanted is not None:
            absent += [c for c in NEED if c not in reader.fieldnames]
        if absent:
            raise ValueError(f"{csv_path}: missing columns {sorted(set(absent))}")
        for r in reader:
            key = "\x1f".join((r.get(k) or "") for k in ("title", "content", "image_sha256"))
            fps[r["article_id"]] = hashlib.sha1(key.encode("utf-8")).hexdigest()
            if wanted is not None and r["article_id"] in wanted:
                rows[r["article_id"]] = {k: r[k] for k in NEED}
    return fps, rows


class _Rows:
    """Minimal image dataset over selected csv rows; the image path rules match ClickbaitDataset.

    name_mode "path":         file = image_root / image_path without its leading "images/".
    name_mode "strip-prefix": same, but the leading "<prefix>_" of the file name is dropped
                              (duan_2401_1.jpg -> 2401_1.jpg), for image folders that use the
                              bare article number.
    """

    def __init__(self, rows, image_root, name_mode="path"):
        self.rows, self.image_root, self.name_mode = rows, Path(image_root), name_mode
        self.image_transform = None

    def __len__(self):
        return len(self.rows)

    def file_for(self, i):
        rel = Path(self.rows[i]["image_path"].replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts or rel.parts[0] != "images":
            raise ValueError("Unsafe image path")
        name = re.sub(r"^[^_]+_", "", rel.name) if self.name_mode == "strip-prefix" else rel.name
        return self.image_root / Path(*rel.parts[1:-1]) / name

    def __getitem__(self, i):
        with Image.open(self.file_for(i)) as im:
            return self.image_transform(im.convert("RGB"))


def embed_rows(
    datasets,
    *,
    text_model,
    text_revision,
    image_model,
    image_revision,
    device,
    ckpt_dir=None,
    block=2000,
    batch_size=32,
    chunk_words=200,
    max_chunks=5,
    num_workers=2,
):
    """Embeddings for ds.rows of each dataset (float16, rows in the order of ds.rows).

    Work is done in blocks of `block` rows. With ckpt_dir every finished block is saved, so a
    stopped run resumes where it left off (finished blocks are loaded, not recomputed).
    """
    import time

    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    out = {s: {} for s in datasets}

    def run_blocks(name, s, ds, fn):
        parts, t0 = [], time.time()
        for start in range(0, len(ds), block):
            end = min(start + block, len(ds))
            path = Path(ckpt_dir) / f"{s}_{name}_{start:06d}.npy" if ckpt_dir else None
            if path is not None and path.exists():
                parts.append(np.load(path))
                continue
            arr = fn(start, end).astype("float16")
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, arr)
            parts.append(arr)
            print(f"{s} {name}: {end}/{len(ds)} ({time.time() - t0:.0f}s)", flush=True)
        return np.concatenate(parts)

    proc = AutoImageProcessor.from_pretrained(image_model, revision=image_revision)
    vit = AutoModel.from_pretrained(image_model, revision=image_revision).to(device, dtype).eval()

    def image_block(ds):
        def fn(start, end):
            sub = _Rows(ds.rows[start:end], ds.image_root, ds.name_mode)
            sub.image_transform = _ImageTf(proc)
            loader = torch.utils.data.DataLoader(
                sub, batch_size=batch_size, shuffle=False, num_workers=num_workers
            )
            embs = []
            with torch.no_grad():
                for x in loader:
                    h = vit(pixel_values=x.to(device, dtype)).last_hidden_state[:, 0]
                    embs.append(h.float().cpu().numpy())
            return np.concatenate(embs)

        return fn

    for s, ds in datasets.items():
        if len(ds):
            out[s]["img_vit"] = run_blocks("img_vit", s, ds, image_block(ds))
    del vit
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(text_model, revision=text_revision)
    enc = AutoModel.from_pretrained(text_model, revision=text_revision).to(device, dtype).eval()

    @torch.no_grad()
    def embed(texts, max_len, bs):
        res = []
        for i in range(0, len(texts), bs):
            b = tok(
                texts[i : i + bs],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            h = _mean_pool(enc(**b).last_hidden_state, b["attention_mask"])
            res.append(h.float().cpu().numpy())
        return np.concatenate(res)

    def title_fn(ds):
        return lambda a, b: embed([r["title"] or "" for r in ds.rows[a:b]], 64, 64)

    def content_fn(ds):
        def fn(a, b):
            flat, owner = [], []
            for i, r in enumerate(ds.rows[a:b]):
                for c in _chunks(r["content"] or "", chunk_words, max_chunks):
                    flat.append(c)
                    owner.append(i)
            ce, owner = embed(flat, 256, 32), np.array(owner)
            acc = np.zeros((b - a, ce.shape[1]), "float32")
            np.add.at(acc, owner, ce)
            return acc / np.bincount(owner, minlength=b - a)[:, None]

        return fn

    for s, ds in datasets.items():
        if len(ds):
            out[s]["title_xlmr"] = run_blocks("title_xlmr", s, ds, title_fn(ds))
            out[s]["content_xlmr"] = run_blocks("content_xlmr", s, ds, content_fn(ds))
    return out


def build_v2_cache(
    v1_cache,
    v1_csv,
    v2_csv,
    splits_dir,
    image_root,
    out_dir,
    *,
    device="cuda",
    image_name_mode="path",
    smoke=None,
    **kw,
):
    # 1) index the v1 cache by article_id
    pos, v1_split, arrs, offset = {}, {}, {n: [] for n in FEATURES}, 0
    for s in SPLITS:
        d = Path(v1_cache) / s
        ids = json.loads((d / "meta.json").read_text(encoding="utf-8"))["article_ids"]
        for n in FEATURES:
            arrs[n].append(np.load(d / f"{n}.npy"))
        for i, a in enumerate(ids):
            pos[a], v1_split[a] = offset + i, s
        offset += len(ids)
    arrs = {n: np.concatenate(v) for n, v in arrs.items()}

    # 2) v2 split members, and the rows they refer to
    members = {s: read_csv(Path(splits_dir) / f"{s}.csv") for s in SPLITS}
    for s, m in members.items():
        if m and ("leakage_group_id" not in m[0] or "article_id" not in m[0]):
            raise ValueError(f"{s}.csv needs columns article_id and leakage_group_id")
    wanted = {r["article_id"] for m in members.values() for r in m}
    fp1, _ = _scan_csv(v1_csv)
    fp2, rows2 = _scan_csv(v2_csv, wanted)
    lost = wanted - set(rows2)
    if lost:
        raise ValueError(f"{len(lost)} split ids are not in {v2_csv}, e.g. {sorted(lost)[:3]}")

    # 3) an article is reusable if it is in v1 and title, content and image hash are unchanged
    reusable = {a for a in pos if fp1.get(a) == fp2.get(a) and a in wanted}
    print(
        f"v2 split articles: {len(wanted)} | in v1 cache: {len(wanted & set(pos))} | "
        f"reusable: {len(reusable)} | to embed: {len(wanted) - len(reusable)}",
        flush=True,
    )

    full = {s: [rows2[r["article_id"]] for r in members[s]] for s in SPLITS}
    datasets = {
        s: _Rows(
            [r for r in full[s] if r["article_id"] not in reusable], image_root, image_name_mode
        )
        for s in SPLITS
    }
    check = {}
    if smoke:
        # Quick dry run, nothing is written to out_dir. Besides a few new articles per split it
        # re-embeds a few articles that are in the v1 cache, to confirm that this machine's
        # pipeline reproduces the cached v1 embeddings (the new and reused rows are mixed later).
        for sp, d in datasets.items():
            reuse = [r for r in full[sp] if r["article_id"] in reusable]
            reuse = [
                r for r in reuse if _Rows([r], image_root, image_name_mode).file_for(0).exists()
            ]
            check[sp] = reuse[:smoke]
            d.rows = d.rows[:smoke] + check[sp]
    new = embed_rows(
        datasets,
        text_model=kw.get("text_model", "xlm-roberta-base"),
        text_revision=kw.get("text_revision"),
        image_model=kw.get("image_model", "google/vit-base-patch16-224-in21k"),
        image_revision=kw.get("image_revision"),
        device=device,
        ckpt_dir=None if smoke else Path(out_dir) / "_partial",
        batch_size=kw.get("batch_size", 32),
        num_workers=kw.get("num_workers", 2),
    )

    if smoke:
        worst = 1.0
        for sp, feats in new.items():
            n_new = len(datasets[sp]) - len(check[sp])
            for n, arr in feats.items():
                print(f"smoke {sp} {n}: shape {arr.shape}, finite {bool(np.isfinite(arr).all())}")
                if not check[sp]:
                    continue
                ref = np.stack([arrs[n][pos[r["article_id"]]] for r in check[sp]]).astype("float32")
                got = arr[n_new:].astype("float32")
                cos = (ref * got).sum(1) / (
                    np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1) + 1e-9
                )
                worst = min(worst, float(cos.min()))
                print(
                    f"smoke {sp} {n}: cosine with the v1 cache, mean {cos.mean():.4f}, min {cos.min():.4f}"
                )
        verdict = (
            "OK" if worst >= 0.97 else "WARNING: differs from the v1 cache, do not mix them yet"
        )
        print(
            f"smoke done, lowest cosine {worst:.4f} -> {verdict}. Nothing was written.", flush=True
        )
        return

    # 4) assemble each split in the order of its split file
    for s in SPLITS:
        rows = full[s]
        where_new = {r["article_id"]: i for i, r in enumerate(datasets[s].rows)}
        d = Path(out_dir) / s
        d.mkdir(parents=True, exist_ok=True)
        for n in FEATURES:
            mat = np.empty((len(rows), arrs[n].shape[1]), "float16")
            for i, r in enumerate(rows):
                a = r["article_id"]
                mat[i] = arrs[n][pos[a]] if a in reusable else new[s][n][where_new[a]]
            np.save(d / f"{n}.npy", mat)
        meta = {
            "article_ids": [r["article_id"] for r in rows],
            "labels": [int(r["clickbait_label"]) for r in rows],
            "sources": [r["source"] for r in rows],
            "groups": [m["leakage_group_id"] for m in members[s]],
            "v1_split": [v1_split.get(r["article_id"]) for r in rows],
        }
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        print(s, len(rows), "new in v2:", sum(v is None for v in meta["v1_split"]), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--v1-cache", required=True)
    p.add_argument("--v1-csv", required=True, help="the v1 data.csv")
    p.add_argument("--v2-csv", required=True, help="data_v2.csv")
    p.add_argument(
        "--splits-dir", required=True, help="folder with train/validation/test.csv of v2"
    )
    p.add_argument("--image-root", required=True)
    p.add_argument("--image-name-mode", choices=["path", "strip-prefix"], default="path")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    p.add_argument(
        "--smoke", type=int, metavar="N", help="dry run on N articles per split, writes nothing"
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--text-revision")
    p.add_argument("--image-revision")
    a = p.parse_args()
    import torch

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)
    build_v2_cache(
        a.v1_cache,
        a.v1_csv,
        a.v2_csv,
        a.splits_dir,
        a.image_root,
        a.out_dir,
        device=device,
        image_name_mode=a.image_name_mode,
        smoke=a.smoke,
        text_revision=a.text_revision,
        image_revision=a.image_revision,
        batch_size=a.batch_size,
        num_workers=a.num_workers,
    )


if __name__ == "__main__":
    main()
