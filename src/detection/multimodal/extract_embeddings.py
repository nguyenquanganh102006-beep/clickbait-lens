"""Per-split embedding caches (title, content, image) for multimodal detection.

Cache layout, one folder per official split, rows in the order of splits/<split>.csv:
    <cache>/<split>/{img_vit,title_xlmr,content_xlmr}.npy   (float16, N x 768)
    <cache>/<split>/meta.json                                (article_ids, labels, sources)

Two entry points:
  * import_legacy_cache: reorder an existing cache that is in data.csv order (no GPU).
  * extract: compute embeddings with the shared ClickbaitDataset (needs the full snapshot).
`source` is stored for diagnostic grouping only; it is never a model feature.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.common.dataset import ClickbaitDataset, collate_samples, read_csv

SPLITS = ("train", "validation", "test")
FEATURES = ("img_vit", "title_xlmr", "content_xlmr")


def _write_meta(path, ids, labels, sources):
    path.write_text(
        json.dumps({"article_ids": ids, "labels": labels, "sources": sources}), encoding="utf-8"
    )


def import_legacy_cache(legacy_dir, data_csv, dataset_root, out_dir):
    """Re-index embeddings saved in data.csv row order into the official split order."""
    csv.field_size_limit(10_000_000)
    ids, labels, sources = [], [], []
    with open(data_csv, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            ids.append(r["article_id"])
            labels.append(int(r["clickbait_label"]))
            sources.append(r["source"])
    pos = {a: i for i, a in enumerate(ids)}
    arrays = {n: np.load(Path(legacy_dir) / f"{n}.npy", mmap_mode="r") for n in FEATURES}
    for n, a in arrays.items():
        if len(a) != len(ids):
            raise ValueError(f"{n}: {len(a)} rows in cache but {len(ids)} in data.csv")
    for split in SPLITS:
        sid = [r["article_id"] for r in read_csv(Path(dataset_root) / "splits" / f"{split}.csv")]
        idx = np.array([pos[a] for a in sid])
        d = Path(out_dir) / split
        d.mkdir(parents=True, exist_ok=True)
        for n, a in arrays.items():
            np.save(d / f"{n}.npy", np.asarray(a[idx]))
        _write_meta(d / "meta.json", sid, [labels[i] for i in idx], [sources[i] for i in idx])
        print(split, len(sid))


class _ImageTf:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        return self.processor(image, return_tensors="pt")["pixel_values"][0]


def _mean_pool(h, mask):
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1)


def _chunks(text, size, k):
    w = str(text).split()
    return [" ".join(w[i : i + size]) for i in range(0, max(len(w), 1), size)][:k] or [""]


def extract(
    dataset_root,
    image_root,
    out_dir,
    *,
    text_model="xlm-roberta-base",
    text_revision=None,
    image_model="google/vit-base-patch16-224-in21k",
    image_revision=None,
    device="cuda",
    batch_size=32,
    chunk_words=200,
    max_chunks=5,
    num_workers=2,
):
    """image_root is the folder that directly contains the image files (e.g. .../images)."""
    import torch
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    datasets = {
        s: ClickbaitDataset(
            dataset_root,
            s,
            image_root=image_root,
            allow_pseudo_test=True,  # diagnostic only: test labels are pseudo until gold
        )
        for s in SPLITS
    }
    out = Path(out_dir)

    # Pass 1: images (the dataset reads and converts each file to RGB).
    proc = AutoImageProcessor.from_pretrained(image_model, revision=image_revision)
    vit = AutoModel.from_pretrained(image_model, revision=image_revision).to(device).half().eval()
    for s, ds in datasets.items():
        ds.image_transform = _ImageTf(proc)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_samples,
        )
        embs = []
        with torch.no_grad():
            for batch in loader:
                x = torch.stack([f["image"] for f in batch["features"]]).to(device).half()
                embs.append(vit(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy())
        (out / s).mkdir(parents=True, exist_ok=True)
        np.save(out / s / "img_vit.npy", np.concatenate(embs).astype("float16"))
        _write_meta(
            out / s / "meta.json",
            [r["article_id"] for r in ds.rows],
            [int(r["clickbait_label"]) for r in ds.rows],
            [r["source"] for r in ds.rows],
        )
    del vit
    torch.cuda.empty_cache()

    # Pass 2: text (read ds.rows directly, no image decoding).
    tok = AutoTokenizer.from_pretrained(text_model, revision=text_revision)
    enc = AutoModel.from_pretrained(text_model, revision=text_revision).to(device).half().eval()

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

    for s, ds in datasets.items():
        titles = [r["title"] or "" for r in ds.rows]
        np.save(out / s / "title_xlmr.npy", embed(titles, 64, 64).astype("float16"))
        content = []
        for start in range(0, len(ds.rows), 1000):
            flat, owner = [], []
            for i, r in enumerate(ds.rows[start : start + 1000]):
                for c in _chunks(r["content"] or "", chunk_words, max_chunks):
                    flat.append(c)
                    owner.append(i)
            ce = embed(flat, 256, 32)
            owner = np.array(owner)
            n = owner.max() + 1
            acc = np.zeros((n, ce.shape[1]), "float32")
            np.add.at(acc, owner, ce)
            content.append(acc / np.bincount(owner, minlength=n)[:, None])
        np.save(out / s / "content_xlmr.npy", np.concatenate(content).astype("float16"))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("import-legacy")
    a.add_argument("--legacy-dir", required=True)
    a.add_argument("--data-csv", required=True)
    a.add_argument("--dataset-root", required=True)
    a.add_argument("--out-dir", required=True)
    b = sub.add_parser("extract")
    b.add_argument("--dataset-root", required=True)
    b.add_argument("--image-root", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--text-revision")
    b.add_argument("--image-revision")
    args = p.parse_args()
    if args.cmd == "import-legacy":
        import_legacy_cache(args.legacy_dir, args.data_csv, args.dataset_root, args.out_dir)
    else:
        extract(
            args.dataset_root,
            args.image_root,
            args.out_dir,
            text_revision=args.text_revision,
            image_revision=args.image_revision,
        )


if __name__ == "__main__":
    main()
