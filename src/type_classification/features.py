"""Frozen embeddings for the official dataset, cached once per modality."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.common.dataset import read_csv, file_sha256
from src.common.contracts import TYPES

TEXT_MODEL = "intfloat/multilingual-e5-small"
VISION_MODEL = "google/siglip-base-patch16-224"
TEXT_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
VISION_REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
TOKEN = re.compile(r"\w+", re.UNICODE)


def dataset_rows(root, split):
    records = {r["article_id"]: r for r in read_csv(root / "data.csv")}
    rows = [records[r["article_id"]] for r in read_csv(root / "splits" / f"{split}.csv")]
    if any(r["split"] != split for r in rows):
        raise ValueError("Split does not match dataset")
    return rows


def select_chunks(tokenizer, title, body, limit, length):
    terms = set(TOKEN.findall(title.casefold()))
    ids = tokenizer(body, add_special_tokens=False, verbose=False)["input_ids"]
    chunks = [ids[i : i + length] for i in range(0, max(1, len(ids) - 32), length - 32)]
    if len(chunks) <= limit:
        return chunks
    scores = [
        len(terms.intersection(TOKEN.findall(s.casefold()))) for s in tokenizer.batch_decode(chunks)
    ]
    selected = sorted(range(1, len(chunks) - 1), key=lambda i: (-scores[i], i))
    return [chunks[i] for i in sorted([0, len(chunks) - 1, *selected[: limit - 2]])]


def encode_text(rows, model, tokenizer, device, batch_size, chunks, length):
    title = np.empty((len(rows), model.config.hidden_size), dtype=np.float16)
    content = np.zeros((len(rows), chunks, model.config.hidden_size), dtype=np.float16)
    mask = np.zeros((len(rows), chunks), dtype=bool)
    prefix = tokenizer("query: ", add_special_tokens=False)["input_ids"]
    special = tokenizer.num_special_tokens_to_add()
    if length + len(prefix) + special > 512:
        raise ValueError("Chunk length exceeds the encoder limit")
    sequences, positions = [], []
    for i, row in enumerate(rows):
        sequences.append(
            tokenizer("query: " + row["title"], truncation=True, max_length=64)["input_ids"]
        )
        positions.append((i, -1))
        for j, chunk in enumerate(
            select_chunks(tokenizer, row["title"], row["content"], chunks, length)
        ):
            sequences.append(tokenizer.build_inputs_with_special_tokens(prefix + chunk))
            positions.append((i, j))
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    for start in range(0, len(order), batch_size):
        indexes = order[start : start + batch_size]
        batch = tokenizer.pad(
            {"input_ids": [sequences[i] for i in indexes]},
            pad_to_multiple_of=8,
            return_tensors="pt",
        ).to(device)
        hidden = model(**batch).last_hidden_state.float()
        keep = batch["attention_mask"].unsqueeze(-1)
        vectors = (
            torch.nn.functional.normalize((hidden * keep).sum(1) / keep.sum(1), dim=-1)
            .cpu()
            .numpy()
        )
        for index, vector in zip(indexes, vectors):
            i, j = positions[index]
            if j == -1:
                title[i] = vector
            else:
                content[i, j] = vector
                mask[i, j] = True
    return {"title": title, "content": content, "content_mask": mask}


def encode_images(rows, model, processor, root, device, batch_size):
    vectors = []
    for start in range(0, len(rows), batch_size):
        images = []
        for row in rows[start : start + batch_size]:
            with Image.open(root / row["image_path"]) as image:
                images.append(image.convert("RGB"))
        pixels = processor(images=images, return_tensors="pt")["pixel_values"]
        encoded = model(pixel_values=pixels.to(device, dtype=model.dtype)).pooler_output.float()
        vectors.append(
            torch.nn.functional.normalize(encoded, dim=-1).cpu().numpy().astype(np.float16)
        )
    return {"image": np.concatenate(vectors), "image_mask": np.ones(len(rows), dtype=bool)}


def cache_features(root, output, splits, modality, device, batch_size, chunks, length, limit=None):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, SiglipVisionModel

    name = TEXT_MODEL if modality == "text" else VISION_MODEL
    revision = TEXT_REVISION if modality == "text" else VISION_REVISION
    files = ["config.json", "model.safetensors", "preprocessor_config.json"]
    if modality == "text":
        files += ["tokenizer*.json", "sentencepiece.bpe.model", "special_tokens_map.json"]
    try:
        snapshot = Path(snapshot_download(name, revision=revision, local_files_only=True))
        if not (snapshot / "model.safetensors").is_file():
            raise LocalEntryNotFoundError("Model weights absent from hub cache")
    except LocalEntryNotFoundError:
        # local_dir avoids requiring Windows symlink privileges.
        snapshot = Path(
            snapshot_download(
                name,
                revision=revision,
                allow_patterns=files,
                local_dir=output / "encoders" / revision,
            )
        )
    settings = {
        "version": 1,
        "model": name,
        "revision": revision,
        "split_sha256": file_sha256(root / "split_assignments.csv"),
        "data_sha256": file_sha256(root / "data.csv"),
        "modality": modality,
        "limit": limit,
        "dtype": "fp16" if device.type == "cuda" else "fp32",
        "chunks": chunks if modality == "text" else None,
        "length": length if modality == "text" else None,
    }
    if modality == "image":
        settings["image_manifest_sha256"] = file_sha256(root / "image_manifest.csv")
    identity = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    directory = output / f"{modality}-{identity}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if modality == "text":
        processor = AutoTokenizer.from_pretrained(snapshot)
        model = AutoModel.from_pretrained(snapshot, torch_dtype=dtype)
    else:
        processor = AutoImageProcessor.from_pretrained(snapshot, use_fast=False)
        model = SiglipVisionModel.from_pretrained(snapshot, torch_dtype=dtype)
    model.to(device).eval()
    print(f"Cache: {directory}", flush=True)
    for split in splits:
        rows = dataset_rows(root, split)[:limit]
        for start in range(0, len(rows), 512):
            shard = rows[start : start + 512]
            ids = [r["article_id"] for r in shard]
            path = directory / f"{split}-{start:06}.npz"
            if path.exists():
                with np.load(path) as cached:
                    if cached["ids"].tolist() != ids:
                        raise ValueError(f"Unexpected cached IDs: {path}")
                continue
            with torch.inference_mode():
                if modality == "text":
                    arrays = encode_text(
                        shard, model, processor, device, batch_size, chunks, length
                    )
                else:
                    arrays = encode_images(shard, model, processor, root, device, batch_size)
            if not all(np.isfinite(v).all() for v in arrays.values()):
                raise ValueError(f"Nonfinite embeddings: {path}")
            temporary = path.with_suffix(".tmp.npz")
            np.savez(temporary, ids=ids, **arrays)
            temporary.replace(path)
            print(f"{modality} {split}: {start + len(shard)}/{len(rows)}", flush=True)
    return directory


def load_features(root, split, text_cache, image_cache=None):
    arrays = {}
    ids = None
    settings = json.loads((text_cache / "settings.json").read_text())
    for cache in [text_cache, image_cache]:
        if cache is None:
            continue
        metadata = json.loads((cache / "settings.json").read_text())
        if metadata["split_sha256"] != file_sha256(root / "split_assignments.csv") or metadata[
            "data_sha256"
        ] != file_sha256(root / "data.csv"):
            raise ValueError("Cache belongs to a different dataset")
        pieces = {}
        for path in sorted(cache.glob(f"{split}-*.npz")):
            with np.load(path) as shard:
                for field in shard.files:
                    pieces.setdefault(field, []).append(shard[field])
        values = {field: np.concatenate(parts) for field, parts in pieces.items()}
        cache_ids = values.pop("ids").tolist()
        if ids is not None and ids != cache_ids:
            raise ValueError("Text and image cache IDs differ")
        ids = cache_ids
        arrays.update(values)
    rows = dataset_rows(root, split)[: settings["limit"]]
    if ids != [r["article_id"] for r in rows]:
        raise ValueError(f"Incomplete or inconsistent {split} cache")
    arrays["types"] = np.asarray(
        [[int(r[f"type_{t}"]) for t in TYPES] for r in rows], dtype=np.float32
    )
    arrays["detection"] = np.asarray([int(r["clickbait_label"]) for r in rows], dtype=np.float32)
    if not np.isin(arrays["types"], [0, 1]).all() or not np.array_equal(
        arrays["types"].max(axis=1), arrays["detection"]
    ):
        raise ValueError("Invalid or inconsistent labels in dataset")
    return ids, {k: torch.from_numpy(v) for k, v in arrays.items()}
