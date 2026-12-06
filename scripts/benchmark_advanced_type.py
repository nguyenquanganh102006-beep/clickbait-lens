"""Measure extraction and inference separately on the frozen validation shortlist."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from huggingface_hub import snapshot_download
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, SiglipVisionModel

from src.common.dataset import file_sha256
from src.common.runtime import load_checkpoint, write_json
from src.type_classification.advanced import AdvancedTypeModel, EXPERIMENTS, IMAGE_MODALITIES
from src.type_classification.features import dataset_rows, encode_images, encode_text


def load_encoder(settings, device):
    snapshot = snapshot_download(
        settings["model"], revision=settings["revision"], local_files_only=True
    )
    dtype = torch.float16 if settings["dtype"] == "fp16" else torch.float32
    if settings["modality"] == "text":
        model = AutoModel.from_pretrained(snapshot, torch_dtype=dtype)
        processor = AutoTokenizer.from_pretrained(snapshot)
    else:
        model = SiglipVisionModel.from_pretrained(snapshot, torch_dtype=dtype)
        processor = AutoImageProcessor.from_pretrained(snapshot, use_fast=False)
    return model.to(device).eval(), processor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen GPU recipe needs CUDA")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    locked = json.loads(args.frozen.read_text(encoding="utf-8"))
    rows = dataset_rows(args.dataset_root, "validation")[:32]
    text_settings = locked["text_settings"]
    text_model, tokenizer = load_encoder(text_settings, device)
    image_model, processor = load_encoder(locked["image_settings"], device)

    def extract(include_image):
        arrays = encode_text(
            rows,
            text_model,
            tokenizer,
            device,
            32,
            text_settings["chunks"],
            text_settings["length"],
        )
        if include_image:
            arrays.update(
                encode_images(rows, image_model, processor, args.dataset_root, device, 16)
            )
        return {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}

    def measure(action, n):
        elapsed = []
        for _ in range(n):
            torch.cuda.synchronize()
            start = time.perf_counter()
            action()
            torch.cuda.synchronize()
            elapsed.append((time.perf_counter() - start) * 1000)
        return statistics.median(elapsed)

    results = []
    with torch.inference_mode():
        for item in locked["runs"]:
            if item["seed"] != 42:
                continue
            exp = item["experiment"]
            include_image = EXPERIMENTS[exp][0] in IMAGE_MODALITIES
            cached = extract(include_image)
            model = AdvancedTypeModel(
                exp,
                cached["title"].shape[-1],
                cached["image"].shape[-1] if include_image else 0,
                cached["content"].shape[1],
                torch.zeros(5, 5),
            )
            checkpoint = ROOT / item["checkpoint"]
            if file_sha256(checkpoint) != item["checkpoint_sha256"]:
                raise ValueError("Checkpoint bytes differ from the shortlist")
            load_checkpoint(
                checkpoint,
                model,
                expected_split_sha256=locked["split_sha256"],
                expected_schema_sha256=locked["schema_sha256"],
            )
            model.to(device).eval()
            model(cached)
            results.append(
                {
                    "experiment": exp,
                    "batch_size": len(rows),
                    "seed": 42,
                    "extraction_ms": measure(lambda: extract(include_image), 5),
                    "cached_head_ms": measure(lambda: model(cached), 30),
                    "end_to_end_ms": measure(lambda: model(extract(include_image)), 5),
                }
            )
    write_json(
        args.output,
        {
            "gpu": torch.cuda.get_device_name(),
            "split": "validation",
            "timing": "median milliseconds per warm batch, includes transfer; excludes model loading and CSV read",
            "results": results,
        },
    )


if __name__ == "__main__":
    main()
