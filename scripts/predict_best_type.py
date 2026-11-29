"""Run the released PhoBERT and SigLIP rank ensemble on one article."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoTokenizer, SiglipVisionModel

from scripts.finetune_type import TypeEncoder, encode
from src.common.contracts import TYPES


def predict(bundle, title, content, image, device):
    import py_vncorenlp

    bundle = bundle.resolve()
    config = json.loads((bundle / "ensemble.json").read_text(encoding="utf-8"))
    if config["labels"] != list(TYPES):
        raise ValueError("Unexpected label order")
    backbone = bundle / "phobert"
    original_directory = Path.cwd()
    try:
        segmenter = py_vncorenlp.VnCoreNLP(
            annotators=["wseg"], save_dir=str(bundle / "vncorenlp"), max_heap_size="-Xmx1g"
        )
    finally:
        os.chdir(original_directory)
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True, use_fast=False)
    ids, mask = encode(
        [{"title": title, "content": content}],
        tokenizer,
        config["length"],
        segmenter.word_segment,
        focus=True,
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = AutoImageProcessor.from_pretrained(
        bundle / "siglip-vision", use_fast=False, local_files_only=True
    )
    vision = (
        SiglipVisionModel.from_pretrained(
            bundle / "siglip-vision", torch_dtype=dtype, local_files_only=True
        )
        .to(device)
        .eval()
    )
    with Image.open(image) as source:
        pixels = processor(images=source.convert("RGB"), return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        vector = vision(pixel_values=pixels.to(device, dtype=dtype)).pooler_output.float()
        vector = torch.nn.functional.normalize(vector, dim=-1).half().float()
    del vision

    with np.load(bundle / "calibration_scores.npz") as data:
        ranks = data["scores"]
    model = TypeEncoder(str(backbone), None, config["layers"], image_dim=vector.shape[-1]).eval()
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    combined = np.zeros(len(TYPES), dtype=float)
    for member in config["members"]:
        weights = torch.load(bundle / member["checkpoint"], weights_only=True, map_location="cpu")
        if (
            not expected <= weights.keys()
            or model.load_state_dict(weights, strict=False).unexpected_keys
        ):
            raise ValueError(f"Invalid checkpoint {member['checkpoint']}")
        model.to(device)
        with (
            torch.inference_mode(),
            torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"),
        ):
            scores = (
                model(ids.to(device), mask.to(device), vector).float().sigmoid().cpu().numpy()[0]
            )
        reference = ranks[member["rank_index"]]
        for index, score in enumerate(scores):
            combined[index] += (
                member["weight"]
                * np.searchsorted(reference[:, index], score, side="right")
                / len(reference)
            )
    return {
        label: {"prediction": int(value >= cut), "percentile_score": float(value)}
        for label, value, cut in zip(TYPES, combined, config["thresholds"])
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--content-file", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    output = predict(
        args.bundle,
        args.title,
        args.content_file.read_text(encoding="utf-8-sig"),
        args.image,
        torch.device(args.device),
    )
    print(json.dumps(output, indent=2))
