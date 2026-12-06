"""Local inference for the locked Type ensemble and deployable v2 baselines."""

from io import BytesIO
import ipaddress
import json
import os
from pathlib import Path
import socket
from urllib.parse import urljoin, urlsplit

import joblib
import numpy as np
from PIL import Image
import requests
from scipy.special import softmax
import torch
from huggingface_hub import snapshot_download
from transformers import AutoImageProcessor, AutoTokenizer, SiglipVisionModel

from demo.train_models import BODY_LIMIT, FIELDS, decision, matrix
from scripts.finetune_type import TypeEncoder, encode
from src.common.contracts import TYPES
from src.common.dataset import file_sha256
from src.type_classification.features import VISION_MODEL, VISION_REVISION


def image_from_url(url):
    for _ in range(4):
        parts = urlsplit(url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username
                or parts.password or parts.port not in {None, 80, 443}):
            raise ValueError("Invalid image endpoint")
        addresses = socket.getaddrinfo(parts.hostname, None)
        if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
            raise ValueError("Image endpoint is not public")
        with requests.get(url, timeout=(5, 12), stream=True, allow_redirects=False) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers["Location"])
                continue
            response.raise_for_status()
            payload = bytearray()
            for chunk in response.iter_content(65536):
                payload.extend(chunk)
                if len(payload) > 6_000_000:
                    raise ValueError("Image exceeds limit")
            with Image.open(BytesIO(payload)) as image:
                if image.width * image.height > 18_000_000:
                    raise ValueError("Image dimensions exceed limit")
                return image.convert("RGB")
    raise ValueError("Too many image redirects")


class Predictor:
    def __init__(self, tabular, frozen, device):
        import py_vncorenlp

        self.device = torch.device(device)
        self.tabular = joblib.load(tabular)
        self.tabular_id = file_sha256(tabular)[:12]
        receipt = json.loads(frozen.read_text(encoding="utf-8"))
        for path, digest in receipt["inputs_sha256"].items():
            if file_sha256(path) != digest:
                raise ValueError(f"Frozen input changed: {path}")
        self.type_id = file_sha256(frozen)[:12]
        self.recipe = receipt["roles"]["candidate"]
        configs = {}
        self.models = {}
        for index, directory in receipt["members"].items():
            directory = Path(directory)
            cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
            configs[int(index)] = cfg
            backbone = Path(cfg["phobert"]).resolve()
            if file_sha256(backbone / "pytorch_model.bin") != cfg["backbone_weights_sha256"]:
                raise ValueError("PhoBERT backbone digest mismatch")
            model = TypeEncoder(str(backbone), None, cfg["layers"])
            weights = torch.load(directory / "trainable.pt", map_location="cpu", weights_only=True)
            required = {name for name, value in model.named_parameters() if value.requires_grad}
            if not required <= weights.keys() or model.load_state_dict(weights, strict=False).unexpected_keys:
                raise ValueError("Checkpoint does not match PhoBERT")
            self.models[int(index)] = model.to(self.device).eval()
        self.config = configs[0]
        if any(any(cfg[field] != self.config[field] for field in
                   ("phobert", "word_segmenter", "length", "focus_body")) for cfg in configs.values()):
            raise ValueError("Type models use incompatible tokenization")
        self.tokenizer = AutoTokenizer.from_pretrained(self.config["phobert"], local_files_only=True,
                                                       use_fast=False)
        segmenter = Path(self.config["word_segmenter"]).resolve()
        if (segmenter / "revision.txt").read_text().strip() != self.config["word_segmenter_revision"]:
            raise ValueError("Incorrect word segmenter")
        previous = Path.cwd()
        try:
            self.segment = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(segmenter),
                                                   max_heap_size="-Xmx1g").word_segment
        finally:
            os.chdir(previous)
        vision = snapshot_download(VISION_MODEL, revision=VISION_REVISION, local_files_only=True)
        self.processor = AutoImageProcessor.from_pretrained(vision, use_fast=False)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.vision = SiglipVisionModel.from_pretrained(vision, torch_dtype=dtype).to(self.device).eval()
        if self.recipe["score_kind"] != "probability":
            raise ValueError("Demo expects the locked probability ensemble")

    @torch.inference_mode()
    def predict(self, row):
        vectors = self.tabular["vectorizers"]
        title = vectors["title"].transform([row["title"]])
        body = vectors["body"].transform([row["body"][:BODY_LIMIT]])
        image = None
        if row["image_url"]:
            try:
                image = image_from_url(row["image_url"])
            except (OSError, ValueError, requests.RequestException, Image.DecompressionBombError):
                pass
        vision = None
        if image is not None:
            pixels = self.processor(images=image, return_tensors="pt")["pixel_values"]
            output = self.vision(pixel_values=pixels.to(self.device, dtype=self.vision.dtype))
            vision = torch.nn.functional.normalize(output.pooler_output.float(), dim=-1).cpu().numpy()

        outputs = {}
        for field in FIELDS:
            if field in {"consistency_ti", "consistency_ic"} and vision is None:
                outputs[field] = {"label": "Insufficient Evidence", "probabilities": None,
                                  "reason": "image_unavailable"}
                continue
            model, offsets = self.tabular["models"][field]
            raw = decision(model, matrix(field, title, body, vision))[0] + offsets
            probabilities = softmax(raw)
            probabilities = dict(zip(map(str, model.classes_), probabilities.tolist()))
            outputs[field] = {"label": max(probabilities, key=probabilities.get),
                              "probabilities": probabilities, "score_kind": "normalized_margin"}
        ids, mask = encode([{"title": row["title"], "content": row["body"]}], self.tokenizer,
                           self.config["length"], self.segment, focus=self.config["focus_body"])
        ids, mask = ids.to(self.device), mask.to(self.device)
        scores = {}
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            for index, model in self.models.items():
                scores[index] = model(ids, mask).float().sigmoid().cpu().numpy()[0]
        combined = np.mean([scores[i] for i in self.recipe["members"]], axis=0)
        if label := self.recipe.get("baseline_only_label"):
            column = TYPES.index(label)
            combined[column] = scores[0][column]
        thresholds = self.recipe["thresholds"]
        types = {field: {"label": int(value >= cut), "probability": float(value), "threshold": cut}
                 for field, value, cut in zip(TYPES, combined, thresholds)}
        return {
            "detection": (self.tabular_id, outputs.pop("clickbait_label")),
            "type": (self.type_id, types),
            "consistency": (self.tabular_id, outputs),
        }
