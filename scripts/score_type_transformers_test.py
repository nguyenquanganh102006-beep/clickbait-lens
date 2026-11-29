"""Replay saved Type fine-tunes on the fixed pseudo-test split."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from transformers import AutoTokenizer

from scripts.evaluate_finetuned_type import read_json
from scripts.finetune_type import (
    BAMIBERT_PATH,
    NLI_PATH,
    TypeEncoder,
    encode,
    encode_passages,
    score_passages,
)
from scripts.optimize_type_macro import f1_columns
from src.common.contracts import TYPES
from src.common.dataset import ClickbaitDataset, file_sha256, read_csv
from src.type_classification.features import load_features


def inference(root, rows, cfg, directory, device, split, cache, segmenters):
    local = NLI_PATH if cfg.get("nli_encoder") else BAMIBERT_PATH if cfg.get("bamibert") else None
    if local and file_sha256(local / "model.safetensors") != cfg["backbone_weights_sha256"]:
        raise ValueError("Backbone weights differ from the saved run")
    if cfg.get("phobert"):
        backbone, revision = str(Path(cfg["phobert"]).resolve()), None
        segmenter = Path(cfg["word_segmenter"]).resolve()
        if (
            file_sha256(Path(backbone) / "pytorch_model.bin") != cfg["backbone_weights_sha256"]
            or (segmenter / "revision.txt").read_text().strip() != cfg["word_segmenter_revision"]
        ):
            raise ValueError("PhoBERT or its word segmenter changed")
        ids, mask = prepare_phobert(rows, cfg, cache, segmenters)
    else:
        backbone = str(local) if local else cfg["model"]
        revision = cfg["revision"]
        tokenizer = AutoTokenizer.from_pretrained(
            backbone, revision=revision, local_files_only=True
        )
        ids, mask = encode(
            rows,
            tokenizer,
            cfg["length"],
            focus=bool(cfg.get("focus_body")),
            query_prefix=local is None,
        )
    image = None
    if cfg.get("image_cache"):
        cache_ids, data = load_features(
            root, split, Path(cfg["text_cache"]), Path(cfg["image_cache"])
        )
        if cache_ids != [row["article_id"] for row in rows]:
            raise ValueError("Image cache IDs differ from split")
        image = data["image"] * data["image_mask"][:, None]
    model = TypeEncoder(
        backbone,
        revision,
        cfg["layers"],
        auxiliary=bool(cfg.get("aux_tc")),
        image_dim=image.shape[-1] if image is not None else 0,
        subtype=bool(cfg.get("aux_subtype")),
    )
    weights = torch.load(directory / "trainable.pt", map_location="cpu", weights_only=True)
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if (
        not expected <= weights.keys()
        or model.load_state_dict(weights, strict=False).unexpected_keys
    ):
        raise ValueError("Incomplete or incompatible checkpoint")
    model.to(device).eval()
    size = cfg["batch_size"] * 2
    dtype = torch.bfloat16 if cfg.get("amp_dtype") == "torch.bfloat16" else torch.float16
    parts = []
    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"),
    ):
        for i in range(0, len(rows), size):
            batch = slice(i, i + size)
            x, keep = ids[batch].to(device), mask[batch].to(device)
            if cfg.get("passage_source"):
                logits, _ = score_passages(model, x, keep)
            else:
                logits = model(x, keep, image[batch].to(device) if image is not None else None)
            parts.append(logits[:, : len(TYPES)].float().sigmoid().cpu().numpy())
    return np.concatenate(parts)


def score(out, ids, labels, probs, cuts, metadata):
    if (
        probs.shape != labels.shape
        or not np.isfinite(probs).all()
        or np.shape(cuts) != (len(TYPES),)
    ):
        raise ValueError("Invalid test predictions or thresholds")
    pred = probs >= cuts
    tp, fp, fn = (int(value.sum()) for value in (pred & labels, pred & ~labels, ~pred & labels))
    values = f1_columns(labels, pred)
    report = {
        **metadata,
        "split": "test",
        "label_origin": "pseudo",
        "rows": len(ids),
        "macro_f1": float(values.mean()),
        "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "exact_match": float((pred == labels).all(1).mean()),
        "per_label_f1": dict(zip(TYPES, values.tolist())),
        "thresholds": list(cuts),
    }
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "predictions.npz", ids=ids, probabilities=probs, labels=pred)
    temporary = out / "metrics.tmp.json"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(out / "metrics.json")
    print(f"{out.name}: {report['macro_f1']:.6f}", flush=True)


def prepare_phobert(rows, cfg, cache, segmenters):
    backbone = Path(cfg["phobert"]).resolve()
    segmenter = Path(cfg["word_segmenter"]).resolve()
    key = (
        str(backbone),
        str(segmenter),
        cfg["length"],
        bool(cfg.get("focus_body")),
        bool(cfg.get("passage_source")),
        bool(cfg.get("title_only")),
    )
    if key in cache:
        return cache[key]
    if segmenter not in segmenters:
        import py_vncorenlp

        previous = Path.cwd()
        try:
            segmenters[segmenter] = py_vncorenlp.VnCoreNLP(
                annotators=["wseg"], save_dir=str(segmenter), max_heap_size="-Xmx1g"
            )
        finally:
            os.chdir(previous)
    pipeline = segmenters[segmenter]
    tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True, use_fast=False)
    if cfg.get("passage_source"):
        batch = encode_passages(rows, tokenizer, cfg["length"], pipeline.word_segment)
    else:
        batch = encode(
            rows,
            tokenizer,
            cfg["length"],
            pipeline.word_segment,
            focus=bool(cfg.get("focus_body")),
            title_only=bool(cfg.get("title_only")),
        )
    cache[key] = batch
    return batch


def run(args):
    root, output = args.dataset_root, args.output
    torch.set_num_threads(4)
    test = ClickbaitDataset(root, "test", allow_pseudo_test=True)
    valid = ClickbaitDataset(root, "validation", verify_checksums=False)
    ids = [r["article_id"] for r in test.rows]
    truth = np.asarray([[int(r[f"type_{t}"]) for t in TYPES] for r in test.rows], dtype=bool)
    split = root / "split_assignments.csv"
    split_hash = file_sha256(split)
    groups = {}
    for row in read_csv(split):
        if groups.setdefault(row["leakage_group_id"], row["split"]) != row["split"]:
            raise ValueError("Leakage group crosses splits")
    cache = {"validation": {}, "test": {}}
    segmenters = {}
    device = torch.device(args.device)
    for directory in args.runs:
        out = output / directory.name
        cfg = read_json(directory / "config.json")
        metrics = read_json(directory / "metrics.json")
        cuts = metrics["thresholds"]
        if cfg["split_sha256"] != split_hash or cfg["partition_sha256"] != file_sha256(
            Path(cfg["partition"])
        ):
            raise ValueError(f"Split hash mismatch in {directory}")
        evidence = {
            name: file_sha256(directory / name)
            for name in ("metrics.json", "config.json", "trainable.pt", "validation.npz")
        }
        metadata = {
            "inputs_sha256": evidence,
            "split_sha256": split_hash,
            "validation_selection_macro_f1": metrics["selection_macro_f1"],
        }
        if (out / "metrics.json").exists():
            previous = read_json(out / "metrics.json")
            if (
                previous.get("inputs_sha256") != evidence
                or previous.get("split_sha256") != split_hash
                or not (out / "predictions.npz").is_file()
            ):
                raise ValueError(f"Stale output in {out}")
            continue
        scores = {}
        for split_name, rows in (("validation", valid.rows), ("test", test.rows)):
            values = inference(
                root, rows, cfg, directory, device, split_name, cache[split_name], segmenters
            )
            if split_name == "validation":
                with np.load(directory / "validation.npz") as saved:
                    if saved["ids"].tolist() != [r["article_id"] for r in rows]:
                        raise ValueError(f"Validation IDs differ in {directory}")
                    delta = np.abs(values - saved["probabilities"])
                    parity = np.mean((values >= cuts) == (saved["probabilities"] >= cuts))
                    if parity < 0.999 or np.quantile(delta, 0.99) > 0.004:
                        raise ValueError(
                            f"Replay differs in {directory}: decision agreement {parity}"
                        )
                    metadata["validation_decision_agreement"] = float(parity)
            else:
                scores[split_name] = values
        score(out, ids, truth, scores["test"], cuts, metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", required=True, nargs="+", type=Path)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
