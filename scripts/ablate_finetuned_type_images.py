"""Compare visual inputs or body windows with a frozen PhoBERT checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scripts.analyze_type_errors import analyze
from scripts.finetune_type import TypeEncoder, encode
from scripts.optimize_type_macro import calibrate, f1_columns
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv
from src.type_classification.features import dataset_rows, load_features


def compare_body_windows(args, config, root, partition_path, partition, ids, original, predict):
    import py_vncorenlp
    from transformers import AutoTokenizer

    rows = dataset_rows(root, "validation")
    if ids != [row["article_id"] for row in rows]:
        raise ValueError("Validation article order differs from the predictions")
    segmenter = Path(config["word_segmenter"]).resolve()
    if (segmenter / "revision.txt").read_text().strip() != config["word_segmenter_revision"]:
        raise ValueError("Word segmenter revision has changed")
    previous = Path.cwd()
    try:
        pipeline = py_vncorenlp.VnCoreNLP(
            annotators=["wseg"], save_dir=str(segmenter), max_heap_size="-Xmx1g"
        )
    finally:
        os.chdir(previous)
    tokenizer = AutoTokenizer.from_pretrained(
        config["phobert"], local_files_only=True, use_fast=False
    )
    scores = [original]
    for name, window in (("lead", slice(0, 130)), ("tail", slice(-130, None))):
        views = [
            {"title": r["title"], "content": " ".join(r["content"].split()[window])} for r in rows
        ]
        input_ids, mask = encode(views, tokenizer, config["length"], pipeline.word_segment)
        scores.append(predict(input_ids, mask))
        print(f"Scored {name} windows", flush=True)
    variants = {
        "original": original,
        "mean_windows": np.mean(scores, axis=0),
        "max_windows": np.max(scores, axis=0),
    }
    labels = np.array([[int(row[f"type_{label}"]) for label in TYPES] for row in rows], dtype=bool)
    cal = np.array([row["partition"] == "calibration" for row in partition])
    candidates = {}
    for name, values in variants.items():
        cuts = calibrate(labels[cal], values[cal])
        score = f1_columns(labels[cal], values[cal] >= cuts).mean()
        candidates[name] = {"calibration_macro_f1": float(score), "thresholds": cuts.tolist()}
    winner = max(candidates, key=lambda name: candidates[name]["calibration_macro_f1"])
    args.output.mkdir(parents=True, exist_ok=False)
    for name, values in variants.items():
        result = candidates[name]
        f1 = f1_columns(labels[~cal], values[~cal] >= result["thresholds"])
        result.update(
            selection_macro_f1=float(f1.mean()), selection_per_label=dict(zip(TYPES, f1.tolist()))
        )
        np.savez(args.output / f"{name}.npz", ids=ids, probabilities=values)
    analyze(
        root,
        partition_path,
        variants[winner],
        np.asarray(candidates[winner]["thresholds"]),
        args.output / "errors",
        args.subtype_source,
    )
    report = {
        "winner": winner,
        "candidates": candidates,
        "partition_sha256": config["partition_sha256"],
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


def run(args):
    config = json.loads((args.run / "config.json").read_text())
    metrics = json.loads((args.run / "metrics.json").read_text())
    root = Path(config["dataset_root"])
    partition_path = Path(config["partition"])
    if config["partition_sha256"] != file_sha256(partition_path):
        raise ValueError("Partition has changed")
    backbone = Path(config["phobert"])
    if config["backbone_weights_sha256"] != file_sha256(backbone / "pytorch_model.bin"):
        raise ValueError("Base encoder weights have changed")
    fingerprint = {
        "version": 1,
        "length": config["length"],
        "focus_body": config["focus_body"],
        "backbone": config["phobert_revision"],
        "data_sha256": file_sha256(root / "data.csv"),
        "segmenter": config["word_segmenter_revision"],
    }
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:16]
    device = torch.device(args.device)
    with np.load(ROOT / "data/local/type-tokens" / f"{key}.npz") as archive:
        vx, vm = (torch.from_numpy(archive[k]).to(device) for k in ("vx", "vm"))
    ids, features = load_features(
        root, "validation", None, Path(config["image_cache"])
    )
    partition = read_csv(partition_path)
    if ids != [r["article_id"] for r in partition]:
        raise ValueError("Validation cache and partition do not align")
    images = (features["image"] * features["image_mask"][:, None]).to(device)
    model = TypeEncoder(
        str(backbone.resolve()),
        None,
        config["layers"],
        auxiliary=bool(config["aux_tc"]),
        image_dim=images.shape[-1],
        subtype=bool(config.get("aux_subtype")),
    )
    path = args.run / "trainable.pt"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if not expected <= weights.keys():
        raise ValueError("Checkpoint is missing weights")
    incompatible = model.load_state_dict(weights, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError("Checkpoint architecture does not match")
    del weights
    model.to(device).eval()
    batch_size = config["batch_size"] * 2

    def predict(visual, input_ids=vx, input_mask=vm):
        all_scores = []
        with (
            torch.inference_mode(),
            torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"),
        ):
            for offset in range(0, len(ids), batch_size):
                section = slice(offset, offset + batch_size)
                logits = model(input_ids[section], input_mask[section], visual[section])[
                    :, : len(TYPES)
                ]
                all_scores.append(logits.float().sigmoid().cpu().numpy())
        return np.concatenate(all_scores)

    original = predict(images)
    with np.load(args.run / "validation.npz") as saved:
        if ids != saved["ids"].tolist():
            raise ValueError("Published predictions do not match validation IDs")
        np.testing.assert_allclose(original, saved["probabilities"], rtol=0.004, atol=0.0004)
        thresholds = np.asarray(metrics["thresholds"])
        if not np.array_equal(original >= thresholds, saved["probabilities"] >= thresholds):
            raise ValueError("Reloaded checkpoint does not reproduce published predictions")
    if args.body_windows:

        def predict_window(window_ids, window_mask):
            return predict(images, window_ids.to(device), window_mask.to(device))

        compare_body_windows(
            args, config, root, partition_path, partition, ids, original, predict_window
        )
        return
    mode = np.arange(len(ids))
    selection = np.flatnonzero([row["partition"] == "selection" for row in partition])
    # Rotate a fixed randomized order by one position, so no selected row keeps its own image.
    order = np.random.default_rng(20261127).permutation(selection)
    mode[order] = np.roll(order, 1)
    zero = predict(torch.zeros_like(images))
    shuffled = predict(images[mode])
    del model, images, vx, vm
    args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for name, scores in [
        ("original", original),
        ("zero_image", zero),
        ("shuffle_selection_images", shuffled),
    ]:
        folder = args.output / name
        analyze(root, partition_path, scores, thresholds, folder, args.subtype_source)
        outcome = json.loads((folder / "error_summary.json").read_text())
        summary[name] = {
            "macro_f1": outcome["macro_f1"],
            "misleading": outcome["by_label"]["misleading_presentation"],
        }
        if "misleading_subtype_recall" in outcome:
            summary[name]["misleading_subtype_recall"] = outcome["misleading_subtype_recall"]
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "checkpoint_sha256": file_sha256(path),
                "partition_sha256": file_sha256(partition_path),
                "thresholds": thresholds.tolist(),
                "selection_rows": len(selection),
                "label_origin": "pseudo",
                "ablation": summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--subtype-source", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--body-windows", action="store_true")
    run(parser.parse_args())
