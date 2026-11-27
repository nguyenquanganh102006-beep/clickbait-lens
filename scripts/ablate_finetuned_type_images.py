"""Measure the effect of image inputs with the model and thresholds frozen."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scripts.analyze_type_errors import analyze
from scripts.finetune_type import TypeEncoder
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv
from src.type_classification.features import load_features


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
        root, "validation", Path(config["text_cache"]), Path(config["image_cache"])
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

    def predict(visual):
        all_scores = []
        with (
            torch.inference_mode(),
            torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"),
        ):
            for offset in range(0, len(ids), batch_size):
                section = slice(offset, offset + batch_size)
                logits = model(vx[section], vm[section], visual[section])[:, : len(TYPES)]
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
            "misleading_subtype_recall": outcome["misleading_subtype_recall"],
        }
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
    for field in ("run", "output", "subtype-source"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())
