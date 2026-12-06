from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from scripts.train_consistency_ic import (
    _extract_split_features,
    build_encoder,
    build_model,
    evaluate,
)
from scripts.validate_research_dataset import validate
from src.common.contracts import CONSISTENCY, prediction_record, write_predictions
from src.common.dataset import ClickbaitDataset, file_sha256
from src.common.runtime import load_checkpoint, seed_everything, write_json
from src.consistency.ic_models import IC_RELATION_INDEX


def _confusion_matrix_3x3(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> list:
    """Compute 3x3 confusion matrix (rows=true, cols=pred) over valid IC labels."""
    valid = mask.astype(bool) & (y_true != -100)
    yt = y_true[valid]
    yp = y_pred[valid]
    mat = np.zeros((3, 3), dtype=int)
    for t, p in zip(yt, yp):
        if 0 <= t < 3 and 0 <= p < 3:
            mat[int(t), int(p)] += 1
    return mat.tolist()


def evaluate_on_test(
    run_id: str,
    dataset_root: str | Path,
    *,
    gold_csv: str | Path | None = None,
    allow_pseudo_test: bool = False,
    skip_checksum: bool = False,
    checkpoint_name: str = "best.pt",
) -> Path:
    """Run read-only evaluation of a finalized run checkpoint on dataset_v1.0 test split."""
    exp_dir = ROOT / "experiments" / run_id
    ckpt_path = ROOT / "checkpoints" / run_id / checkpoint_name
    result_dir = ROOT / "results" / run_id

    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8"))
    seed_everything(cfg["seed"])

    dev_pref = cfg["training"].get("device", "auto")
    device_str = (
        ("cuda" if torch.cuda.is_available() else "cpu") if dev_pref == "auto" else dev_pref
    )
    device = torch.device(device_str)
    exp = cfg["experiment"]

    root = Path(dataset_root)
    if not skip_checksum:
        validate(root)

    test_ds = ClickbaitDataset(
        root,
        "test",
        verify_checksums=not skip_checksum,
        image_root=cfg["data"].get("image_root"),
        allow_pseudo_test=allow_pseudo_test,
        gold_csv=gold_csv,
    )
    origin = test_ds.target_origin
    official_benchmark = origin == "human_gold"

    encoder = None if exp == "c3_6" else build_encoder(cfg, device_str)
    embed_dim = int(cfg["encoder"].get("embed_dim", 64)) if encoder is None else encoder.embed_dim
    test_bundle = _extract_split_features(test_ds, encoder, cfg, "test")

    split_hash = file_sha256(root / "split_assignments.csv")
    schema_hash = file_sha256(root / "label_schema.json")
    model = build_model(cfg, embed_dim=embed_dim).to(device)
    load_checkpoint(
        ckpt_path,
        model,
        expected_split_sha256=split_hash,
        expected_schema_sha256=schema_hash,
    )

    batch_size = int(cfg["training"]["batch_size"])
    outputs, metrics = evaluate(model, test_bundle, exp, batch_size, device)

    ic_preds = outputs["consistency"][:, IC_RELATION_INDEX, :].argmax(dim=-1).numpy()
    ic_targets = test_bundle["targets"][:, IC_RELATION_INDEX].numpy()
    ic_masks = test_bundle["masks"][:, IC_RELATION_INDEX].numpy()
    cm = _confusion_matrix_3x3(ic_targets, ic_preds, ic_masks)

    result_dir.mkdir(parents=True, exist_ok=True)
    pred_path = result_dir / "test_predictions.jsonl"
    if pred_path.exists():
        pred_path.unlink()
    records = [
        prediction_record(
            aid,
            outputs,
            i,
            run_id=run_id,
            dataset_version="1.0",
            split="test",
            task="consistency",
            label_origin=origin,
        )
        for i, aid in enumerate(test_bundle["article_id"])
    ]
    write_predictions(pred_path, records, test_bundle["article_id"])

    ic_m = metrics["consistency"]["ic"]
    payload = {
        "format_version": "1.0",
        "run_id": run_id,
        "checkpoint": checkpoint_name,
        "experiment": exp,
        "split": "test",
        "label_origin": origin,
        "official_benchmark": official_benchmark,
        "n": len(records),
        "ic_accuracy": ic_m["accuracy"],
        "ic_macro_f1": ic_m["macro_f1"],
        "confusion_matrix_labels": list(CONSISTENCY),
        "ic_confusion_matrix": cm,
        "metrics": metrics,
    }
    metrics_path = result_dir / "test_metrics.json"
    write_json(metrics_path, payload)

    print(
        json.dumps(
            {
                "run_id": run_id,
                "split": "test",
                "label_origin": origin,
                "official_benchmark": official_benchmark,
                "n": len(records),
                "ic_accuracy": round(float(ic_m["accuracy"]), 4),
                "ic_macro_f1": round(float(ic_m["macro_f1"]), 4),
                "f1_consistent": round(float(ic_m["per_class"]["0"]["f1"]), 4),
                "f1_inconsistent": round(float(ic_m["per_class"]["1"]["f1"]), 4),
                "f1_insufficient": round(float(ic_m["per_class"]["2"]["f1"]), 4),
                "ic_confusion_matrix": cm,
                "metrics_file": str(metrics_path),
            },
            indent=2,
        )
    )
    return metrics_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate finalized NV3 checkpoint on test split.")
    parser.add_argument(
        "--run-id", required=True, help="Run ID under checkpoints/ and experiments/"
    )
    parser.add_argument("--dataset-root", required=True, help="Path to dataset_v1.0 directory")
    parser.add_argument("--gold-csv", default=None, help="Path to human gold test CSV (if ready)")
    parser.add_argument(
        "--allow-pseudo-test",
        action="store_true",
        help="Allow diagnostic evaluation on pseudo-labeled test split (not official gold).",
    )
    parser.add_argument("--skip-checksum", action="store_true")
    parser.add_argument("--checkpoint", default="best.pt")
    args = parser.parse_args()

    evaluate_on_test(
        args.run_id,
        args.dataset_root,
        gold_csv=args.gold_csv,
        allow_pseudo_test=args.allow_pseudo_test,
        skip_checksum=args.skip_checksum,
        checkpoint_name=args.checkpoint,
    )


if __name__ == "__main__":
    main()
