"""Evaluate a frozen shortlist on human gold or an explicitly requested pseudo-test."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from scripts.train_advanced_type import metrics, predict
from src.common.contracts import TYPES
from src.common.dataset import ClickbaitDataset, file_sha256
from src.common.runtime import load_checkpoint, write_json
from src.type_classification.advanced import AdvancedTypeModel, IMAGE_MODALITIES, EXPERIMENTS
from src.type_classification.features import cache_features, load_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    labels = parser.add_mutually_exclusive_group(required=True)
    labels.add_argument("--gold-csv", type=Path)
    labels.add_argument("--allow-pseudo-test", action="store_true")
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.gold_csv and (
        not args.gold_csv.is_file() or not args.gold_csv.with_suffix(".receipt.json").is_file()
    ):
        parser.error("Gold evaluation requires a completed human-reviewed CSV and its receipt")
    dataset = ClickbaitDataset(
        args.dataset_root, "test", gold_csv=args.gold_csv, allow_pseudo_test=args.allow_pseudo_test
    )
    freeze = json.loads(args.frozen.read_text(encoding="utf-8"))
    split_hash = file_sha256(args.dataset_root / "split_assignments.csv")
    schema_hash = file_sha256(args.dataset_root / "label_schema.json")
    if freeze["split_sha256"] != split_hash or freeze["schema_sha256"] != schema_hash:
        raise ValueError("Frozen shortlist belongs to a different release")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    runs = freeze["runs"]
    if not runs or len({r["run_id"] for r in runs}) != len(runs):
        raise ValueError("Frozen shortlist must contain distinct runs")
    for run in runs:
        for field in ("checkpoint", "thresholds", "config"):
            if file_sha256(ROOT / run[field]) != run[field + "_sha256"]:
                raise ValueError(f"Frozen {field} changed: {run['run_id']}")
    device = torch.device(args.device)
    text_settings = freeze["text_settings"]
    if any(v and v.get("limit") is not None for v in [text_settings, freeze["image_settings"]]):
        raise ValueError("Pilot caches cannot define full test evaluation")
    image_needed = any(EXPERIMENTS[r["experiment"]][0] in IMAGE_MODALITIES for r in runs)
    cache_root = ROOT / "data/local/type-cache"
    text = cache_features(
        args.dataset_root,
        cache_root,
        ("test",),
        "text",
        device,
        32,
        text_settings["chunks"],
        text_settings["length"],
    )
    image = (
        cache_features(
            args.dataset_root,
            cache_root,
            ("test",),
            "image",
            device,
            16,
            text_settings["chunks"],
            text_settings["length"],
        )
        if image_needed
        else None
    )
    for cache, expected in [(text, text_settings), (image, freeze["image_settings"])]:
        if cache and json.loads((cache / "settings.json").read_text()) != expected:
            raise ValueError("Test encoder/preprocessing differs from frozen train cache")
    ids, data = load_features(args.dataset_root, "test", text, image)
    if ids != [row["article_id"] for row in dataset.rows]:
        raise ValueError("Test labels and embeddings are not aligned")
    data["types"] = torch.tensor(
        [[int(row["type_" + t]) for t in TYPES] for row in dataset.rows], dtype=torch.float32
    )
    data["detection"] = torch.tensor(
        [int(row["clickbait_label"]) for row in dataset.rows], dtype=torch.float32
    )
    if not torch.all((data["types"] == 0) | (data["types"] == 1)) or not torch.equal(
        data["types"].amax(1), data["detection"]
    ):
        raise ValueError("Test Type/Detection labels do not satisfy the dataset schema")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".test-eval-", dir=output.parent) as temp:
        staged = Path(temp) / "results"
        staged.mkdir()
        results = score_shortlist(
            freeze, ids, dataset.rows, data, device, staged, "test", dataset.target_origin
        )
        write_json(
            staged / "metrics.json",
            {
                "split": "test",
                "label_origin": dataset.target_origin,
                "official_benchmark": not args.allow_pseudo_test,
                "n": len(ids),
                "frozen_sha256": file_sha256(args.frozen),
                "label_source_sha256": file_sha256(args.gold_csv or args.dataset_root / "data.csv"),
                **({"gold_sha256": file_sha256(args.gold_csv)} if args.gold_csv else {}),
                "runs": results,
                "across_seeds": summarize_seeds(results),
            },
        )
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)


def summarize_seeds(results):
    grouped = defaultdict(list)
    for result in results:
        grouped[result["experiment"]].append(result)
    summary = {}
    for experiment, runs in grouped.items():
        summary[experiment] = {"seeds": [run["seed"] for run in runs]}
        for setting in ("fixed_0_5", "validation_thresholds"):
            entries = [run[setting] for run in runs]
            summary[experiment][setting] = {}
            for metric in entries[0]:
                if metric == "per_label":
                    continue
                values = [entry[metric] for entry in entries if entry[metric] is not None]
                summary[experiment][setting][metric] = {
                    "mean": mean(values) if values else None,
                    "sample_sd": stdev(values) if len(values) > 1 else None,
                    "n_seeds": len(values),
                }
    return summary


def score_shortlist(freeze, ids, rows, data, device, output, split, label_origin):
    """Score aligned rows with frozen weights and thresholds from validation."""
    if ids != [row["article_id"] for row in rows]:
        raise ValueError("Prediction rows must match embedding IDs in order")
    results = []
    for run in freeze["runs"]:
        model = AdvancedTypeModel(
            run["experiment"],
            data["title"].shape[-1],
            data["image"].shape[-1] if "image" in data else 0,
            data["content"].shape[1],
            torch.zeros(5, 5),
        )
        load_checkpoint(
            ROOT / run["checkpoint"],
            model,
            expected_split_sha256=freeze["split_sha256"],
            expected_schema_sha256=freeze["schema_sha256"],
        )
        result = predict(model.to(device), data, 256, device)
        threshold = json.loads((ROOT / run["thresholds"]).read_text(encoding="utf-8"))
        if threshold["selected_on"] != "validation":
            raise ValueError("Expected thresholds locked on validation")
        tuned = [threshold["types"][t] for t in TYPES]
        det_threshold = threshold["detection"]
        if det_threshold is None:
            det_threshold = 0.5
        scored = {
            "run_id": run["run_id"],
            "experiment": run["experiment"],
            "seed": run["seed"],
            "fixed_0_5": metrics(result, data, [0.5] * len(TYPES), 0.5),
            "validation_thresholds": metrics(result, data, tuned, det_threshold),
        }
        results.append(scored)
        with (output / (run["run_id"] + ".jsonl")).open("x", encoding="utf-8") as stream:
            for i, aid in enumerate(ids):
                stream.write(
                    json.dumps(
                        {
                            "article_id": aid,
                            "seed": run["seed"],
                            "split": split,
                            "label_origin": label_origin,
                            "logits": {k: v[i].tolist() for k, v in result.items()},
                            "probabilities": {
                                k: v[i].sigmoid().tolist() for k, v in result.items()
                            },
                            "targets": {k: data[k][i].tolist() for k in result},
                            "thresholds": threshold,
                            "predicted_types": [
                                int(p >= cut)
                                for p, cut in zip(result["types"][i].sigmoid().tolist(), tuned)
                            ],
                            "predicted_detection": (
                                int(result["detection"][i].sigmoid().item() >= det_threshold)
                                if "detection" in result
                                else None
                            ),
                            "masks": {k: torch.ones_like(data[k][i]).tolist() for k in result},
                            "source": rows[i]["source"],
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
    return results


if __name__ == "__main__":
    main()
