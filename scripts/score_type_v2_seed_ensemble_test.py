"""Freeze a validation-selected Type v2 ensemble and score it on the pseudo-test."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.evaluate_finetuned_type import predict
from scripts.run_type_v2_lexical import targets
from scripts.score_type_v2_round import (
    group_bootstrap, metrics, rank_scores, read_json, records, write_json,
)
from src.common.contracts import TYPES, write_predictions
from src.common.dataset import file_sha256, verify_release
from src.type_classification.features import dataset_rows


def freeze(summary_path, variant, receipt):
    summary = read_json(summary_path)
    baseline = summary["variants"]["baseline_probability"]
    candidate = summary["variants"][variant]
    roles = {"baseline": baseline, "candidate": candidate}
    if variant == "baseline_probability":
        raise ValueError("The candidate must differ from the baseline")
    required = sorted(set(baseline["members"]) | set(candidate["members"]))
    run_paths = {i: Path(summary["members"][i]["run"]).resolve() for i in required}
    config = read_json(run_paths[0] / "config.json")
    root = Path(config["dataset_root"]).resolve()
    release = verify_release(root)
    if release["dataset_version"] != "2.0":
        raise ValueError("Expected the v2 release")
    for key, path in (
        ("partition_sha256", root / "validation_partition.csv"),
        ("split_sha256", root / "split_assignments.csv"),
    ):
        if file_sha256(path) != summary[key]:
            raise ValueError(f"Incompatible split: {path}")
    inputs = [
        summary_path,
        summary_path.with_name("validation_scores.npz"),
        summary_path.with_name("calibration_references.npz"),
        root / "manifest.json",
        Path(__file__),
        Path("scripts/evaluate_finetuned_type.py"),
        Path("scripts/finetune_type.py"),
        Path("scripts/score_type_v2_round.py"),
    ]
    for i, path in run_paths.items():
        member = summary["members"][i]
        config_path = path / "config.json"
        config = read_json(config_path)
        if any(config[key] != summary[key] for key in ("partition_sha256", "split_sha256")):
            raise ValueError(f"Incompatible ensemble member: {path}")
        for key, name in (("checkpoint_sha256", "trainable.pt"), ("score_sha256", "validation.npz")):
            if file_sha256(path / name) != member[key]:
                raise ValueError(f"Changed member artifact: {path / name}")
        inputs.extend((config_path, path / "trainable.pt", path / "validation.npz"))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt, {
        "dataset_root": str(root),
        "members": {str(i): str(path) for i, path in run_paths.items()},
        "variant": variant,
        "roles": roles,
        "partition_sha256": summary["partition_sha256"],
        "calibration_references": str(summary_path.with_name("calibration_references.npz").resolve()),
        "inputs_sha256": {str(path.resolve()): file_sha256(path) for path in inputs},
    })


def evaluate(receipt, output, device):
    frozen = read_json(receipt)
    for name, expected in frozen["inputs_sha256"].items():
        if file_sha256(name) != expected:
            raise ValueError(f"Frozen input changed: {name}")
    root = Path(frozen["dataset_root"])
    verify_release(root)
    rows = dataset_rows(root, "test")
    ids = [row["article_id"] for row in rows]
    truth = targets(rows)
    groups = [row["leakage_group_id"] for row in rows]
    levels = np.array([row["source_level"] for row in rows])
    tokenizer_cache = {}
    scores = {}
    elapsed = {}
    for index, path in frozen["members"].items():
        start = perf_counter()
        probability = predict(root, rows, {"directory": path}, device, "test", tokenizer_cache)
        elapsed[index] = perf_counter() - start
        if (
            probability.shape != truth.shape or not np.isfinite(probability).all()
            or not np.all((0 <= probability) & (probability <= 1))
        ):
            raise ValueError(f"Invalid test predictions from {path}")
        scores[int(index)] = probability
        print(f"Scored {len(ids)} pseudo-test articles with member {index}", flush=True)
    with np.load(frozen["calibration_references"]) as bundle:
        references = bundle["scores"]
    output.mkdir(parents=True, exist_ok=False)
    results, predictions = {}, {}
    for name, role in frozen["roles"].items():
        indexes = role["members"]
        kind = role["score_kind"]
        arrays = [
            rank_scores(references[i], scores[i]) if kind == "percentile" else scores[i]
            for i in indexes
        ]
        probability = np.mean(arrays, axis=0)
        if label := role.get("baseline_only_label"):
            column = TYPES.index(label)
            probability[:, column] = scores[0][:, column]
        cuts = np.asarray(role["thresholds"])
        predictions[name] = probability >= cuts
        write_predictions(
            output / f"{name}_predictions.jsonl",
            records(
                ids, probability, cuts, name, "test", kind, run_prefix="type-v2-round4-locked",
            ),
            ids,
        )
        results[name] = {
            "validation_selection": role["selection"],
            "pseudo_test": metrics(truth, probability, cuts),
            "pseudo_test_by_source_level": {
                level: metrics(truth[levels == level], probability[levels == level], cuts)
                for level in np.unique(levels)
            },
        }
    write_json(output / "metrics.json", {
        "variant": frozen["variant"],
        "label_origin": "pseudo",
        "receipt_sha256": file_sha256(receipt),
        "prediction_seconds_by_member": elapsed,
        "scores": results,
        "paired": group_bootstrap(truth, predictions["baseline"], predictions["candidate"], groups),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser("freeze")
    freeze_parser.add_argument("--summary", type=Path, required=True)
    freeze_parser.add_argument("--variant", required=True)
    freeze_parser.add_argument("--receipt", type=Path, required=True)
    score_parser = subparsers.add_parser("evaluate")
    score_parser.add_argument("--receipt", type=Path, required=True)
    score_parser.add_argument("--output", type=Path, required=True)
    score_parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.summary, args.variant, args.receipt)
    else:
        evaluate(args.receipt, args.output, torch.device(args.device))
