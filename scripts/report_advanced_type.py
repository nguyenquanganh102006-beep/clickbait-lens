"""Summarize validation runs and freeze the selected configuration before gold."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml

from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv

SEEDS = {42, 123, 2026}
CORE = {"T3.1a", "T3.1c", "T3.2", "T3.3", "T3.4a", "T3.4b", "T3.5", "T3.6", "C1", "logic-0.5-0.1"}
METRICS = (
    "macro_f1",
    "micro_f1",
    "macro_auprc",
    "hamming",
    "exact_match",
    "detection_f1",
    "detection_auprc",
    "lvr_binary",
    "lvr_probability",
)


def store(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect():
    runs = {}
    for path in sorted((ROOT / "results").glob("type_classification__*/metrics.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if (run.get("train_rows"), run.get("validation_rows")) != (19629, 4206):
            continue
        config = yaml.safe_load(
            (ROOT / "experiments" / run["run_id"] / "config.yaml").read_text(encoding="utf-8")
        )
        epochs = config["training"]["epochs"]
        key = run["experiment"], run["seed"], epochs
        runs[key] = {**run, "max_epochs": epochs, "config": config}
    return runs


def aggregate(runs):
    groups = defaultdict(list)
    for row in runs:
        groups[(row["experiment"], row["max_epochs"])].append(row)
    summary = []
    for (experiment, epochs), rows in groups.items():
        entry = {"experiment": experiment, "max_epochs": epochs, "seeds": len(rows)}
        for setting in ("fixed_0_5", "tuned_on_validation"):
            for metric in METRICS:
                values = [r[setting][metric] for r in rows if r[setting].get(metric) is not None]
                if values:
                    entry[f"{setting}_{metric}_mean"] = float(np.mean(values))
                    entry[f"{setting}_{metric}_std"] = (
                        float(np.std(values, ddof=1)) if len(values) > 1 else None
                    )
        entry["train_seconds_mean"] = float(np.mean([r["seconds"] for r in rows]))
        entry["trainable_parameters"] = rows[0]["trainable_parameters"]
        summary.append(entry)
    return sorted(
        summary,
        key=lambda row: (-row["max_epochs"], -row["fixed_0_5_macro_f1_mean"], row["experiment"]),
    )


def run_paths(row):
    run_id = row["run_id"]
    paths = {
        "checkpoint": f"checkpoints/{run_id}/best.pt",
        "thresholds": f"checkpoints/{run_id}/thresholds.json",
        "config": f"experiments/{run_id}/config.yaml",
    }
    return {
        **{k: row[k] for k in ("experiment", "seed", "run_id")},
        **paths,
        **{k + "_sha256": file_sha256(ROOT / v) for k, v in paths.items()},
    }


def diagnostics(run, root, output):
    predictions = ROOT / "results" / run["run_id"] / "predictions.jsonl"
    rows = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
    ids = [r["article_id"] for r in read_csv(root / "splits/validation.csv")]
    if [r["article_id"] for r in rows] != ids:
        raise ValueError("Validation prediction coverage mismatch")
    observed = {
        r["article_id"]: r for r in read_csv(root / "data.csv") if r["split"] == "validation"
    }
    groups = defaultdict(list)
    errors = []
    for row in rows:
        true = tuple(int(v) for v in row["targets"]["types"])
        pred = tuple(row["outputs"]["types"][label]["label"] for label in TYPES)
        meta = observed[row["article_id"]]
        long_body = len(meta["content"].split()) >= 1000
        for bucket, value in [
            ("source", meta["source"]),
            ("long_body_ge_1000_units", str(long_body)),
            ("label_pattern", "".join(map(str, true))),
        ]:
            groups[(bucket, value)].append((true, pred))
        for label, expected, got in zip(TYPES, true, pred):
            if expected != got:
                errors.append(
                    {
                        "article_id": row["article_id"],
                        "source": meta["source"],
                        "label": label,
                        "error": "false_positive" if got else "false_negative",
                        "probability": row["outputs"]["types"][label]["probability"],
                    }
                )
    stats = []
    for (bucket, value), pairs in sorted(groups.items()):
        target, predicted = (np.asarray(col, dtype=bool) for col in zip(*pairs))
        tp = int((target & predicted).sum())
        fp = int((~target & predicted).sum())
        fn = int((target & ~predicted).sum())
        stats.append(
            {
                "bucket": bucket,
                "value": value,
                "n": len(pairs),
                "hamming": float((target != predicted).mean()),
                "exact_match": float((target == predicted).all(1).mean()),
                "micro_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            }
        )
    store(output / "error_cases.csv", errors)
    store(output / "error_groups.csv", stats)


def report(root, output, freeze):
    runs = collect()
    if not runs:
        raise ValueError("No full-dataset validation runs")
    output.mkdir(parents=True, exist_ok=True)
    summary = aggregate(runs.values())
    store(output / "validation_summary.csv", summary)
    labels, stresses = [], []
    for run in runs.values():
        keys = {k: run[k] for k in ("experiment", "seed", "max_epochs", "run_id")}
        for setting in ("fixed_0_5", "tuned_on_validation"):
            labels.extend(
                {**keys, "setting": setting, "label": label, **values}
                for label, values in run[setting]["per_label"].items()
            )
        ref = run["tuned_on_validation"]["macro_f1"]
        stresses.extend(
            {
                **keys,
                "stress": name,
                "original_macro_f1": ref,
                "stress_macro_f1": values["macro_f1"],
                "delta": values["macro_f1"] - ref,
            }
            for name, values in run.get("validation_image_stress_tests", {}).items()
        )
    store(output / "per_label.csv", labels)
    store(output / "image_ablation.csv", stresses)
    comparisons = [
        ("label_attention", "T3.2", "T3.1c"),
        ("label_dependency", "T3.3", "T3.2"),
        ("image_concat", "T3.4a", "T3.1c"),
        ("image_attention", "T3.4b", "T3.2"),
        ("joint_detection", "T3.5", "T3.4b"),
        ("joint_detection_weight_025", "C1", "T3.4b"),
        ("logic_weight_05", "T3.6", "T3.5"),
        ("logic_weight_01", "logic-0.5-0.1", "T3.5"),
    ]
    deltas = []
    for comparison, model, control in comparisons:
        for seed in sorted(SEEDS):
            if (model, seed, 30) not in runs or (control, seed, 30) not in runs:
                continue
            trial = runs[model, seed, 30]
            reference = runs[control, seed, 30]
            for label in ["macro", *TYPES]:

                def f1(row):
                    result = row["fixed_0_5"]
                    return (
                        result["macro_f1"] if label == "macro" else result["per_label"][label]["f1"]
                    )

                deltas.append(
                    {
                        "comparison": comparison,
                        "model": model,
                        "control": control,
                        "seed": seed,
                        "label": label,
                        "fixed_f1_delta": f1(trial) - f1(reference),
                    }
                )
    store(output / "module_ablation.csv", deltas)
    confirmed = [r for r in summary if r["max_epochs"] == 30 and r["seeds"] == 3]
    if not confirmed:
        return
    winner = confirmed[0]["experiment"]
    best_run = runs[winner, 42, 30]
    diagnostics(best_run, root, output)
    if not freeze:
        return
    complete = {row["experiment"] for row in confirmed}
    if not CORE <= complete:
        raise ValueError("Required three-seed comparisons are incomplete")
    shortlist = sorted({"T3.1c", "T3.4b", "T3.5", "T3.6", winner})
    locked = {
        "selected_on": "validation",
        "selection_metric": "three-seed mean macro-F1 at 0.5",
        "winner": winner,
        "text_settings": best_run["config"]["caches"]["text"],
        "image_settings": best_run["config"]["caches"]["image"],
        "split_sha256": file_sha256(root / "split_assignments.csv"),
        "schema_sha256": file_sha256(root / "label_schema.json"),
        "runs": [
            run_paths(runs[experiment, seed, 30])
            for experiment in shortlist
            for seed in sorted(SEEDS)
        ],
    }
    with (output / "frozen_shortlist.json").open("x", encoding="utf-8") as stream:
        json.dump(locked, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/advanced-type-final")
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    report(args.dataset_root, args.output, args.freeze)
