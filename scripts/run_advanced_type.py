"""Prepare each cache once, then screen the agreed T3 minimum on validation."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

from scripts.validate_research_dataset import validate
from src.type_classification.features import cache_features


def screen(command, experiments):
    runs = []
    with subprocess.Popen(
        command + ["--experiments", *experiments],
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
            if line.startswith('{"run_id":'):
                run_id = json.loads(line)["run_id"]
                runs.append(
                    json.loads(
                        (ROOT / "results" / run_id / "metrics.json").read_text(encoding="utf-8")
                    )
                )
        if process.wait() != 0 or len(runs) != len(experiments):
            raise RuntimeError("Screening trainer did not finish all experiments")
    return runs


def report_screening(path, runs):
    fields = [
        "experiment",
        "run_id",
        "seed",
        "train_rows",
        "validation_rows",
        "best_epoch",
        "macro_f1_0_5",
        "macro_f1_tuned",
        "micro_f1_0_5",
        "macro_auprc",
        "hamming_0_5",
        "lvr_binary_0_5",
        "seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in sorted(runs, key=lambda r: -r["fixed_0_5"]["macro_f1"]):
            fixed = result["fixed_0_5"]
            row = {k: result[k] for k in fields if k in result}
            writer.writerow(
                {
                    **row,
                    "macro_f1_0_5": fixed["macro_f1"],
                    "macro_f1_tuned": result["tuned_on_validation"]["macro_f1"],
                    "micro_f1_0_5": fixed["micro_f1"],
                    "macro_auprc": fixed["macro_auprc"],
                    "hamming_0_5": fixed["hamming"],
                    "lvr_binary_0_5": fixed.get("lvr_binary"),
                }
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=ROOT / "data/local/type-cache")
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Epochs and optional limit must be positive")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    validate(args.dataset_root)
    common = [
        sys.executable,
        str(ROOT / "scripts/train_advanced_type.py"),
        "--dataset-root",
        str(args.dataset_root),
        "--output",
        str(ROOT),
        "--epochs",
        str(args.epochs),
        "--seed",
        str(args.seed),
        "--device",
        args.device,
    ]
    splits = ("train", "validation")
    text = cache_features(
        args.dataset_root,
        args.cache_root,
        splits,
        "text",
        device,
        48 if device.type == "cuda" else 16,
        3,
        192,
        args.limit,
    )
    common += ["--text-cache", str(text)]
    runs = screen(common, ["T3.1c", "T3.2", "T3.3", "T3.1a", "T3.1b"])
    report = ROOT / "results" / f"advanced-type-screening-s{args.seed}-{runs[0]['run_id']}.csv"
    report_screening(report, runs)
    if not args.text_only:
        image = cache_features(
            args.dataset_root,
            args.cache_root,
            splits,
            "image",
            device,
            32 if device.type == "cuda" else 16,
            3,
            192,
            args.limit,
        )
        runs += screen(common + ["--image-cache", str(image)], ["T3.4a", "T3.4b", "T3.5", "T3.6"])
        report_screening(report, runs)
    print(f"Screening results: {report}", flush=True)


if __name__ == "__main__":
    main()
