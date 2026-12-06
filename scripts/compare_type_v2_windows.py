"""Evaluate body windows for the frozen v2 PhoBERT model on validation only."""

import argparse
from collections import Counter
import math
from pathlib import Path
import sys
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.evaluate_finetuned_type import predict
from scripts.finetune_type import encode
from scripts.optimize_type_macro import calibrate
from scripts.run_type_v2_lexical import targets
from scripts.score_type_v2_round import (
    bagged_thresholds, group_bootstrap, metrics, read_json, saved_scores, write_json,
)
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import dataset_rows


TERMS = re.compile(r"\w{3,}")


def bm25_window(row):
    words = row["content"].split()
    if len(words) <= 140:
        return row["content"]
    query = set(TERMS.findall(row["title"].casefold()))
    passages = [words[start:start + 90] for start in range(40, min(len(words), 2400), 75)]
    counts = [Counter(TERMS.findall(" ".join(passage).casefold())) for passage in passages]
    frequencies = Counter(term for passage in counts for term in query & passage.keys())
    mean_length = sum(map(len, passages)) / len(passages)
    weights = {
        term: math.log1p((len(passages) - frequency + 0.5) / (frequency + 0.5))
        for term, frequency in sorted(frequencies.items())
    }

    def score(index):
        length_norm = 1.2 * (0.25 + 0.75 * len(passages[index]) / mean_length)
        passage = counts[index]
        return sum(
            weight * 2.2 * passage[term] / (passage[term] + length_norm)
            for term, weight in weights.items()
        )

    best = max(range(len(passages)), key=score)
    return " ".join(words[:40] + passages[best])


def targeted_tail_mix(scores, labels, cal, sel, groups, baseline_cuts):
    index = TYPES.index("misleading_presentation")
    target = slice(index, index + 1)
    baseline = scores["focus"]
    tail = scores["tail"]
    candidates = []
    for weight in (0, 0.25, 0.5, 0.75, 1):
        values = baseline.copy()
        values[:, target] = (1 - weight) * baseline[:, target] + weight * tail[:, target]
        cuts = baseline_cuts.copy()
        if weight:
            cuts[target] = calibrate(labels[cal, target], values[cal, target])
        result = metrics(labels[cal], values[cal], cuts)
        f1 = result["per_label"]["misleading_presentation"]["f1"]
        candidates.append((f1, weight, values, cuts))
    _, weight, values, cuts = max(candidates, key=lambda candidate: candidate[0])
    return {
        "calibration_grid": [{"tail_weight": w, "misleading_f1": f} for f, w, _, _ in candidates],
        "tail_weight": weight,
        "thresholds": cuts.tolist(),
        "selection": metrics(labels[sel], values[sel], cuts),
        "paired_vs_focus": group_bootstrap(
            labels[sel], baseline[sel] >= baseline_cuts, values[sel] >= cuts, groups[sel],
        ),
    }


def run(model_run, output, device, bm25_only=False):
    config = read_json(model_run / "config.json")
    root = Path(config["dataset_root"])
    partition_path = Path(config["partition"])
    verify_release(root)
    for name, path in (
        ("split", root / "split_assignments.csv"), ("partition", partition_path),
    ):
        if file_sha256(path) != config[f"{name}_sha256"]:
            raise ValueError(f"{name} differs from the checkpoint configuration")
    rows = dataset_rows(root, "validation")
    ids = [row["article_id"] for row in rows]
    partition = read_csv(partition_path)
    if ids != [row["article_id"] for row in partition]:
        raise ValueError("Validation rows do not match the partition")
    cal = np.array([row["partition"] == "calibration" for row in partition])
    sel = np.array([row["partition"] == "selection" for row in partition])
    groups = np.array([row["leakage_group_id"] for row in rows])
    if not np.all(cal | sel) or set(groups[cal]) & set(groups[sel]):
        raise ValueError("Invalid validation partition")
    labels = targets(rows)
    output.mkdir(parents=True, exist_ok=False)
    member = {"directory": str(model_run)}
    scores = {"focus": saved_scores(model_run / "validation.npz", ids)}
    tokenizer_cache = {}
    windows = {
        "lead": lambda row: " ".join(row["content"].split()[:130]),
        "tail": lambda row: " ".join(row["content"].split()[-130:]),
    }
    if bm25_only:
        windows = {"bm25": bm25_window}
    for name, choose_window in windows.items():
        views = [{**row, "content": choose_window(row)} for row in rows]
        for key, (_, _, tokenizer, pipeline) in tokenizer_cache.items():
            tokens = encode(
                views, tokenizer, config["length"], pipeline.word_segment,
                focus=config["focus_body"],
            )
            tokenizer_cache[key] = (*tokens, tokenizer, pipeline)
        scores[name] = predict(root, views, member, device, "validation", tokenizer_cache)
        np.savez_compressed(output / f"{name}.npz", ids=ids, probabilities=scores[name])
        print(f"Scored {name} for {len(ids)} validation articles", flush=True)

    if not bm25_only:
        scores["focus_tail"] = (scores["focus"] + scores["tail"]) / 2
        scores["mean"] = np.mean([scores[name] for name in ("focus", "lead", "tail")], axis=0)
        scores["max"] = np.maximum.reduce([scores[name] for name in ("focus", "lead", "tail")])
    baseline_cuts = bagged_thresholds(labels[cal], scores["focus"][cal], groups[cal])
    baseline = scores["focus"][sel] >= baseline_cuts
    results = {}
    for name, values in scores.items():
        cuts = bagged_thresholds(labels[cal], values[cal], groups[cal])
        result = {
            "thresholds": cuts.tolist(),
            "selection": metrics(labels[sel], values[sel], cuts),
            "paired_vs_focus": group_bootstrap(
                labels[sel], baseline, values[sel] >= cuts, groups[sel],
            ),
        }
        results[name] = result
        print(name, result["selection"]["macro_f1"], flush=True)
    targeted = None
    if not bm25_only:
        targeted = targeted_tail_mix(scores, labels, cal, sel, groups, baseline_cuts)
        print("targeted_tail_mix", targeted["selection"]["macro_f1"], flush=True)
    write_json(output / "summary.json", {
        "model_run": str(model_run),
        "checkpoint_sha256": file_sha256(model_run / "trainable.pt"),
        "focus_scores_sha256": file_sha256(model_run / "validation.npz"),
        "partition_sha256": config["partition_sha256"],
        "split_sha256": config["split_sha256"],
        "calibration_rows": int(cal.sum()),
        "selection_rows": int(sel.sum()),
        "variants": results,
        "targeted_tail_mix": targeted,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bm25-only", action="store_true")
    args = parser.parse_args()
    run(args.run, args.output, torch.device(args.device), args.bm25_only)
