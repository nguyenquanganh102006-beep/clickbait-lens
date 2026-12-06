"""Evaluate seed ensembles on the fixed v2 validation calibration and selection split."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from scripts.run_type_v2_lexical import targets
from scripts.score_type_v2_round import (
    bagged_thresholds, group_bootstrap, metrics, rank_scores, read_json, saved_scores, write_json,
)
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import dataset_rows


def run(hard_runs, soft_runs, output):
    first = read_json(hard_runs[0] / "config.json")
    root = Path(first["dataset_root"])
    partition_path = Path(first["partition"])
    verify_release(root)
    partition_sha = file_sha256(partition_path)
    split_sha = file_sha256(root / "split_assignments.csv")
    partition = read_csv(partition_path)
    rows = dataset_rows(root, "validation")
    ids = [row["article_id"] for row in rows]
    if ids != [row["article_id"] for row in partition]:
        raise ValueError("Partition IDs differ from dataset")
    cal = np.array([row["partition"] == "calibration" for row in partition])
    sel = np.array([row["partition"] == "selection" for row in partition])
    groups = np.array([row["leakage_group_id"] for row in rows])
    if not np.all(cal | sel) or set(groups[cal]) & set(groups[sel]):
        raise ValueError("Invalid validation partition")
    truth = targets(rows)
    descriptions, values, references = [], [], []
    for path in [*hard_runs, *soft_runs]:
        config = read_json(path / "config.json")
        if config["split_sha256"] != split_sha or config["partition_sha256"] != partition_sha:
            raise ValueError(f"Incompatible run: {path}")
        scores = saved_scores(path / "validation.npz", ids)
        descriptions.append({
            "run": str(path),
            "seed": config["seed"],
            "checkpoint_sha256": file_sha256(path / "trainable.pt"),
            "score_sha256": file_sha256(path / "validation.npz"),
        })
        values.append(scores)
        references.append(np.sort(scores[cal], axis=0))
    hard_seeds = [item["seed"] for item in descriptions[:len(hard_runs)]]
    soft_seeds = [item["seed"] for item in descriptions[len(hard_runs):]]
    if (soft_runs and hard_seeds != soft_seeds) or len(set(hard_seeds)) != len(hard_seeds):
        raise ValueError("Hard and soft ensembles must use the same unique seeds")
    ranks = [rank_scores(reference, scores) for reference, scores in zip(references, values)]
    members = {
        "baseline": [0],
        "hard": list(range(len(hard_runs))),
    }
    if soft_runs:
        members["soft"] = list(range(len(hard_runs), len(values)))
        members["mixed"] = list(range(len(values)))
    base_cuts = bagged_thresholds(truth[cal], values[0][cal], groups[cal])
    baseline = values[0][sel] >= base_cuts
    variants = {}
    predictions = {}
    recipes = [
        (f"{group}_{kind}", indexes, kind)
        for group, indexes in members.items()
        for kind in (("probability",) if group == "baseline" else ("probability", "percentile"))
    ]
    anchor = "hard_probability_anchor_misleading"
    recipes.append((anchor, members["hard"], "probability"))
    for variant, indexes, score_kind in recipes:
        arrays = values if score_kind == "probability" else ranks
        score = np.mean([arrays[index] for index in indexes], axis=0)
        if variant == anchor:
            label = TYPES.index("misleading_presentation")
            score[:, label] = values[0][:, label]
        cuts = bagged_thresholds(truth[cal], score[cal], groups[cal])
        variants[variant] = {
            "members": indexes,
            "score_kind": score_kind,
            "baseline_only_label": "misleading_presentation" if variant == anchor else None,
            "thresholds": cuts.tolist(),
            "calibration": metrics(truth[cal], score[cal], cuts),
            "selection": metrics(truth[sel], score[sel], cuts),
            "paired": group_bootstrap(truth[sel], baseline, score[sel] >= cuts, groups[sel]),
        }
        predictions[variant] = score
        result = variants[variant]["selection"]
        print(variant, result["macro_f1"], result["per_label"]["misleading_presentation"]["f1"], flush=True)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "validation_scores.npz", ids=ids, **predictions)
    np.savez_compressed(output / "calibration_references.npz", scores=references)
    write_json(output / "summary.json", {
        "partition_sha256": partition_sha,
        "split_sha256": split_sha,
        "calibration_rows": int(cal.sum()),
        "selection_rows": int(sel.sum()),
        "members": descriptions,
        "variants": variants,
        "calibration_winner": max(variants, key=lambda name: variants[name]["calibration"]["macro_f1"]),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard-runs", nargs="+", type=Path, required=True)
    parser.add_argument("--soft-runs", nargs="+", type=Path, default=[])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.hard_runs, args.soft_runs, args.output)
