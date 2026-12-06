"""Measure whether pretrained title/body inference improves misleading scores."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from scripts.analyze_type_errors import analyze
from scripts.finetune_type import NLI_PATH, body_text
from scripts.optimize_type_macro import calibrate, f1_columns
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv
from src.type_classification.features import dataset_rows


def nli_features(rows):
    tokenizer = AutoTokenizer.from_pretrained(NLI_PATH, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_PATH, local_files_only=True)
    model = model.cuda().eval()
    columns = [model.config.label2id[name] for name in ("entailment", "contradiction")]
    signals = []
    for focus in (False, True):
        predictions = []
        for start in range(0, len(rows), 24):
            subset = rows[start : start + 24]
            contexts = [" ".join(body_text(row, focus).split()[:130]) for row in subset]
            titles = [row["title"] for row in subset]
            tokens = tokenizer(
                contexts,
                titles,
                padding=True,
                truncation=True,
                max_length=192,
                pad_to_multiple_of=8,
                return_tensors="pt",
            ).to("cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model(**tokens).logits.float().softmax(dim=1)[:, columns]
            predictions.append(scores.cpu().numpy())
        signals.append(np.concatenate(predictions))
        print(f"Scored NLI window focus={focus}", flush=True)
    return np.column_stack(signals)


def run(args):
    rows = dataset_rows(args.dataset_root, "validation")
    part = read_csv(args.partition)
    ids = [row["article_id"] for row in rows]
    with np.load(args.base / "shared_weights.npz") as saved:
        if ids != saved["ids"].tolist() or ids != [row["article_id"] for row in part]:
            raise ValueError("Baseline, dataset and partition IDs differ")
        base = saved["probabilities"]
    metrics = json.loads((args.base / "metrics.json").read_text())
    partition_hash = file_sha256(args.partition)
    if metrics["partition_sha256"] != partition_hash:
        raise ValueError("Baseline uses another partition")
    target = np.asarray([[int(row[f"type_{name}"]) for name in TYPES] for row in rows], dtype=bool)
    j = TYPES.index("misleading_presentation")
    cal = np.flatnonzero([r["partition"] == "calibration" for r in part])
    groups = [part[i]["leakage_group_id"] for i in cal]
    nli = nli_features(rows)
    if not np.isfinite(nli).all():
        raise ValueError("Nonfinite NLI predictions")
    clipped = np.clip(base[:, j], 1e-4, 1 - 1e-4)
    features = np.column_stack((np.log(clipped / (1 - clipped)), nli))
    y = target[:, [j]]
    folds = [(cal[a], cal[b]) for a, b in GroupKFold(5).split(cal, groups=groups)]
    candidates = {}
    for strength in (None, 0.1, 1.0, 10.0):
        predictions = np.zeros_like(y)
        for fit, hold in folds:
            if strength is None:
                fit_scores, held_scores = base[fit, j], base[hold, j]
            else:
                lr = LogisticRegression(C=strength).fit(features[fit], y[fit, 0])
                fit_scores, held_scores = (
                    lr.predict_proba(features[idx])[:, 1] for idx in (fit, hold)
                )
            predictions[hold] = held_scores[:, None] >= calibrate(y[fit], fit_scores[:, None])
        candidates[strength] = float(f1_columns(y[cal], predictions[cal])[0])
    strength = max(candidates, key=candidates.get)
    scores = base.copy()
    cuts = np.array(metrics["shared_weights"]["thresholds"])
    if strength is not None:
        lr = LogisticRegression(C=strength).fit(features[cal], y[cal, 0])
        scores[:, j] = lr.predict_proba(features)[:, 1]
        cuts[j] = calibrate(y[cal], scores[cal, j, None])[0]
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(args.output / "validation.npz", ids=ids, probabilities=scores, nli_features=nli)
    analyze(
        args.dataset_root, args.partition, scores, cuts, args.output / "errors", args.subtype_source
    )
    summary = json.loads((args.output / "errors/error_summary.json").read_text())
    result = dict(
        calibration_oof=candidates,
        chosen_C=strength,
        macro_f1=summary["macro_f1"],
        misleading=summary["by_label"]["misleading_presentation"],
        partition_sha256=partition_hash,
        thresholds=cuts.tolist(),
    )
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "partition", "base", "output", "subtype-source"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
