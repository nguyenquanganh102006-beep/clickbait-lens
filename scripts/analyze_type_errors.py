"""Analyze article-level Type errors on the grouped selection partition."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv
from src.type_classification.features import dataset_rows


def counts(true, pred, prob):
    pos = int(true.sum())
    tp = int((true & pred).sum())
    fp = int((~true & pred).sum())
    fn = pos - tp
    return {
        "n": len(true),
        "positive": pos,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, pos),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "mean_fp_probability": float(prob[~true & pred].mean()) if fp else None,
        "mean_fn_probability": float(prob[true & ~pred].mean()) if fn else None,
    }


def misleading_subtype_recall(dataset, source, rows, true, pred):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if manifest["source_sha256"] != file_sha256(source):
        raise ValueError("Subtype source differs from the dataset manifest")
    j = TYPES.index("misleading_presentation")
    positives = {row["article_id"]: bool(pred[i, j]) for i, row in enumerate(rows) if true[i, j]}
    counts = {}
    seen = set()
    for row in read_csv(source):
        aid = row["article_id"]
        if aid not in positives:
            continue
        if aid in seen or row["type_misleading_presentation"] != "1":
            raise ValueError("External subtype label is not aligned with the snapshot")
        seen.add(aid)
        values = json.loads(row["misleading_subtype"] or "null")
        subtypes = values if isinstance(values, list) and values else ["unknown"]
        for name in set(subtypes):
            current = counts.setdefault(name, {"positive": 0, "tp": 0})
            current["positive"] += 1
            current["tp"] += int(positives[aid])
    if seen != positives.keys():
        raise ValueError("Incomplete coverage of positive cases")
    return {
        name: {**current, "recall": current["tp"] / current["positive"]}
        for name, current in sorted(counts.items())
    }


def analyze(dataset, partition_path, probabilities, thresholds, output, subtype_source=None):
    rows = dataset_rows(dataset, "validation")
    partition = read_csv(partition_path)
    if [r["article_id"] for r in rows] != [r["article_id"] for r in partition]:
        raise ValueError("Selection manifest does not match datasets")
    if probabilities.shape != (len(rows), len(TYPES)) or not np.isfinite(probabilities).all():
        raise ValueError("Unexpected prediction matrix")
    selection = np.array([r["partition"] == "selection" for r in partition])
    rows = [r for r, keep in zip(rows, selection) if keep]
    p = probabilities[selection]
    true = np.array([[int(r[f"type_{t}"]) for t in TYPES] for r in rows], dtype=bool)
    pred = p >= thresholds
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[("source", row["source"])].append(i)
        groups[("length", "gte1000" if len(row["content"].split()) >= 1000 else "lt1000")].append(i)
        groups[("other_true_labels", "multi" if true[i].sum() >= 2 else "zero_or_one")].append(i)
    output.mkdir(exist_ok=True, parents=True)
    stats, cases, by_group = {}, [], []
    for j, label in enumerate(TYPES):
        stats[label] = counts(true[:, j], pred[:, j], p[:, j])
        stats[label]["fp_other_true_positive"] = int((~true[:, j] & pred[:, j] & true.any(1)).sum())
        stats[label]["fp_type_zero_articles"] = int((~true[:, j] & pred[:, j] & ~true.any(1)).sum())
        for kind, condition in [("FP", ~true[:, j] & pred[:, j]), ("FN", true[:, j] & ~pred[:, j])]:
            indexes = np.flatnonzero(condition)
            confidence = p[indexes, j] if kind == "FP" else -p[indexes, j]
            for i in indexes[np.argsort(-confidence)[:10]]:
                row = rows[i]
                cases.append(
                    {
                        "article_id": row["article_id"],
                        "source": row["source"],
                        "label": label,
                        "error": kind,
                        "probability": float(p[i, j]),
                        "reference_types": "|".join(t for t, v in zip(TYPES, true[i]) if v),
                        "predicted_types": "|".join(t for t, v in zip(TYPES, pred[i]) if v),
                        "title": row["title"],
                        "content_excerpt": row["content"][:500],
                    }
                )
        for (kind, group), indexes in sorted(groups.items()):
            by_group.append(
                {
                    "kind": kind,
                    "group": group,
                    "label": label,
                    **counts(true[indexes, j], pred[indexes, j], p[indexes, j]),
                }
            )
    for name, data in [("high_confidence_cases.csv", cases), ("error_groups.csv", by_group)]:
        if data:
            with (output / name).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    report = {
        "split": "validation_selection",
        "label_origin": "pseudo",
        "n": len(rows),
        "macro_f1": float(np.mean([r["f1"] for r in stats.values()])),
        "by_label": stats,
    }
    if subtype_source:
        report["misleading_subtype_recall"] = misleading_subtype_recall(
            dataset, subtype_source, rows, true, pred
        )
        report["subtype_note"] = "Groups can overlap; missing subtype is reported as unknown."
    (output / "error_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", required=True, type=Path)
    p.add_argument("--partition", required=True, type=Path)
    p.add_argument("--predictions", required=True, type=Path)
    p.add_argument("--thresholds", required=True, type=Path)
    p.add_argument("--variant", choices=["shared_weights", "per_type_weights"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--subtype-source", type=Path)
    a = p.parse_args()
    if a.predictions.suffix == ".npz":
        with np.load(a.predictions) as prediction:
            if prediction["ids"].tolist() != [r["article_id"] for r in read_csv(a.partition)]:
                raise ValueError("Prediction IDs disagree with partition")
            probabilities = prediction["probabilities"]
    else:
        probabilities = np.load(a.predictions)
    config = json.loads(a.thresholds.read_text())
    entry = config[a.variant] if a.variant else config.get("winner", config)
    thresholds = entry["thresholds"]
    analyze(
        a.dataset_root,
        a.partition,
        probabilities,
        np.asarray(thresholds),
        a.output,
        a.subtype_source,
    )
