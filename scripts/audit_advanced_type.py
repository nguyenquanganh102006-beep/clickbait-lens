"""Type-specific audit on the frozen dataset and its existing leakage evidence."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

from scripts.validate_research_dataset import validate
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv


def write_table(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def audit(root, eda, output):
    release = validate(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    eda_source = json.loads((eda / "eda_summary.json").read_text(encoding="utf-8"))
    if eda_source["input_sha256"] != manifest["source_sha256"]:
        raise ValueError("EDA near-duplicate evidence belongs to another source snapshot")
    records = read_csv(root / "data.csv")
    assignments = {r["article_id"]: r["split"] for r in read_csv(root / "split_assignments.csv")}
    images = read_csv(root / "image_manifest.csv")
    paths = {r["article_id"]: r["image_path"] for r in images}
    if len(paths) != len(images) or set(paths) != set(assignments):
        raise ValueError("Invalid image manifest coverage")
    seen_hash = {}
    for row in images:
        current_split = assignments[row["article_id"]]
        if seen_hash.setdefault(row["file_sha256"], current_split) != current_split:
            raise ValueError("Identical image appears across splits")
    names = list(TYPES)
    matrices = {split: [] for split in release["counts"]}
    seen = set()
    for row in records:
        aid = row["article_id"]
        if aid in seen or assignments.get(aid) != row["split"]:
            raise ValueError(f"Invalid article assignment: {aid}")
        seen.add(aid)
        if (
            not row["title"].strip()
            or not row["content"].strip()
            or paths[aid] != row["image_path"]
        ):
            raise ValueError(f"Missing or mismatched model input: {aid}")
        if not (root / paths[aid]).is_file():
            raise ValueError(f"Missing image: {aid}")
        values = [row["type_" + t] for t in TYPES]
        if any(v not in {"0", "1"} for v in values) or row["clickbait_label"] not in {"0", "1"}:
            raise ValueError(f"Unknown label: {aid}")
        values = list(map(int, values))
        if max(values) != int(row["clickbait_label"]):
            raise ValueError(f"Detection/Type mismatch: {aid}")
        matrices[row["split"]].append(values)
    if seen != set(assignments):
        raise ValueError("CSV coverage mismatch")
    pairs = read_csv(eda / "tables/near_duplicate_pairs.csv")
    # Endpoint headers are explicit so the audit cannot silently skip a pair.
    endpoints = [k for k in pairs[0] if k.startswith("article_id")] if pairs else []
    if pairs and len(endpoints) != 2:
        raise ValueError(f"Unsupported near-duplicate endpoint schema: {list(pairs[0])}")
    for pair in pairs:
        a, b = (pair[k] for k in endpoints)
        if assignments[a] != assignments[b]:
            raise ValueError(f"Near-duplicate crosses splits: {a}, {b}")
    output.mkdir(parents=True, exist_ok=True)
    distribution, combinations = [], []
    for split, rows in matrices.items():
        labels = np.asarray(rows, dtype=np.int64)
        distribution.extend(
            (split, name, int(count), len(labels), float(count / len(labels)))
            for name, count in zip(names, labels.sum(0))
        )
        combinations.extend(
            (split, "".join(map(str, pattern)), sum(pattern), count)
            for pattern, count in sorted(Counter(map(tuple, rows)).items())
        )
    write_table(
        output / "label_distribution.csv",
        ["split", "label", "positive", "total", "fraction"],
        distribution,
    )
    write_table(
        output / "label_combinations.csv",
        ["split", "pattern_in_schema_order", "cardinality", "count"],
        combinations,
    )
    y = np.asarray(matrices["train"], dtype=np.int64)
    cooccurrence = y.T @ y
    conditional = cooccurrence / cooccurrence.diagonal().clip(min=1)[:, None]
    for filename, values in [
        ("cooccurrence", cooccurrence),
        ("conditional", conditional),
        ("correlation", np.corrcoef(y.T)),
    ]:
        write_table(output / f"label_{filename}.csv", ["label", *names], zip(names, *values.T))
    report = {
        **release,
        "data_sha256": file_sha256(root / "data.csv"),
        "missing_label_cells": 0,
        "label_logic_errors": 0,
        "duplicate_article_ids": 0,
        "missing_images": 0,
        "near_duplicate_pairs_checked": len(pairs),
        "cross_split_near_duplicates": 0,
        "jpeg_structure_checks_inherited": json.loads(
            (root / "validation_report.json").read_text()
        )["image_structure_verification_passed"],
    }
    (output / "data_quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--eda-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/advanced-type-audit")
    args = parser.parse_args()
    audit(args.dataset_root, args.eda_root, args.output)
