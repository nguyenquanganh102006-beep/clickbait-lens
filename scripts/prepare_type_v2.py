"""Materialize the official v2 ID splits as a verified input for the Type pipeline."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv, verify_release


SPLITS = {"train": 36834, "validation": 7893, "test": 7893}
TYPE_COLUMNS = [f"type_{name}" for name in TYPES]
RELATIONS = ["consistency_tc", "consistency_ti", "consistency_ic"]
CLASSES = {"Consistent": 0, "Inconsistent": 1, "Insufficient Evidence": 2}
ASSIGNMENT = ["article_id", "leakage_group_id", "split"]
INPUT_FIELDS = [
    "article_id", "title", "content", "lead", "image_path", "image_caption", "image_sha256",
    "image_group_id", "source", "source_level", "url", "contributor", "label_provider",
    "annotation_model", "label_status", "human_review_status", "clickbait_label",
    *TYPE_COLUMNS, *RELATIONS,
]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def open_rows(path):
    return path.open(encoding="utf-8-sig", newline="")


def prepare(source, output):
    source = source.resolve()
    output = output.resolve()
    report = json.loads((source / "split_validation.json").read_text(encoding="utf-8"))
    csv_path = source / "data_v2.csv"
    if report["split_counts"] != SPLITS or file_sha256(csv_path) != report["source_sha256"]:
        raise ValueError("Data does not match the shared v2 split report")
    if output.exists():
        manifest = verify_release(output)
        if manifest["source_sha256"] != report["source_sha256"]:
            raise ValueError("Existing derived release belongs to another v2 export")
        for name, expected in report["files_sha256"].items():
            if file_sha256(output / "splits" / name) != expected:
                raise ValueError(f"Existing derived release uses another split: {name}")
        print(f"Verified existing release: {output}", flush=True)
        return
    membership = {}
    group_splits = {}
    split_rows = {}
    for name, count in SPLITS.items():
        path = source / "splits" / f"{name}.csv"
        if file_sha256(path) != report["files_sha256"][path.name]:
            raise ValueError(f"Split checksum mismatch: {name}")
        entries = read_csv(path)
        if len(entries) != count:
            raise ValueError(f"Unexpected count for {name}")
        for row in entries:
            aid, group = row["article_id"], row["leakage_group_id"]
            if (
                not aid or not group or aid in membership or row["split"] != name
                or group_splits.setdefault(group, name) != name
            ):
                raise ValueError(f"Invalid split row for {aid}")
            membership[aid] = row
        split_rows[name] = entries
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".type-v2-", dir=output.parent) as directory:
        staging = Path(directory) / "release"
        staging.mkdir()
        (staging / "splits").mkdir()
        for name in SPLITS:
            shutil.copyfile(source / "splits" / f"{name}.csv", staging / "splits" / f"{name}.csv")
        with (staging / "split_assignments.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=ASSIGNMENT, lineterminator="\n")
            writer.writeheader()
            writer.writerows(membership.values())
        seen = set()
        val_labels = {}
        positives = {name: Counter() for name in SPLITS}
        protected_paths = ["data.csv", "image_manifest.csv", "split_assignments.csv",
                           "label_schema.json", "validation_partition.csv",
                           *(f"splits/{name}.csv" for name in SPLITS)]
        csv.field_size_limit(50_000_000)
        print("Reading and joining official v2 article IDs", flush=True)
        with (
            open_rows(csv_path) as f,
            (staging / "data.csv").open("w", encoding="utf-8-sig", newline="") as out,
            (staging / "image_manifest.csv").open("w", encoding="utf-8", newline="") as img,
        ):
            writer = csv.DictWriter(out, fieldnames=[*INPUT_FIELDS, "leakage_group_id", "split",
                                                    "dataset_version", "target_origin"])
            images = csv.DictWriter(img, fieldnames=["article_id", "image_path", "image_sha256"])
            writer.writeheader()
            images.writeheader()
            for row in csv.DictReader(f):
                aid = row["article_id"]
                marker = membership.get(aid)
                if marker is None:
                    if row["merge_ready"] == "True":
                        raise ValueError(f"Ready row missing from official split: {aid}")
                    continue
                values = [row[key] for key in TYPE_COLUMNS]
                if (aid in seen or row["merge_ready"] != "True" or not row["title"]
                    or not row["content"] or not row["image_path"]
                    or not all(value in {"0", "1"} for value in values)
                    or row["clickbait_label"] != max(values)
                    or any(row[c] not in CLASSES for c in RELATIONS)):
                    raise ValueError(f"Invalid training payload for {aid}")
                seen.add(aid)
                split = marker["split"]
                writer.writerow({**{key: row[key] for key in INPUT_FIELDS},
                                 **marker, "dataset_version": "2.0", "target_origin": "pseudo"})
                images.writerow({key: row[key] for key in images.fieldnames})
                positives[split].update({key: int(value) for key, value in zip(TYPES, values)})
                if split == "validation":
                    val_labels[aid] = values
        if seen != membership.keys():
            raise ValueError("Some split IDs do not exist in the v2 CSV")
        partition_counts = Counter()
        partition_support = {name: Counter() for name in ("calibration", "selection")}
        with (staging / "validation_partition.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["article_id", "partition"])
            for row in split_rows["validation"]:
                group_key = hashlib.sha256(("type-opt-v2:" + row["leakage_group_id"]).encode()).hexdigest()
                name = "calibration" if int(group_key[:8], 16) % 10 < 4 else "selection"
                aid = row["article_id"]
                writer.writerow([aid, name])
                partition_counts[name] += 1
                partition_support[name].update(dict(zip(TYPES, map(int, val_labels[aid]))))
        if min(count for support in partition_support.values() for count in support.values()) < 10:
            raise ValueError("Validation partition underrepresents a Type label")
        write_json(staging / "label_schema.json", {
            "dataset_version": "2.0", "seed": report["seed"], "types": list(TYPES),
            "type_columns": TYPE_COLUMNS, "consistency_columns": RELATIONS, "consistency_classes": CLASSES,
        })
        write_json(staging / "manifest.json", {
            "dataset_version": "2.0", "seed": report["seed"], "source_sha256": report["source_sha256"],
            "split_counts": SPLITS, "gold_test_status": "pseudo_only", "gold_verified_articles": 0,
            "validation_partition": {"counts": partition_counts, "positives": partition_support},
            "positive_counts": positives,
            "protected_sha256": {path: file_sha256(staging / path) for path in protected_paths},
        })
        verify_release(staging)
        staging.rename(output)
    print(json.dumps({"output": str(output), "validation_partition": partition_counts,
                      "type_positive_counts": positives}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
