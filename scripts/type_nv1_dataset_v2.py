"""Assemble a local dataset_v2.0 snapshot (outside Git) from the team's relabelled data.

  python scripts/type_nv1_dataset_v2.py --source <GD3/Labeled_data/data_v2.csv> \
      --splits <gd5/splits> --out ../data_pr/dataset_v2.0

Keeps the leader's split files byte-identical, keeps only articles that have a split, fills the
`split` column and writes split_assignments.csv, label_schema.json (v1.0 schema, version 2.0) and
a manifest with SHA-256 of every file. Refuses to write if an article lacks a label, violates
clickbait=1 <=> at least one type, or a leakage group spans two splits.
"""

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation", "test")


def sha(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return rd.fieldnames, list(rd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    csv.field_size_limit(10**9)
    out = Path(args.out)
    (out / "splits").mkdir(parents=True, exist_ok=True)
    schema = json.loads(
        (ROOT / "data/manifests/dataset_v1.0/label_schema.json").read_text(encoding="utf-8")
    )
    schema["dataset_version"] = "2.0"
    label_cols = ["clickbait_label", *schema["type_columns"]]

    assign, group_split = [], {}
    for s in SPLITS:
        shutil.copyfile(Path(args.splits) / f"{s}.csv", out / "splits" / f"{s}.csv")
        for r in read(out / "splits" / f"{s}.csv")[1]:
            if group_split.setdefault(r["leakage_group_id"], s) != s:
                raise ValueError(f"Leakage group {r['leakage_group_id']} spans two splits")
            assign.append(
                {
                    "article_id": r["article_id"],
                    "leakage_group_id": r["leakage_group_id"],
                    "split": s,
                }
            )
    split_of = {a["article_id"]: a["split"] for a in assign}
    if len(split_of) != len(assign):
        raise ValueError("Article in more than one split")

    fields, rows = read(args.source)
    rows = [r for r in rows if r["article_id"] in split_of]
    if {r["article_id"] for r in rows} != set(split_of):
        raise ValueError("Split lists articles missing from the source")
    for r in rows:
        if any(r[c] not in ("0", "1") for c in label_cols):
            raise ValueError(f"Missing label: {r['article_id']}")
        if (r["clickbait_label"] == "1") != any(r[c] == "1" for c in schema["type_columns"]):
            raise ValueError(f"clickbait/type logic violated: {r['article_id']}")
        r["split"] = split_of[r["article_id"]]

    with open(out / "data.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\r\n")
        w.writeheader()
        w.writerows(rows)
    with open(out / "split_assignments.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["article_id", "leakage_group_id", "split"], lineterminator="\n")
        w.writeheader()
        w.writerows(assign)
    (out / "label_schema.json").write_text(
        json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    protected = [
        "data.csv",
        "split_assignments.csv",
        "label_schema.json",
        *[f"splits/{s}.csv" for s in SPLITS],
    ]
    manifest = {
        "dataset_version": "2.0",
        "seed": schema["seed"],
        "build": "local NV1 snapshot: team data_v2.csv + leader splits (not the official release)",
        "source_sha256": sha(args.source),
        "split_counts": {s: sum(a["split"] == s for a in assign) for s in SPLITS},
        "protected_sha256": {p: sha(out / p) for p in protected},
        "built_at": datetime.now(timezone.utc).isoformat(),
        "label_origin": "pseudo",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest["split_counts"]), "rows", len(rows))


if __name__ == "__main__":
    main()
