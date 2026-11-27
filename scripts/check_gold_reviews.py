"""Check whether the independent human reviews are ready for publication."""

import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common.dataset import read_csv, verify_release


def inspect_reviews(root):
    verify_release(root)
    spec = importlib.util.spec_from_file_location(
        "release_finalize_gold", root / "finalize_gold.py"
    )
    finalizer = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(root))
    try:
        spec.loader.exec_module(finalizer)
    finally:
        sys.path.pop(0)
    schema = json.loads((root / "label_schema.json").read_text(encoding="utf-8"))
    ids = {r["article_id"] for r in read_csv(root / "splits/test.csv")}
    fields = ["clickbait_label", *schema["type_columns"], *schema["consistency_columns"]]

    def read_form(name):
        rows = read_csv(root / "gold_review" / f"{name}.csv")
        valid, errors = {}, Counter()
        seen = set()
        for row in rows:
            aid = row["article_id"]
            if aid in seen or aid not in ids:
                raise ValueError(f"{name}: duplicate or unexpected ID {aid}")
            seen.add(aid)
            if not any(row.get(k, "").strip() for k in [*fields, "reviewer_id", "reviewed_at"]):
                continue
            try:
                finalizer.validate_review(row, schema)
            except ValueError as err:
                errors[str(err).split(": ", 1)[0]] += 1
            else:
                valid[aid] = row
        return valid, {
            "valid": len(valid),
            "missing_or_incomplete": len(ids) - len(valid),
            "invalid_entries": sum(errors.values()),
            "error_counts": dict(errors),
        }

    a, info_a = read_form("reviewer_a")
    b, info_b = read_form("reviewer_b")
    adj, _ = read_form("adjudication")
    ready_for_compare = set(a) == ids and set(b) == ids
    result = {
        "expected": len(ids),
        "reviewer_a": info_a,
        "reviewer_b": info_b,
        "both_complete": ready_for_compare,
        "ready_to_finalize": False,
    }
    if ready_for_compare:
        same = {
            aid
            for aid in ids
            if a[aid]["reviewer_id"].strip().casefold() == b[aid]["reviewer_id"].strip().casefold()
        }
        disputes = {aid for aid in ids if any(a[aid][field] != b[aid][field] for field in fields)}
        unresolved = disputes - adj.keys()
        result.update(
            {
                "same_reviewer_count": len(same),
                "disagreements": len(disputes),
                "valid_adjudications": len(disputes & adj.keys()),
                "unresolved_article_ids": sorted(unresolved),
                "ready_to_finalize": not same and not unresolved,
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect_reviews(args.dataset_root.resolve()), ensure_ascii=False, indent=2))
