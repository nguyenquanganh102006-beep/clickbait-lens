"""Apply adjudicated, paired pilot reviews to a separate train-only overlay."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv


def load(path):
    result = {}
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            row = json.loads(line)
            aid = row["article_id"]
            if aid in result:
                raise ValueError(f"Duplicate review ID: {aid}")
            result[aid] = row
    return result


def valid_ballot(row):
    types = row.get("types", {})
    evidence = row.get("evidence", {})
    identity = row.get("reviewer_id")
    return (
        isinstance(identity, str)
        and bool(identity.strip())
        and set(types) == set(TYPES)
        and all(type(types[t]) is int and types[t] in (0, 1) for t in TYPES)
        and all(isinstance(evidence.get(t), str) and evidence[t].strip() for t in TYPES if types[t])
    )


def run(args):
    base = load(args.pilot / "reference_after_review.jsonl")
    split = args.dataset_root / "split_assignments.csv"
    train = {
        r["article_id"]: r["leakage_group_id"] for r in read_csv(split) if r["split"] == "train"
    }
    if len(base) != 200 or any(train.get(aid) != r["leakage_group_id"] for aid, r in base.items()):
        raise ValueError("Review sample does not match the 200 official train IDs")
    ballots = [load(args.pilot / name) for name in ("reviewer_a.jsonl", "reviewer_b.jsonl")]
    if any(set(b) != base.keys() for b in ballots):
        raise ValueError("Review form ID coverage differs from the pilot")
    complete = [sum(valid_ballot(row) for row in b.values()) for b in ballots]
    if complete != [len(base)] * 2:
        print(json.dumps({"ready": False, "complete": complete, "required_each": len(base)}))
        return
    a, b = ballots
    if any(
        a[k]["reviewer_id"].strip().casefold() == b[k]["reviewer_id"].strip().casefold()
        for k in base
    ):
        raise ValueError("Both forms must come from distinct reviewers")
    disputed = [k for k in base if a[k]["types"] != b[k]["types"]]
    if disputed and args.adjudication is None:
        print(json.dumps({"ready": False, "needs_adjudication_ids": disputed}))
        return
    adjudicated = load(args.adjudication) if args.adjudication else {}
    if set(disputed) != set(adjudicated) or any(
        not valid_ballot(row) or not str(row.get("reason") or "").strip()
        for row in adjudicated.values()
    ):
        raise ValueError("Each disputed article needs a complete decision and reason")
    changes = []
    stats = {r["cohort"]: {"reviewed": 0, "changed": 0} for r in base.values()}
    for aid, ref in base.items():
        stats[ref["cohort"]]["reviewed"] += 1
        reviewed = adjudicated.get(aid, a[aid])
        if ref["types"] != reviewed["types"]:
            stats[ref["cohort"]]["changed"] += 1
            changes.append(
                {
                    "article_id": aid,
                    "old_types": ref["types"],
                    "types": reviewed["types"],
                    "evidence": reviewed["evidence"],
                    "reason": reviewed.get("reason"),
                }
            )
    receipt = {
        "ready": True,
        "reviewed": len(base),
        "disputed": len(disputed),
        "statistics": stats,
        "split_sha256": file_sha256(split),
        "data_sha256": file_sha256(args.dataset_root / "data.csv"),
        "review_sha256": [
            file_sha256(args.pilot / name) for name in ("reviewer_a.jsonl", "reviewer_b.jsonl")
        ],
        "adjudication_sha256": file_sha256(args.adjudication) if args.adjudication else None,
        "changes": changes,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"ready": True, "statistics": stats}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "pilot", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--adjudication", type=Path)
    run(parser.parse_args())
