"""Build train-only blind review forms and benchmark retrieval on calibration."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.finetune_type import body_text
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv, verify_release

TARGET_LABELS = ("misleading_presentation", "exaggeration", "curiosity_gap")
TOKEN = re.compile(r"\w{2,}", re.UNICODE)


def normalized(text):
    return " ".join(text.casefold().split())


def windows(title, content):
    words = content.split()
    spans = [" ".join(words[i : i + 100]) for i in range(0, max(1, len(words) - 50), 50)]
    query = set(TOKEN.findall(title.casefold()))
    counts = [Counter(TOKEN.findall(span.casefold())) for span in spans]
    freq = Counter(term for bag in counts for term in query & bag.keys())
    idf = {term: math.log1p((len(spans) - n + 0.5) / (n + 0.5)) for term, n in freq.items()}
    scores = [
        sum(idf[term] * bag[term] / (bag[term] + 1.2) for term in query & bag.keys())
        for bag in counts
    ]
    order = sorted(range(len(spans)), key=lambda i: (-scores[i], i))
    lead_ranked = [0, *(i for i in order if i != 0)]
    return {
        "legacy": [body_text({"title": title, "content": content}, True)],
        "lead_plus_two": [spans[i] for i in lead_ranked[:3]],
        "ranked_three": [spans[i] for i in order[:3]],
    }


def disagreements(row):
    votes = {}
    for entry in json.loads(row["annotation_passes_json"] or "[]") or []:
        phase = entry.get("phase")
        if phase in {"primary", "blind_review"}:
            labels = (entry.get("output") or {}).get("types", {})
            votes[phase] = [labels.get(label, {}).get("label") for label in TYPES]
    if len(votes) != 2 or any(v not in (0, 1) for ballot in votes.values() for v in ballot):
        return []
    return [label for label, a, b in zip(TYPES, votes["primary"], votes["blind_review"]) if a != b]


def take_unique(pool, limit, used):
    chosen = []
    for row in pool:
        if len(chosen) == limit:
            break
        group = row["leakage_group_id"]
        if group not in used:
            chosen.append(row)
            used.add(group)
    if len(chosen) != limit:
        raise ValueError(f"Only {len(chosen)} eligible groups for a requested {limit}")
    return chosen


def benchmark(rows, references):
    totals = {label: Counter() for label in TYPES}
    for row in rows:
        ref = references[row["article_id"]]
        evidence = json.loads(ref["type_evidence"] or "{}") or {}
        body = normalized(row["content"])
        candidates = None
        for label in TYPES:
            if row[f"type_{label}"] != "1":
                continue
            counts = totals[label]
            counts["positive"] += 1
            span = normalized((evidence.get(label) or {}).get("content_span") or "")
            if not span or span not in body:
                continue
            counts["exact_body_span"] += 1
            if candidates is None:
                candidates = {
                    k: [normalized(v) for v in items]
                    for k, items in windows(row["title"], row["content"]).items()
                }
            for name, items in candidates.items():
                counts[name] += int(any(span in item for item in items))
    return totals


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(args):
    root = args.dataset_root
    manifest = verify_release(root)
    source_sha = file_sha256(args.source)
    if source_sha != manifest["source_sha256"]:
        raise ValueError("Annotation snapshot hash mismatch")
    assignments = {r["article_id"]: r for r in read_csv(root / "split_assignments.csv")}
    partition = read_csv(args.partition)
    train_ids = {aid for aid, r in assignments.items() if r["split"] == "train"}
    holdout_groups = {r["leakage_group_id"] for r in assignments.values() if r["split"] != "train"}
    cal_ids = {r["article_id"] for r in partition if r["partition"] == "calibration"}
    if any(
        assignments[r["article_id"]]["split"] != "validation"
        or assignments[r["article_id"]]["leakage_group_id"] != r["leakage_group_id"]
        for r in partition
    ):
        raise ValueError("Partition disagrees with the release")
    data = {
        r["article_id"]: r
        for r in read_csv(root / "data.csv")
        if r["article_id"] in train_ids | cal_ids
    }
    references = {}
    with args.source.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            aid = r["article_id"]
            if aid in data:
                if aid in references or any(
                    r[f"type_{t}"] != data[aid][f"type_{t}"] for t in TYPES
                ):
                    raise ValueError(f"Mismatched annotation for {aid}")
                references[aid] = r
    if set(references) != train_ids | cal_ids:
        raise ValueError("Incomplete annotation snapshot coverage")
    rng = random.Random(args.seed)
    train = [
        references[aid] | {"leakage_group_id": assignments[aid]["leakage_group_id"]}
        for aid in sorted(train_ids)
    ]
    rng.shuffle(train)
    used = set(holdout_groups)
    random_rows = []
    for level, quota in (("1", 10), ("2", 20), ("3", 70)):
        random_rows.extend(
            take_unique((r for r in train if r["source_level"] == level), quota, used)
        )
    disputed = {r["article_id"]: disagreements(r) for r in train}
    focus = [r for r in train if set(disputed[r["article_id"]]) & set(TARGET_LABELS)]
    focus.sort(key=lambda r: TARGET_LABELS[0] not in disputed[r["article_id"]])
    difficult_rows = take_unique(focus, 100, used)
    selected = random_rows + difficult_rows
    rng.shuffle(selected)
    calibration_rows = [data[aid] for aid in sorted(cal_ids)]
    retrieval = benchmark(calibration_rows, references)

    args.output.mkdir(parents=True, exist_ok=False)
    fields = ("article_id", "title", "content", "lead", "image_path", "image_caption")
    write_jsonl(
        args.output / "review_inputs.jsonl",
        ({f: data[r["article_id"]].get(f) for f in fields} for r in selected),
    )
    for name in ("reviewer_a", "reviewer_b"):
        write_jsonl(
            args.output / f"{name}.jsonl",
            (
                {
                    "article_id": r["article_id"],
                    "types": dict.fromkeys(TYPES),
                    "evidence": {},
                    "reason": None,
                    "reviewer_id": None,
                }
                for r in selected
            ),
        )
    random_ids = {r["article_id"] for r in random_rows}
    write_jsonl(
        args.output / "reference_after_review.jsonl",
        (
            {
                "article_id": r["article_id"],
                "cohort": "random" if r["article_id"] in random_ids else "disagreement",
                "source_level": r["source_level"],
                "leakage_group_id": r["leakage_group_id"],
                "types": {t: int(r[f"type_{t}"]) for t in TYPES},
                "disagreements": disputed[r["article_id"]],
            }
            for r in selected
        ),
    )
    summary = {
        "seed": args.seed,
        "source_sha256": source_sha,
        "partition_sha256": file_sha256(args.partition),
        "sample": {
            name: {
                "n": len(rows),
                "level_counts": Counter(r["source_level"] for r in rows),
                "disputed_labels": Counter(t for r in rows for t in disputed[r["article_id"]]),
            }
            for name, rows in (("random", random_rows), ("disagreement", difficult_rows))
        },
        "calibration_rows": len(calibration_rows),
        "content_evidence_retrieval_before_tokenization": retrieval,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "source", "partition", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
