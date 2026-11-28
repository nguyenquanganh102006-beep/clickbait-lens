"""Text-only reader for the Title-Content branch (reads data.csv + the official splits).

Streams data.csv and keeps only the columns this branch needs, so it does not need
images and does not hold all 121 columns in memory. Splits come from the official
split files, never from the `split` column inside data.csv.

For official benchmark runs the group should switch to src.common.dataset.ClickbaitDataset
once the dataset_v1.0 snapshot (with manifest.json checksums and images) is available.
"""

import csv
import random
from pathlib import Path

from src.common.contracts import CONSISTENCY
from src.common.dataset import file_sha256

SPLITS = ("train", "validation", "test")
KEEP = ("article_id", "title", "content", "consistency_tc", "split", "annotation_model")
LABEL_ID = {name: i for i, name in enumerate(CONSISTENCY)}
NOT_AVAILABLE = -100  # same code as the contract: masked, never a fourth class


def annotator_group(model_name):
    """Coarse group of the labelling model. Used ONLY for diagnostics, never as a feature."""
    m = str(model_name or "")
    if m == "gpt-6-luna":
        return "gpt-6-luna"
    if m.startswith("gemini"):
        return "gemini"
    if m in ("gpt-6.2-sol", "leader_ai"):
        return m
    return "other"


def parse_label(value):
    v = (value or "").strip()
    if v in LABEL_ID:
        return LABEL_ID[v]
    if v == "Not Available":
        return NOT_AVAILABLE
    raise ValueError(f"Unexpected consistency_tc value: {v!r}")


def read_split_ids(splits_dir):
    out = {}
    for s in SPLITS:
        with (Path(splits_dir) / f"{s}.csv").open(encoding="utf-8-sig", newline="") as f:
            ids = [r["article_id"] for r in csv.DictReader(f)]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate article_id inside split {s}")
        out[s] = ids
    everything = [a for s in SPLITS for a in out[s]]
    if len(set(everything)) != len(everything):
        raise ValueError("An article appears in more than one split")
    return out


def release_hashes(splits_dir):
    """SHA-256 of the release files that sit next to splits/ (for run.json and checkpoints)."""
    base = Path(splits_dir).parent
    names = {
        "manifest": "manifest.json",
        "split": "split_assignments.csv",
        "schema": "label_schema.json",
    }
    return {
        k: (file_sha256(base / v) if (base / v).exists() else "unavailable")
        for k, v in names.items()
    }


def _subset(rows, limit, rng):
    """Pipeline-check subset: half minority-class rows, rest Consistent. Distorts prevalence."""
    minority = [r for r in rows if r["label"] > 0]
    rest = [r for r in rows if r["label"] <= 0]
    take_min = rng.sample(minority, min(len(minority), limit // 2))
    take_rest = rng.sample(rest, min(len(rest), limit - len(take_min)))
    return take_min + take_rest


def load_tc(data_csv, splits_dir, limit=None, seed=20261124):
    """Return ({split: [row dict]}, info). Row: article_id, title, content, label, group."""
    ids = read_split_ids(splits_dir)
    assigned = {a: s for s, lst in ids.items() for a in lst}
    found, mismatch = {}, 0
    csv.field_size_limit(10_000_000)
    with Path(data_csv).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            aid = row["article_id"]
            split = assigned.get(aid)
            if split is None:
                continue
            if row.get("split") and row["split"] != split:
                mismatch += 1
            found[aid] = {k: row.get(k) or "" for k in KEEP}
    missing = [a for a in assigned if a not in found]
    if missing:
        raise ValueError(
            f"{len(missing)} split articles are missing from data.csv, e.g. {missing[:3]}"
        )
    out = {}
    for s in SPLITS:
        rows = []
        for a in ids[s]:
            r = found[a]
            rows.append(
                {
                    "article_id": a,
                    "title": r["title"],
                    "content": r["content"],
                    "label": parse_label(r["consistency_tc"]),
                    "group": annotator_group(r["annotation_model"]),
                }
            )
        if limit:
            rows = _subset(rows, limit, random.Random(f"{seed}-{s}"))
        out[s] = rows
    return out, {"split_column_mismatch": mismatch}
