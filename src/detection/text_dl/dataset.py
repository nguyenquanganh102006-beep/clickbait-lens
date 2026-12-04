"""Text-only dataset loader and long-text encoding strategies (P1-P4)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.common.dataset import file_sha256, read_csv

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_DIR = REPO_ROOT / "data" / "manifests" / "dataset_v1.0"
TEXT_CSV_NAMES = ("data_v2_text.csv", "data_v2.csv", "data.csv")
DEFAULT_TYPE_COLUMNS = (
    "type_curiosity_gap",
    "type_exaggeration",
    "type_emotional_bait",
    "type_question_based",
    "type_misleading_presentation",
)
SLIM_COLUMNS = (
    "article_id",
    "title",
    "content",
    "split",
    "source",
    "consistency_tc",
    "clickbait_label",
    *DEFAULT_TYPE_COLUMNS,
)
DEFAULT_V2_SCHEMA: dict[str, Any] = {
    "dataset_version": "2.0",
    "seed": 20261124,
    "detection": {"column": "clickbait_label", "classes": {"0": "Non-clickbait", "1": "Clickbait"}},
    "types": [
        "curiosity_gap",
        "exaggeration",
        "emotional_bait",
        "question_based",
        "misleading_presentation",
    ],
    "type_columns": list(DEFAULT_TYPE_COLUMNS),
}
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹ_]+", re.UNICODE)


def _json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _find_csv(root: Path) -> Path:
    if root.is_file():
        return root
    for name in TEXT_CSV_NAMES:
        cand = root / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"None of {TEXT_CSV_NAMES} found at '{root}'")


def _has_direct_splits(folder: Path) -> bool:
    return all((folder / f"{sp}.csv").is_file() for sp in ("train", "validation", "test"))


def _resolve_paths(root: str | Path, manifest_dir: str | Path | None) -> tuple[Path, Path, str]:
    """Return `(csv_path, metadata_dir, layout)` where `layout` is `'manifest'` or `'split_dir'`."""
    p = Path(root)
    csv_path = _find_csv(p)
    if manifest_dir is not None:
        mdir = Path(manifest_dir)
        if (mdir / "manifest.json").is_file():
            return csv_path, mdir, "manifest"
        if _has_direct_splits(mdir):
            return csv_path, mdir, "split_dir"
        return csv_path, mdir, "manifest"
    base = p.parent if p.is_file() else p
    if (base / "manifest.json").is_file() and (base / "splits" / "train.csv").is_file():
        return csv_path, base, "manifest"
    if _has_direct_splits(base):
        return csv_path, base, "split_dir"
    return csv_path, DEFAULT_MANIFEST_DIR, "manifest"


def _load_schema(mdir: Path, layout: str) -> tuple[dict[str, Any], str]:
    sp = mdir / "label_schema.json"
    if sp.is_file():
        return json.loads(sp.read_text(encoding="utf-8")), file_sha256(sp)
    if layout == "split_dir":
        return dict(DEFAULT_V2_SCHEMA), _json_sha256(DEFAULT_V2_SCHEMA)
    raise FileNotFoundError(f"label_schema.json not found at '{mdir}'")


def _split_csv_path(mdir: Path, layout: str, split: str) -> Path:
    return mdir / (f"splits/{split}.csv" if layout == "manifest" else f"{split}.csv")


def _verify_split_dir(csv_path: Path, mdir: Path) -> dict[str, Any]:
    """Validate direct split-folder layout (v2: `train.csv`, `validation.csv`, `test.csv`)."""
    seen_ids: dict[str, str] = {}
    seen_groups: dict[str, str] = {}
    split_hashes: dict[str, str] = {}
    for sp in ("train", "validation", "test"):
        fp = mdir / f"{sp}.csv"
        if not fp.is_file():
            raise FileNotFoundError(f"Missing split file: {fp}")
        split_hashes[sp] = file_sha256(fp)
        rows = read_csv(fp)
        local_ids: set[str] = set()
        for r in rows:
            aid = r["article_id"]
            if aid in local_ids:
                raise ValueError(f"Duplicate article_id '{aid}' in {sp}.csv")
            local_ids.add(aid)
            if aid in seen_ids:
                raise ValueError(f"Split ID overlap for '{aid}': {seen_ids[aid]} vs {sp}")
            seen_ids[aid] = sp
            if r.get("split") and r["split"] != sp:
                raise ValueError(f"Split column mismatch in {sp}.csv for '{aid}': {r['split']}")
            gid = r.get("leakage_group_id", "")
            if gid:
                prev = seen_groups.get(gid)
                if prev is not None and prev != sp:
                    raise ValueError(f"Leakage group '{gid}' crosses {prev} and {sp}")
                seen_groups[gid] = sp

    schema, schema_sha = _load_schema(mdir, "split_dir")
    ver = str(schema.get("dataset_version", "2.0"))
    split_sha = _json_sha256(split_hashes)
    manifest_sha = _json_sha256(
        {"dataset_version": ver, "split_hashes": split_hashes, "label_schema_sha256": schema_sha}
    )
    return {
        "csv_path": csv_path,
        "manifest_dir": mdir,
        "layout": "split_dir",
        "csv_mode": "slim" if csv_path.name == "data_v2_text.csv" else "split_dir",
        "data_csv_sha256": file_sha256(csv_path),
        "dataset_version": ver,
        "dataset_manifest_sha256": manifest_sha,
        "split_assignments_sha256": split_sha,
        "label_schema_sha256": schema_sha,
    }


def _read_needed_rows(
    csv_path: Path, wanted_ids: set[str], type_columns: Sequence[str]
) -> dict[str, dict[str, str]]:
    """Stream CSV keeping only columns needed for Text-DL and rows in `wanted_ids`."""
    keep = (
        "article_id",
        "title",
        "content",
        "split",
        "source",
        "consistency_tc",
        "clickbait_label",
        *type_columns,
    )
    csv.field_size_limit(100_000_000)
    records: dict[str, dict[str, str]] = {}
    need = len(wanted_ids)
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty CSV: {csv_path}")
        col_idx = {name: i for i, name in enumerate(header)}
        if "article_id" not in col_idx:
            raise ValueError(f"Missing 'article_id' column in {csv_path.name}")
        aid_i = col_idx["article_id"]
        keep_idx = [(col, col_idx.get(col)) for col in keep]
        for row in reader:
            if aid_i >= len(row):
                continue
            aid = row[aid_i]
            if aid in wanted_ids:
                records[aid] = {
                    col: (row[i] if i is not None and i < len(row) else "") for col, i in keep_idx
                }
                if len(records) >= need:
                    break
    missing = wanted_ids - records.keys()
    if missing:
        sample = sorted(missing)[:5]
        raise ValueError(f"{len(missing)} split article_ids missing from {csv_path.name}: {sample}")
    return records


def verify_text_dataset(
    root: str | Path, *, manifest_dir: str | Path | None = None, allow_source_csv: bool = True
) -> dict[str, Any]:
    """Verify dataset integrity for either sealed manifest (v1) or direct split-folder (v2)."""
    csv_path, mdir, layout = _resolve_paths(root, manifest_dir)
    if layout == "split_dir":
        return _verify_split_dir(csv_path, mdir)

    manifest = json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
    prot = manifest["protected_sha256"]
    for rel in (
        "label_schema.json",
        "split_assignments.csv",
        "splits/train.csv",
        "splits/validation.csv",
        "splits/test.csv",
    ):
        if file_sha256(mdir / rel) != prot[rel]:
            raise ValueError(f"Manifest checksum mismatch: {rel}")

    data_sha = file_sha256(csv_path)
    if data_sha == prot["data.csv"]:
        mode = "release"
    elif allow_source_csv and data_sha == manifest.get("source_sha256"):
        mode = "source"
    else:
        raise ValueError(f"data.csv SHA-256 mismatch: {data_sha}")

    return {
        "csv_path": csv_path,
        "manifest_dir": mdir,
        "layout": "manifest",
        "csv_mode": mode,
        "data_csv_sha256": data_sha,
        "dataset_version": manifest["dataset_version"],
        "dataset_manifest_sha256": file_sha256(mdir / "manifest.json"),
        "split_assignments_sha256": file_sha256(mdir / "split_assignments.csv"),
        "label_schema_sha256": file_sha256(mdir / "label_schema.json"),
    }


def export_slim_text_dataset(
    dataset_root: str | Path,
    output_dir: str | Path,
    *,
    manifest_dir: str | Path | None = None,
    allow_source_csv: bool = True,
) -> dict[str, Any]:
    """Stream raw dataset CSV into a compact text-only `data_v2_text.csv` + copied split CSVs."""
    prov = verify_text_dataset(
        dataset_root, manifest_dir=manifest_dir, allow_source_csv=allow_source_csv
    )
    csv_path, mdir, layout = prov["csv_path"], prov["manifest_dir"], prov["layout"]
    schema, _ = _load_schema(mdir, layout)
    type_cols = list(schema["type_columns"])

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    id_to_split: dict[str, str] = {}
    ordered_ids: list[str] = []
    split_counts: dict[str, int] = {}
    for sp in ("train", "validation", "test"):
        src_sp = _split_csv_path(mdir, layout, sp)
        shutil.copy2(src_sp, out_dir / f"{sp}.csv")
        rows = read_csv(src_sp)
        split_counts[sp] = len(rows)
        for r in rows:
            aid = r["article_id"]
            id_to_split[aid] = sp
            ordered_ids.append(aid)

    if (mdir / "label_schema.json").is_file():
        shutil.copy2(mdir / "label_schema.json", out_dir / "label_schema.json")

    records = _read_needed_rows(csv_path, set(ordered_ids), type_cols)
    cols = [
        "article_id",
        "title",
        "content",
        "split",
        "source",
        "consistency_tc",
        "clickbait_label",
        *type_cols,
    ]
    out_csv = out_dir / "data_v2_text.csv"
    tmp_csv = out_csv.with_suffix(".csv.tmp")
    pos_counts: dict[str, int] = {"train": 0, "validation": 0, "test": 0}
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for aid in ordered_ids:
            r = dict(records[aid])
            sp = id_to_split[aid]
            if not (r.get("title") or "").strip() or not (r.get("content") or "").strip():
                raise ValueError(f"Empty title/content for article_id='{aid}'")
            if r.get("clickbait_label") not in ("0", "1"):
                raise ValueError(f"Invalid clickbait_label for article_id='{aid}'")
            if r.get("split") and r["split"] != sp:
                raise ValueError(f"Split mismatch for article_id='{aid}': {r['split']} != {sp}")
            r["split"] = sp
            pos_counts[sp] += int(r["clickbait_label"])
            w.writerow({c: r.get(c, "") for c in cols})
    os.replace(tmp_csv, out_csv)

    return {
        "source_csv": str(csv_path),
        "source_mb": round(csv_path.stat().st_size / (1024**2), 2),
        "source_sha256": prov["data_csv_sha256"],
        "output_dir": str(out_dir),
        "output_csv": str(out_csv),
        "output_mb": round(out_csv.stat().st_size / (1024**2), 2),
        "output_sha256": file_sha256(out_csv),
        "dataset_version": prov["dataset_version"],
        "split_assignments_sha256": prov["split_assignments_sha256"],
        "splits": {
            sp: {
                "n": split_counts[sp],
                "clickbait": pos_counts[sp],
                "clickbait_pct": round(100.0 * pos_counts[sp] / max(1, split_counts[sp]), 2),
            }
            for sp in ("train", "validation", "test")
        },
    }


class TextClickbaitDataset:
    """Text-only dataset enforcing fixed splits and the human-gold test gate.

    Supports both sealed manifest releases (v1.0) and direct split-folder releases
    (v2.0: `data_v2.csv`/`data_v2_text.csv` + `train.csv`/`validation.csv`/`test.csv`).

    Item dict: {article_id, title, content, targets: {detection: float32, types: float32[5]},
    masks: {detection: float32, types: float32[5]}, target_origin}.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        *,
        manifest_dir: str | Path | None = None,
        allow_source_csv: bool = True,
        allow_pseudo_test: bool = False,
        gold_csv: str | Path | None = None,
        verify_checksums: bool = True,
        max_samples: int | None = None,
    ) -> None:
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown split: {split}")
        self.split = split
        csv_path, mdir, layout = _resolve_paths(root, manifest_dir)
        self.schema, schema_sha = _load_schema(mdir, layout)
        if verify_checksums:
            self.provenance = verify_text_dataset(
                root, manifest_dir=mdir, allow_source_csv=allow_source_csv
            )
        elif layout == "split_dir":
            split_hashes = {
                sp: file_sha256(mdir / f"{sp}.csv") for sp in ("train", "validation", "test")
            }
            ver = str(self.schema.get("dataset_version", "2.0"))
            self.provenance = {
                "csv_path": csv_path,
                "manifest_dir": mdir,
                "layout": "split_dir",
                "csv_mode": "unverified",
                "data_csv_sha256": file_sha256(csv_path),
                "dataset_version": ver,
                "dataset_manifest_sha256": _json_sha256(
                    {
                        "dataset_version": ver,
                        "split_hashes": split_hashes,
                        "label_schema_sha256": schema_sha,
                    }
                ),
                "split_assignments_sha256": _json_sha256(split_hashes),
                "label_schema_sha256": schema_sha,
            }
        else:
            self.provenance = {
                "csv_path": csv_path,
                "manifest_dir": mdir,
                "layout": "manifest",
                "csv_mode": "unverified",
                "data_csv_sha256": file_sha256(csv_path),
                "dataset_version": str(self.schema.get("dataset_version", "1.0")),
                "dataset_manifest_sha256": file_sha256(mdir / "manifest.json"),
                "split_assignments_sha256": file_sha256(mdir / "split_assignments.csv"),
                "label_schema_sha256": schema_sha,
            }

        all_ids = [r["article_id"] for r in read_csv(_split_csv_path(mdir, layout, split))]
        ids = all_ids[:max_samples] if (max_samples is not None and gold_csv is None) else all_ids
        records = _read_needed_rows(csv_path, set(ids), self.schema["type_columns"])
        self.rows = [dict(records[aid]) for aid in ids]
        if any(r.get("split") and r["split"] != split for r in self.rows):
            raise ValueError(f"Split column mismatch in {csv_path.name} for '{split}'")

        self.target_origin = "pseudo"
        if gold_csv is not None:
            if split != "test":
                raise ValueError("gold_csv is reserved for test")
            gp = Path(gold_csv)
            rc = json.loads(gp.with_suffix(".receipt.json").read_text(encoding="utf-8"))
            if not rc.get("complete") or rc["gold_sha256"] != file_sha256(gp):
                raise ValueError("Invalid gold release")
            if rc["split_assignments_sha256"] != self.provenance["split_assignments_sha256"]:
                raise ValueError("Gold split mismatch")
            gmap = {r["article_id"]: r for r in read_csv(gp)}
            if set(gmap) != set(all_ids):
                raise ValueError("Gold ID coverage mismatch")
            for row in self.rows:
                for col in ("clickbait_label", *self.schema["type_columns"]):
                    if col in gmap[row["article_id"]]:
                        row[col] = gmap[row["article_id"]][col]
            self.target_origin = "human_gold"
            if max_samples is not None:
                self.rows = self.rows[:max_samples]
        elif split == "test" and not allow_pseudo_test:
            raise ValueError("Test is not human gold. Pass gold_csv or allow_pseudo_test=True.")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        tvals, tmask = [], []
        for c in self.schema["type_columns"]:
            raw = r.get(c, "")
            if raw in ("0", "1"):
                tvals.append(int(raw))
                tmask.append(1.0)
            else:
                tvals.append(0)
                tmask.append(0.0)
        return {
            "article_id": r["article_id"],
            "title": r["title"],
            "content": r["content"],
            "targets": {
                "detection": np.float32(r["clickbait_label"]),
                "types": np.array(tvals, dtype=np.float32),
            },
            "masks": {
                "detection": np.float32(1.0),
                "types": np.array(tmask, dtype=np.float32),
            },
            "target_origin": self.target_origin,
        }


def eval_metadata(ds: TextClickbaitDataset) -> dict[str, list[str]]:
    """Return diagnostic-only columns (`source`, `consistency_tc`); never model inputs."""
    return {
        "source": [r.get("source") or "unknown" for r in ds.rows],
        "consistency_tc": [r.get("consistency_tc") or "unknown" for r in ds.rows],
    }


def normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", str(text or ""))).strip()


def word_segmenter(enabled: bool = False) -> Callable[[str], str]:
    if not enabled:
        return normalize_text
    from pyvi import ViTokenizer

    return lambda s: ViTokenizer.tokenize(normalize_text(s)) if normalize_text(s) else ""


def format_e5(text: str, role: str, use_prefix: bool) -> str:
    return f"{'query' if role == 'query' else 'passage'}: {text}".strip() if use_prefix else text


def split_passages(content: str, words_per_passage: int = 90, overlap: int = 20) -> list[str]:
    """Split article body into overlapping passages of up to `words_per_passage` words."""
    paras = [
        normalize_text(p) for p in re.split(r"\r?\n+", str(content or "")) if normalize_text(p)
    ]
    step = max(1, words_per_passage - overlap)
    out: list[str] = []
    for p in paras or [normalize_text(content)]:
        w = p.split()
        if len(w) <= words_per_passage:
            out.append(p)
        else:
            for s in range(0, len(w), step):
                out.append(" ".join(w[s : s + words_per_passage]))
                if s + words_per_passage >= len(w):
                    break
    return out or [""]


class BM25Scorer:
    """Train-fitted lexical BM25 passage scorer for P4a."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b, self.idf, self.avgdl, self.default_idf = k1, b, {}, 90.0, 1.0

    def fit(self, docs: Sequence[str]) -> "BM25Scorer":
        df: Counter[str] = Counter()
        total = 0
        for d in docs:
            toks = [t.lower() for t in _WORD_RE.findall(normalize_text(d))]
            total += len(toks)
            df.update(set(toks))
        n = max(1, len(docs))
        self.avgdl = max(1.0, total / n)
        self.idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}
        self.default_idf = math.log((n + 0.5) / 0.5 + 1.0)
        return self

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        q = [t.lower() for t in _WORD_RE.findall(normalize_text(query))]
        scores = []
        for p in passages:
            toks = [t.lower() for t in _WORD_RE.findall(normalize_text(p))]
            tf, dl = Counter(toks), len(toks)
            s = 0.0
            for t in q:
                if tf[t]:
                    s += (
                        self.idf.get(t, self.default_idf)
                        * tf[t]
                        * (self.k1 + 1.0)
                        / (tf[t] + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
                    )
            scores.append(s)
        return scores


def select_rpr(
    title: str,
    content: str,
    *,
    budget: int,
    tok: Any,
    scores: Sequence[float] | None = None,
    bm25: BM25Scorer | None = None,
    passages: Sequence[str] | None = None,
) -> str:
    """Select highest-scoring passages within `budget` tokens and restore original order (P4)."""
    plist = list(passages) if passages is not None else split_passages(content)
    if len(plist) <= 1:
        return plist[0] if plist else ""
    sc = list(scores) if scores is not None else (bm25 or BM25Scorer()).score(title, plist)
    chosen, used = [], 0
    for idx in sorted(range(len(plist)), key=lambda i: (-float(sc[i]), i)):
        n = len(tok.encode(plist[idx], add_special_tokens=False))
        if not chosen and n > budget:
            chosen.append(idx)
            break
        if used + n <= budget:
            chosen.append(idx)
            used += n
        if used >= budget:
            break
    # Sort selected indices to keep original narrative order.
    return " ".join(plist[i] for i in sorted(chosen or [0]))


def _special(tok: Any) -> tuple[int, int, int]:
    bos = tok.cls_token_id if tok.cls_token_id is not None else (tok.bos_token_id or 0)
    eos = tok.sep_token_id if tok.sep_token_id is not None else (tok.eos_token_id or 2)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 1
    return int(bos), int(eos), int(pad)


def _slice_ids(ids: Sequence[int], budget: int, strategy: str, head_ratio: float) -> list[int]:
    if len(ids) <= budget or strategy != "head_tail":
        return list(ids[:budget])
    h = max(1, int(round(budget * head_ratio)))
    t = budget - h
    return list(ids[:h]) + (list(ids[-t:]) if t > 0 else [])


def encode_single(
    ids: Sequence[int], tok: Any, max_len: int, strategy: str = "head_only", head_ratio: float = 0.7
) -> tuple[list[int], int, bool]:
    """Return `([CLS] tokens [SEP], effective_tokens, truncated)`."""
    bos, eos, _ = _special(tok)
    budget = max(1, max_len - 2)
    seq = [bos, *_slice_ids(ids, budget, strategy, head_ratio), eos]
    return seq, len(seq), len(ids) > budget


def encode_pair(
    t_ids: Sequence[int],
    c_ids: Sequence[int],
    tok: Any,
    max_len: int,
    max_title: int = 64,
    strategy: str = "head_only",
    head_ratio: float = 0.7,
) -> tuple[list[int], int, bool]:
    """Build `[CLS] title [SEP] content [SEP]` preserving title; supports P1 and P2."""
    bos, eos, _ = _special(tok)
    t = list(t_ids)[:max_title]
    # Reserve 3 special tokens: [CLS], [SEP], [SEP].
    budget = max(0, max_len - len(t) - 3)
    c = _slice_ids(c_ids, budget, strategy, head_ratio) if budget > 0 else []
    seq = [bos, *t, eos, *c, eos]
    return seq, len(seq), len(c_ids) > budget


def encode_chunks(
    t_ids: Sequence[int],
    c_ids: Sequence[int],
    tok: Any,
    chunk_len: int = 384,
    max_chunks: int = 5,
    stride: int = 48,
    max_title: int = 64,
) -> tuple[list[list[int]], int, bool]:
    """Split content into up to `max_chunks` overlapping title-prefixed chunks (P3)."""
    bos, eos, _ = _special(tok)
    t = list(t_ids)[:max_title]
    budget = max(8, chunk_len - len(t) - 3)
    step = max(1, budget - min(stride, budget - 1))
    chunks: list[list[int]] = []
    for s in range(0, max(1, len(c_ids)), step):
        chunks.append([bos, *t, eos, *c_ids[s : s + budget], eos])
        if len(chunks) >= max_chunks or s + budget >= len(c_ids):
            break
    covered = min(len(c_ids), (len(chunks) - 1) * step + budget) if c_ids else 0
    return chunks, sum(len(c) for c in chunks), covered < len(c_ids)


def pad_1d(seqs: Sequence[Sequence[int]], pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Pad variable-length sequences to `(input_ids[B, L], attention_mask[B, L])`."""
    L = max((len(s) for s in seqs), default=1)
    x = np.full((len(seqs), L), pad_id, dtype=np.int64)
    m = np.zeros((len(seqs), L), dtype=np.int64)
    for i, s in enumerate(seqs):
        x[i, : len(s)], m[i, : len(s)] = s, 1
    return x, m


def pad_chunks(
    batch: Sequence[Sequence[Sequence[int]]], pad_id: int, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad chunk batches to `(input_ids[B, K, L], attention_mask[B, K, L], chunk_mask[B, K])`."""
    L = max((len(c) for ch in batch for c in ch), default=1)
    x = np.full((len(batch), k, L), pad_id, dtype=np.int64)
    m = np.zeros((len(batch), k, L), dtype=np.int64)
    cm = np.zeros((len(batch), k), dtype=np.float32)
    for b, ch in enumerate(batch):
        for j, s in enumerate(ch[:k]):
            x[b, j, : len(s)], m[b, j, : len(s)], cm[b, j] = s, 1, 1.0
    return x, m, cm
