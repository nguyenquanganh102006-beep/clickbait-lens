"""Text-only dataset loader and long-text encoding strategies (P1-P4)."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from src.common.dataset import file_sha256, read_csv

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_DIR = REPO_ROOT / "data" / "manifests" / "dataset_v1.0"
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹ_]+", re.UNICODE)


def _resolve_paths(root: str | Path, manifest_dir: str | Path | None) -> tuple[Path, Path]:
    p = Path(root)
    csv_path = p if p.is_file() else p / "data.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"data.csv not found at '{root}'")
    if manifest_dir is not None:
        return csv_path, Path(manifest_dir)
    base = p.parent if p.is_file() else p
    if (base / "manifest.json").is_file() and (base / "splits" / "train.csv").is_file():
        return csv_path, base
    return csv_path, DEFAULT_MANIFEST_DIR


def verify_text_dataset(
    root: str | Path, *, manifest_dir: str | Path | None = None, allow_source_csv: bool = True
) -> dict[str, Any]:
    """Verify SHA-256 of data.csv and frozen split/schema manifests."""
    csv_path, mdir = _resolve_paths(root, manifest_dir)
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
        "csv_mode": mode,
        "data_csv_sha256": data_sha,
        "dataset_version": manifest["dataset_version"],
        "dataset_manifest_sha256": file_sha256(mdir / "manifest.json"),
        "split_assignments_sha256": file_sha256(mdir / "split_assignments.csv"),
        "label_schema_sha256": file_sha256(mdir / "label_schema.json"),
    }


class TextClickbaitDataset:
    """Text-only dataset enforcing fixed splits and the human-gold test gate.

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
        csv_path, mdir = _resolve_paths(root, manifest_dir)
        self.provenance = (
            verify_text_dataset(root, manifest_dir=mdir, allow_source_csv=allow_source_csv)
            if verify_checksums
            else {
                "csv_path": csv_path,
                "manifest_dir": mdir,
                "csv_mode": "unverified",
                "data_csv_sha256": file_sha256(csv_path),
                "dataset_version": "1.0",
                "dataset_manifest_sha256": file_sha256(mdir / "manifest.json"),
                "split_assignments_sha256": file_sha256(mdir / "split_assignments.csv"),
                "label_schema_sha256": file_sha256(mdir / "label_schema.json"),
            }
        )
        self.schema = json.loads((mdir / "label_schema.json").read_text(encoding="utf-8"))
        ids = [r["article_id"] for r in read_csv(mdir / f"splits/{split}.csv")]
        records = {r["article_id"]: r for r in read_csv(csv_path)}
        self.rows = [dict(records[aid]) for aid in ids]
        if (
            self.rows
            and self.rows[0].get("split")
            and any(r.get("split") != split for r in self.rows)
        ):
            raise ValueError(f"Split column mismatch in data.csv for '{split}'")

        self.target_origin = "pseudo"
        if gold_csv is not None:
            if split != "test":
                raise ValueError("gold_csv is reserved for test")
            gp = Path(gold_csv)
            rc = json.loads(gp.with_suffix(".receipt.json").read_text(encoding="utf-8"))
            if not rc.get("complete") or rc["gold_sha256"] != file_sha256(gp):
                raise ValueError("Invalid gold release")
            if rc["split_assignments_sha256"] != file_sha256(mdir / "split_assignments.csv"):
                raise ValueError("Gold split mismatch")
            gmap = {r["article_id"]: r for r in read_csv(gp)}
            if set(gmap) != set(ids):
                raise ValueError("Gold ID coverage mismatch")
            for row in self.rows:
                for col in ("clickbait_label", *self.schema["type_columns"]):
                    if col in gmap[row["article_id"]]:
                        row[col] = gmap[row["article_id"]][col]
            self.target_origin = "human_gold"
        elif split == "test" and not allow_pseudo_test:
            raise ValueError("Test is not human gold. Pass gold_csv or allow_pseudo_test=True.")

        if max_samples is not None:
            self.rows = self.rows[:max_samples]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        types = np.array([int(r[c]) for c in self.schema["type_columns"]], dtype=np.float32)
        return {
            "article_id": r["article_id"],
            "title": r["title"],
            "content": r["content"],
            "targets": {"detection": np.float32(r["clickbait_label"]), "types": types},
            "masks": {"detection": np.float32(1.0), "types": np.ones(5, dtype=np.float32)},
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
