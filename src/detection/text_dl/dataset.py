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
_SENT_RE = re.compile(r"(?<=[.!?…])\s+")


def _find_csv(dataset_root: Path) -> Path:
    if dataset_root.is_file() and dataset_root.suffix.lower() == ".csv":
        return dataset_root
    candidate = dataset_root / "data.csv"
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"data.csv not found at '{dataset_root}'")


def _find_manifest_dir(dataset_root: Path, manifest_dir: Path | None) -> Path:
    if manifest_dir is not None:
        return Path(manifest_dir)
    base = dataset_root.parent if dataset_root.is_file() else dataset_root
    if (base / "manifest.json").is_file() and (base / "splits" / "train.csv").is_file():
        return base
    return DEFAULT_MANIFEST_DIR


def verify_text_dataset(
    dataset_root: str | Path,
    *,
    manifest_dir: str | Path | None = None,
    allow_source_csv: bool = True,
) -> dict[str, Any]:
    """Verify SHA-256 digests of data.csv and frozen split/schema files against manifest.json.

    Returns provenance dict with resolved paths, csv_mode ('release'|'source'), and SHA-256 hashes.
    """
    root = Path(dataset_root)
    csv_path = _find_csv(root)
    mdir = _find_manifest_dir(root, Path(manifest_dir) if manifest_dir else None)
    manifest = json.loads((mdir / "manifest.json").read_text(encoding="utf-8"))
    protected = manifest["protected_sha256"]

    for rel in (
        "label_schema.json",
        "split_assignments.csv",
        "splits/train.csv",
        "splits/validation.csv",
        "splits/test.csv",
    ):
        if file_sha256(mdir / rel) != protected[rel]:
            raise ValueError(f"Manifest checksum mismatch: {rel}")

    data_sha = file_sha256(csv_path)
    release_sha = protected["data.csv"]
    source_sha = manifest.get("source_sha256")
    if data_sha == release_sha:
        csv_mode = "release"
    elif allow_source_csv and source_sha and data_sha == source_sha:
        csv_mode = "source"
    else:
        raise ValueError(f"data.csv SHA-256 mismatch: {data_sha}")

    return {
        "csv_path": csv_path,
        "manifest_dir": mdir,
        "csv_mode": csv_mode,
        "data_csv_sha256": data_sha,
        "dataset_version": manifest["dataset_version"],
        "dataset_manifest_sha256": file_sha256(mdir / "manifest.json"),
        "split_assignments_sha256": file_sha256(mdir / "split_assignments.csv"),
        "label_schema_sha256": file_sha256(mdir / "label_schema.json"),
    }


class TextClickbaitDataset:
    """Text-only map dataset enforcing fixed splits and the human-gold test gate.

    __getitem__ returns:
        {
            "article_id": str,
            "title": str,
            "content": str,
            "targets": {"detection": float32 scalar, "types": float32[5]},
            "masks": {"detection": float32 scalar, "types": float32[5]},
            "target_origin": "pseudo" | "human_gold",
        }
    """

    def __init__(
        self,
        dataset_root: str | Path,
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
        root = Path(dataset_root)
        mdir = _find_manifest_dir(root, Path(manifest_dir) if manifest_dir else None)

        if verify_checksums:
            self.provenance = verify_text_dataset(
                root, manifest_dir=mdir, allow_source_csv=allow_source_csv
            )
            csv_path = self.provenance["csv_path"]
        else:
            csv_path = _find_csv(root)
            self.provenance = {
                "csv_path": csv_path,
                "manifest_dir": mdir,
                "csv_mode": "unverified",
                "data_csv_sha256": file_sha256(csv_path),
                "dataset_version": "1.0",
                "dataset_manifest_sha256": file_sha256(mdir / "manifest.json"),
                "split_assignments_sha256": file_sha256(mdir / "split_assignments.csv"),
                "label_schema_sha256": file_sha256(mdir / "label_schema.json"),
            }

        self.schema = json.loads((mdir / "label_schema.json").read_text(encoding="utf-8"))
        ids = [r["article_id"] for r in read_csv(mdir / f"splits/{split}.csv")]
        if len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate article_id in splits/{split}.csv")

        records = {r["article_id"]: r for r in read_csv(csv_path)}
        missing = [aid for aid in ids if aid not in records]
        if missing:
            raise ValueError(f"data.csv missing {len(missing)} IDs from split '{split}'")
        self.rows = [dict(records[aid]) for aid in ids]
        if self.rows and self.rows[0].get("split"):
            if any(r.get("split") != split for r in self.rows):
                raise ValueError(f"Row split column mismatch against splits/{split}.csv")

        self.target_origin = "pseudo"
        if gold_csv is not None:
            if split != "test":
                raise ValueError("gold_csv is reserved for the test split")
            gold_path = Path(gold_csv)
            receipt = json.loads(gold_path.with_suffix(".receipt.json").read_text(encoding="utf-8"))
            if not receipt.get("complete") or receipt["gold_sha256"] != file_sha256(gold_path):
                raise ValueError("Gold release missing or incomplete")
            if receipt["split_assignments_sha256"] != file_sha256(mdir / "split_assignments.csv"):
                raise ValueError("Gold release belongs to another split")
            gold_by_id = {r["article_id"]: r for r in read_csv(gold_path)}
            if len(gold_by_id) != len(ids) or set(gold_by_id) != set(ids):
                raise ValueError("Gold ID coverage mismatch")
            for row in self.rows:
                g = gold_by_id[row["article_id"]]
                for col in ("clickbait_label", *self.schema["type_columns"]):
                    if col in g:
                        row[col] = g[col]
            self.target_origin = "human_gold"
        elif split == "test" and not allow_pseudo_test:
            raise ValueError(
                "Test is not human gold. Pass gold_csv or allow_pseudo_test=True for diagnostics."
            )

        if max_samples is not None:
            if max_samples < 1:
                raise ValueError("max_samples must be >= 1")
            self.rows = self.rows[:max_samples]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        types = np.array([int(row[c]) for c in self.schema["type_columns"]], dtype=np.float32)
        return {
            "article_id": row["article_id"],
            "title": row["title"],
            "content": row["content"],
            "targets": {"detection": np.float32(row["clickbait_label"]), "types": types},
            "masks": {"detection": np.float32(1.0), "types": np.ones(5, dtype=np.float32)},
            "target_origin": self.target_origin,
        }


def load_eval_metadata(dataset: TextClickbaitDataset) -> dict[str, list[str]]:
    """Return diagnostic-only grouping columns (`source`, `consistency_tc`); never model inputs."""
    return {
        "source": [row.get("source") or "unknown" for row in dataset.rows],
        "consistency_tc": [row.get("consistency_tc") or "unknown" for row in dataset.rows],
    }


def normalize_text(text: str) -> str:
    """Normalize Unicode to NFC and collapse repeated whitespace."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", str(text or ""))).strip()


def make_word_segmenter(enabled: bool = False) -> Callable[[str], str]:
    """Return a pyvi Vietnamese word segmenter when enabled, otherwise `normalize_text`."""
    if not enabled:
        return normalize_text
    try:
        from pyvi import ViTokenizer
    except ImportError as exc:
        raise ImportError("word_segment=True requires `pyvi`") from exc

    def _segment(text: str) -> str:
        norm = normalize_text(text)
        return ViTokenizer.tokenize(norm) if norm else ""

    return _segment


def format_e5(text: str, *, role: str, use_prefix: bool) -> str:
    """Prepend E5 task prefix (`query: ` or `passage: `) when `use_prefix` is enabled."""
    if not use_prefix:
        return text
    prefix = "query: " if role == "query" else "passage: "
    return f"{prefix}{text}".strip()


def split_into_passages(
    content: str, *, passage_words: int = 90, overlap_words: int = 20
) -> list[str]:
    """Split article body into overlapping passages of up to `passage_words` words."""
    if not content or not content.strip():
        return [""]
    paragraphs = [normalize_text(p) for p in re.split(r"\r?\n+", str(content)) if normalize_text(p)]
    passages: list[str] = []
    step = max(1, passage_words - overlap_words)

    for para in paragraphs or [normalize_text(content)]:
        words = para.split()
        if len(words) <= passage_words:
            passages.append(para)
            continue
        sentences = [s.strip() for s in _SENT_RE.split(para) if s.strip()]
        if len(sentences) > 1:
            buf: list[str] = []
            buf_len = 0
            for sent in sentences:
                sw = len(sent.split())
                if buf and buf_len + sw > passage_words:
                    passages.append(" ".join(buf))
                    tail = " ".join(buf).split()[-overlap_words:] if overlap_words else []
                    buf = [" ".join(tail), sent] if tail else [sent]
                    buf_len = len(tail) + sw
                else:
                    buf.append(sent)
                    buf_len += sw
            if buf:
                passages.append(" ".join(buf))
        else:
            for start in range(0, len(words), step):
                passages.append(" ".join(words[start : start + passage_words]))
                if start + passage_words >= len(words):
                    break
    return passages or [normalize_text(content)]


def _lex_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(normalize_text(text))]


class TrainFittedBM25:
    """Lexical BM25 passage scorer with corpus IDF fitted strictly on training documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.idf: dict[str, float] = {}
        self.default_idf, self.avgdl = 1.0, 90.0
        self.fitted = False

    def fit(self, documents: Sequence[str]) -> "TrainFittedBM25":
        df: Counter[str] = Counter()
        total_len = 0
        n_docs = max(1, len(documents))
        for doc in documents:
            toks = _lex_tokens(doc)
            total_len += len(toks)
            for term in set(toks):
                df[term] += 1
        self.avgdl = max(1.0, total_len / n_docs)
        self.idf = {t: math.log((n_docs - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}
        self.default_idf = math.log((n_docs + 0.5) / 0.5 + 1.0)
        self.fitted = True
        return self

    def score_passages(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return relevance score float[len(passages)] for `query` against each passage."""
        q_toks = _lex_tokens(query)
        if not q_toks or not passages:
            return [0.0] * len(passages)
        tokenized = [_lex_tokens(p) for p in passages]
        if self.fitted:
            avgdl, idf_map, default_idf = self.avgdl, self.idf, self.default_idf
        else:
            # Per-article local IDF fallback when no training corpus statistics are provided.
            n_docs = len(tokenized)
            avgdl = max(1.0, sum(len(t) for t in tokenized) / max(1, n_docs))
            ldf: Counter[str] = Counter(term for toks in tokenized for term in set(toks))
            idf_map = {t: math.log((n_docs - f + 0.5) / (f + 0.5) + 1.0) for t, f in ldf.items()}
            default_idf = math.log((n_docs + 0.5) / 0.5 + 1.0)

        scores = []
        for toks in tokenized:
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for term in q_toks:
                freq = tf.get(term, 0)
                if freq:
                    denom = freq + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                    score += idf_map.get(term, default_idf) * (freq * (self.k1 + 1.0)) / denom
            scores.append(score)
        return scores


def select_relevant_passages(
    title: str,
    content: str,
    *,
    budget_tokens: int,
    tokenizer: Any,
    scores: Sequence[float] | None = None,
    bm25: TrainFittedBM25 | None = None,
    passage_words: int = 90,
    overlap_words: int = 20,
    passages_override: Sequence[str] | None = None,
) -> str:
    """Select top-scoring passages within `budget_tokens` and restore original reading order."""
    passages = (
        list(passages_override)
        if passages_override is not None
        else split_into_passages(content, passage_words=passage_words, overlap_words=overlap_words)
    )
    if len(passages) <= 1:
        return passages[0] if passages else ""

    p_scores = (
        list(scores)
        if scores is not None
        else (bm25 or TrainFittedBM25()).score_passages(title, passages)
    )
    ranked = sorted(range(len(passages)), key=lambda i: (-float(p_scores[i]), i))

    chosen: list[int] = []
    used = 0
    for idx in ranked:
        n_tok = len(tokenizer.encode(passages[idx], add_special_tokens=False))
        if not chosen and n_tok > budget_tokens:
            chosen.append(idx)
            break
        if used + n_tok <= budget_tokens:
            chosen.append(idx)
            used += n_tok
        if used >= budget_tokens:
            break
    # Sort selected indices to preserve original article narrative order.
    chosen = sorted(chosen or [0])
    return " ".join(passages[i] for i in chosen)


def select_lead_plus_rpr(
    title: str, content: str, *, lead_words: int = 40, window_words: int = 90
) -> str:
    """Concatenate leading words with the body window having highest lexical overlap with title."""
    words = normalize_text(content).split()
    if len(words) <= lead_words + window_words:
        return " ".join(words)
    terms = {tok for tok in _lex_tokens(title) if len(tok) >= 3}
    step = max(1, window_words - min(15, window_words // 3))
    windows = [words[s : s + window_words] for s in range(lead_words, min(len(words), 2400), step)]
    best = max(windows, key=lambda w: len(terms.intersection(_lex_tokens(" ".join(w)))))
    return " ".join(words[:lead_words] + best)


def _special_ids(tokenizer: Any) -> tuple[int, int, int]:
    bos = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    eos = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
    return int(0 if bos is None else bos), int(2 if eos is None else eos), int(pad)


def encode_single(
    ids: Sequence[int],
    *,
    tokenizer: Any,
    max_length: int,
    strategy: str = "head_only",
    head_ratio: float = 0.7,
) -> tuple[list[int], dict[str, Any]]:
    """Build `[CLS] tokens [SEP]` with `head_only` or `head_tail` slicing.

    Returns (token_ids: list[int], stats: {"effective_tokens": int, "truncated": bool}).
    """
    bos, eos, _ = _special_ids(tokenizer)
    budget = max(1, max_length - 2)
    truncated = len(ids) > budget
    if strategy == "head_tail" and truncated:
        head_n = max(1, int(round(budget * head_ratio)))
        tail_n = budget - head_n
        kept = list(ids[:head_n]) + (list(ids[-tail_n:]) if tail_n > 0 else [])
    else:
        kept = list(ids[:budget])
    seq = [bos, *kept, eos]
    return seq, {"effective_tokens": len(seq), "truncated": truncated}


def encode_pair(
    title_ids: Sequence[int],
    content_ids: Sequence[int],
    *,
    tokenizer: Any,
    max_length: int,
    max_title_tokens: int = 64,
    strategy: str = "head_only",
    head_ratio: float = 0.7,
) -> tuple[list[int], dict[str, Any]]:
    """Build `[CLS] title [SEP] content [SEP]`, preserving title up to `max_title_tokens`.

    Returns (token_ids: list[int], stats: {"effective_tokens": int, "truncated": bool}).
    """
    bos, eos, _ = _special_ids(tokenizer)
    t_ids = list(title_ids)[:max_title_tokens]
    # Reserve 3 special tokens: [CLS], [SEP], [SEP].
    budget = max(0, max_length - len(t_ids) - 3)
    truncated = len(content_ids) > budget
    if budget == 0 or not content_ids:
        c_ids: list[int] = []
    elif strategy == "head_tail" and truncated:
        head_n = max(1, int(round(budget * head_ratio)))
        tail_n = budget - head_n
        c_ids = list(content_ids[:head_n]) + (list(content_ids[-tail_n:]) if tail_n > 0 else [])
    else:
        c_ids = list(content_ids[:budget])
    seq = [bos, *t_ids, eos, *c_ids, eos]
    return seq, {"effective_tokens": len(seq), "truncated": truncated}


def encode_chunks(
    title_ids: Sequence[int],
    content_ids: Sequence[int],
    *,
    tokenizer: Any,
    chunk_length: int = 384,
    max_chunks: int = 5,
    chunk_stride: int = 48,
    max_title_tokens: int = 64,
    title_aware: bool = True,
) -> tuple[list[list[int]], dict[str, Any]]:
    """Split content into up to `max_chunks` overlapping chunks, optionally prefixed with title.

    Returns (chunks: list[list[int]], stats: {"n_chunks": int, "effective_tokens": int, "truncated": bool}).
    """
    bos, eos, _ = _special_ids(tokenizer)
    t_ids = list(title_ids)[:max_title_tokens]
    budget = max(8, chunk_length - (len(t_ids) + 3 if title_aware else 2))
    step = max(1, budget - min(chunk_stride, budget - 1))

    chunks: list[list[int]] = []
    if not content_ids:
        chunks.append([bos, *t_ids, eos, eos] if title_aware else [bos, eos])
    else:
        for start in range(0, len(content_ids), step):
            part = list(content_ids[start : start + budget])
            chunks.append([bos, *t_ids, eos, *part, eos] if title_aware else [bos, *part, eos])
            if len(chunks) >= max_chunks or start + budget >= len(content_ids):
                break

    covered = min(len(content_ids), (len(chunks) - 1) * step + budget) if content_ids else 0
    return chunks, {
        "n_chunks": len(chunks),
        "effective_tokens": sum(len(c) for c in chunks),
        "truncated": covered < len(content_ids),
    }


def pad_1d(sequences: Sequence[Sequence[int]], pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Pad variable-length sequences into `(input_ids[B, L], attention_mask[B, L])` int64 arrays."""
    max_len = max((len(s) for s in sequences), default=1)
    ids = np.full((len(sequences), max_len), pad_id, dtype=np.int64)
    mask = np.zeros((len(sequences), max_len), dtype=np.int64)
    for i, s in enumerate(sequences):
        ids[i, : len(s)] = s
        mask[i, : len(s)] = 1
    return ids, mask


def pad_chunks(
    batch_chunks: Sequence[Sequence[Sequence[int]]], pad_id: int, max_chunks: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad chunked sequences into `(input_ids[B, K, L], attention_mask[B, K, L], chunk_mask[B, K])`."""
    max_len = max((len(c) for chunks in batch_chunks for c in chunks), default=1)
    bsz = len(batch_chunks)
    ids = np.full((bsz, max_chunks, max_len), pad_id, dtype=np.int64)
    mask = np.zeros((bsz, max_chunks, max_len), dtype=np.int64)
    ch_mask = np.zeros((bsz, max_chunks), dtype=np.float32)
    for b, chunks in enumerate(batch_chunks):
        for k, seq in enumerate(chunks[:max_chunks]):
            ids[b, k, : len(seq)] = seq
            mask[b, k, : len(seq)] = 1
            ch_mask[b, k] = 1.0
    return ids, mask, ch_mask
