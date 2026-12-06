"""Load data/clean/data.csv + the shared splits and check them before training.

Labels: 1 / 0 / missing. Missing (or label_mask_json false) means *unknown*, never 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .labels import DETECTION_COLUMN, MASK_COLUMNS, TYPE_COLUMNS, TYPE_LABELS, mask_column

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")

TEXT_COLUMNS = ("title", "lead", "content")
META_COLUMNS = (
    "annotation_prompt_version",
    "annotation_model",
    "category_normalized",
    "duplicate_group_id",
)
_READ_COLUMNS = (
    "article_id",
    *TEXT_COLUMNS,
    DETECTION_COLUMN,
    *TYPE_COLUMNS,
    "label_mask_json",
    *META_COLUMNS,
)


class DataCheckError(ValueError):
    """Raised when data.csv / splits are not usable for training."""


def load_splits(splits_dir: str | Path) -> pd.DataFrame:
    """Read train/validation/test.csv -> one frame with article_id, leakage_group_id, split."""
    splits_dir = Path(splits_dir)
    frames = []
    for name in SPLIT_NAMES:
        path = splits_dir / f"{name}.csv"
        if not path.is_file():
            raise DataCheckError(f"Thiếu file split: {path}")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if set(frame["split"].unique()) != {name}:
            raise DataCheckError(f"{path} có giá trị split khác '{name}'")
        frames.append(frame[["article_id", "leakage_group_id", "split"]])
    splits = pd.concat(frames, ignore_index=True)
    if splits["article_id"].duplicated().any():
        raise DataCheckError("Một article_id nằm trong nhiều split")
    crossing = splits.groupby("leakage_group_id")["split"].nunique()
    if (crossing > 1).any():
        raise DataCheckError(f"{int((crossing > 1).sum())} leakage_group_id nằm ở nhiều split")
    return splits


def _parse_label(series: pd.Series, column: str) -> pd.Series:
    """'0'/'1'/'' -> 0.0/1.0/NaN. Anything else is an error."""
    text = series.fillna("").astype(str).str.strip()
    bad = ~text.isin(["", "0", "1", "0.0", "1.0"])
    if bad.any():
        raise DataCheckError(f"{column}: giá trị lạ {sorted(text[bad].unique())[:5]}")
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out[text.isin(["1", "1.0"])] = 1.0
    out[text.isin(["0", "0.0"])] = 0.0
    return out


def _parse_masks(series: pd.Series) -> pd.DataFrame:
    """label_mask_json -> one 0/1 column per type label. Missing JSON -> mask 1 (label decides)."""
    rows = []
    for raw in series.fillna(""):
        mask = json.loads(raw) if raw.strip() else {}
        rows.append([1 if mask.get(name, True) else 0 for name in TYPE_LABELS])
    return pd.DataFrame(rows, columns=list(MASK_COLUMNS), index=series.index, dtype="int8")


def load_labeled_data(data_csv: str | Path, splits_dir: str | Path) -> pd.DataFrame:
    """Return one row per split article with text, 5 type labels, masks, detection and split.

    Type label k is usable iff mask_k == 1 and type_k is not NaN; the mask column is
    updated so that it already covers both conditions.
    """
    splits = load_splits(splits_dir)
    data = pd.read_csv(
        data_csv,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        usecols=lambda c: c in _READ_COLUMNS,
    )
    missing_cols = [c for c in _READ_COLUMNS if c not in data.columns]
    if missing_cols:
        raise DataCheckError(f"data.csv thiếu cột: {missing_cols}")
    if data["article_id"].duplicated().any():
        raise DataCheckError("data.csv có article_id trùng")

    frame = splits.merge(data, on="article_id", how="left", indicator=True)
    lost = frame["_merge"] != "both"
    if lost.any():
        raise DataCheckError(f"{int(lost.sum())} article_id trong split không có trong data.csv")
    frame = frame.drop(columns="_merge")

    frame[DETECTION_COLUMN] = _parse_label(frame[DETECTION_COLUMN], DETECTION_COLUMN)
    for column in TYPE_COLUMNS:
        frame[column] = _parse_label(frame[column], column)
    masks = _parse_masks(frame["label_mask_json"])
    for label, column in zip(TYPE_LABELS, TYPE_COLUMNS):
        masks[mask_column(label)] &= frame[column].notna().astype("int8")
    frame = pd.concat([frame.drop(columns="label_mask_json"), masks], axis=1)

    for column in TEXT_COLUMNS:
        frame[column] = frame[column].fillna("").astype(str)
    if (frame["title"].str.strip() == "").any():
        raise DataCheckError("Có bài thiếu title")
    return frame


def check_label_logic(frame: pd.DataFrame) -> dict[str, int]:
    """Count Detection–Type contradictions among rows whose labels are known."""
    types = frame[list(TYPE_COLUMNS)]
    any_type = (types == 1).any(axis=1)
    all_known_zero = (types == 0).all(axis=1)
    det = frame[DETECTION_COLUMN]
    return {
        "type1_but_detection0": int((any_type & (det == 0)).sum()),
        "detection1_but_all_types0": int((all_known_zero & (det == 1)).sum()),
    }


def duplicate_groups_crossing_splits(frame: pd.DataFrame) -> int:
    """duplicate_group_id from data.csv that appear in more than one split (should be 0)."""
    groups = frame.loc[
        frame["duplicate_group_id"].str.strip() != "", ["duplicate_group_id", "split"]
    ]
    return int((groups.groupby("duplicate_group_id")["split"].nunique() > 1).sum())
