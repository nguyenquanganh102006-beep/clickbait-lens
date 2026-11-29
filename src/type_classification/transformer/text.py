"""Dựng văn bản đầu vào cho encoder.

input = "title" -> chỉ tiêu đề
input = "full"  -> cặp (tiêu đề, sapo + phần đầu nội dung); tokenizer cắt phần thứ hai trước

PhoBERT cần văn bản đã tách từ (pyvi): dùng các cột *_seg do segment_frame() tạo.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TEXT_FIELDS = ("title", "lead", "content_head")
SEG_SUFFIX = "_seg"
INPUT_MODES = ("title", "full")


def _join(*parts: str) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def build_text_pairs(
    frame: pd.DataFrame, input_mode: str, segmented: bool
) -> tuple[list[str], list[str] | None]:
    """Trả về (text_a, text_b). text_b = None khi input_mode = 'title'."""
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input phải là một trong {INPUT_MODES}, nhận '{input_mode}'")
    suffix = SEG_SUFFIX if segmented else ""
    missing = [f + suffix for f in TEXT_FIELDS if f + suffix not in frame.columns]
    if missing:
        hint = " Chạy segment_frame()/ensure_segmented() trước (cần pyvi)." if segmented else ""
        raise KeyError(f"Thiếu cột {missing}.{hint}")
    titles = frame["title" + suffix].fillna("").astype(str).tolist()
    if input_mode == "title":
        return titles, None
    leads = frame["lead" + suffix].fillna("").astype(str)
    contents = frame["content_head" + suffix].fillna("").astype(str)
    return titles, [_join(a, b) for a, b in zip(leads, contents)]


def segment_frame(frame: pd.DataFrame, fields=TEXT_FIELDS) -> pd.DataFrame:
    """Thêm cột <field>_seg bằng pyvi.ViTokenizer (ghép từ bằng '_', đúng yêu cầu của PhoBERT)."""
    from pyvi import ViTokenizer  # chỉ cần trên máy train

    out = frame.copy()
    for field in fields:
        values = out[field].fillna("").astype(str).tolist()
        out[field + SEG_SUFFIX] = [ViTokenizer.tokenize(v) if v.strip() else "" for v in values]
        print(f"  đã tách từ cột {field}")
    return out


def ensure_segmented(parquet_in: str | Path, parquet_out: str | Path) -> pd.DataFrame:
    """Đọc bản đã tách từ nếu có, nếu chưa thì tách từ (vài phút) rồi lưu lại."""
    parquet_out = Path(parquet_out)
    if parquet_out.is_file():
        return pd.read_parquet(parquet_out)
    frame = segment_frame(pd.read_parquet(parquet_in))
    parquet_out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(parquet_out, index=False)
    return frame
