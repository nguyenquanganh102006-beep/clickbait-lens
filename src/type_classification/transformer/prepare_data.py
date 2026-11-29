"""Bước 1 – Dựng file dữ liệu gọn cho Type classification từ data/clean.

Đọc data.csv + splits/*.csv, kiểm tra, rồi ghi:
  type_data.parquet     1 dòng / bài: split, title, lead, content_head, 5 nhãn type, mask, detection, metadata
  label_stats.csv       số dương / tỉ lệ từng nhãn theo split và theo annotation_prompt_version
  prepare_report.json   kiểm tra dữ liệu, pos_weight (từ train), thống kê độ dài, hash file

Không sửa data.csv, không gọi API. Tách từ cho PhoBERT làm ở notebook Kaggle (cần pyvi).

Chạy trong thư mục clickbait-lens:
  .\\.venv\\Scripts\\python.exe -m src.type_classification.transformer.prepare_data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.type_classification.data import (
    SPLIT_NAMES,
    check_label_logic,
    duplicate_groups_crossing_splits,
    load_labeled_data,
)
from src.type_classification.labels import (
    DETECTION_COLUMN,
    MASK_COLUMNS,
    TYPE_COLUMNS,
    TYPE_LABELS,
    mask_column,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DATA = REPO.parent / "data" / "clean" / "data.csv"
DEFAULT_SPLITS = REPO.parent / "data" / "clean" / "splits"
DEFAULT_OUT = REPO / "data" / "output" / "type_clf"

# 256 token ~ 150–200 từ tiếng Việt; giữ dư 400 từ để thử độ dài khác mà không phải dựng lại.
DEFAULT_CONTENT_WORDS = 400
OUTPUT_COLUMNS = [
    "article_id",
    "split",
    "leakage_group_id",
    "title",
    "lead",
    "content_head",
    "content_words",
    *TYPE_COLUMNS,
    *MASK_COLUMNS,
    DETECTION_COLUMN,
    # Chỉ để phân tích kết quả, KHÔNG đưa vào mô hình:
    "annotation_prompt_version",
    "annotation_model",
    "category_normalized",
]


def content_head(text: str, max_words: int) -> str:
    """Lấy max_words từ đầu nội dung; nối các đoạn bằng khoảng trắng."""
    return " ".join(text.split()[:max_words])


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def label_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Số dương / tỉ lệ / số nhãn biết được cho detection + 5 type, theo split và theo prompt."""
    rows = []
    groupings = [("split", s, frame[frame["split"] == s]) for s in SPLIT_NAMES]
    groupings += [("split", "all", frame)]
    groupings += [
        ("annotation_prompt_version", v, g)
        for v, g in frame.groupby("annotation_prompt_version", sort=True)
    ]
    for group_by, value, part in groupings:
        row = {"group_by": group_by, "group": value, "n": len(part)}
        for column, mask in [(DETECTION_COLUMN, None)] + [
            (c, mask_column(lbl)) for lbl, c in zip(TYPE_LABELS, TYPE_COLUMNS)
        ]:
            usable = part[column].notna() if mask is None else part[mask] == 1
            pos = int((part.loc[usable, column] == 1).sum())
            name = column.removeprefix("type_")
            row[f"{name}_pos"] = pos
            row[f"{name}_rate"] = round(pos / usable.sum(), 4) if usable.sum() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def pos_weights(train: pd.DataFrame) -> dict[str, float]:
    """neg/pos trên tập train cho từng nhãn (dùng cho Weighted BCE, T2.3; chặn trên ở lúc train)."""
    out = {}
    for label, column in zip(TYPE_LABELS, TYPE_COLUMNS):
        usable = train[mask_column(label)] == 1
        pos = float((train.loc[usable, column] == 1).sum())
        neg = float((train.loc[usable, column] == 0).sum())
        out[label] = round(neg / pos, 4) if pos else float("nan")
    return out


def length_stats(series: pd.Series) -> dict[str, float]:
    words = series.str.split().str.len()
    q = words.quantile([0.5, 0.9, 0.99]).round(1)
    return {"median": q[0.5], "p90": q[0.9], "p99": q[0.99], "max": int(words.max())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-csv", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--content-words", type=int, default=DEFAULT_CONTENT_WORDS)
    parser.add_argument("--overwrite", action="store_true", help="Cho phép ghi đè file đã có")
    args = parser.parse_args(argv)

    out_dir: Path = args.out_dir
    targets = [out_dir / n for n in ("type_data.parquet", "label_stats.csv", "prepare_report.json")]
    if any(t.exists() for t in targets) and not args.overwrite:
        print(f"{out_dir} đã có kết quả. Thêm --overwrite nếu muốn dựng lại.", file=sys.stderr)
        return 1

    print(f"Đọc {args.data_csv} ...")
    frame = load_labeled_data(args.data_csv, args.splits_dir)
    frame["content_words"] = frame["content"].str.split().str.len().astype("int32")
    frame["content_head"] = frame["content"].map(lambda t: content_head(t, args.content_words))

    logic = check_label_logic(frame)
    dup_cross = duplicate_groups_crossing_splits(frame)
    if dup_cross:
        print(f"CẢNH BÁO: {dup_cross} duplicate_group_id nằm ở nhiều split", file=sys.stderr)

    out = frame[OUTPUT_COLUMNS].copy()
    for column in TYPE_COLUMNS + (DETECTION_COLUMN,):
        out[column] = out[column].astype("float32")  # NaN = chưa biết, giữ nguyên

    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "type_data.parquet"
    out.to_parquet(parquet_path, index=False)
    stats = label_stats(out)
    stats.to_csv(out_dir / "label_stats.csv", index=False, encoding="utf-8-sig")

    train = out[out["split"] == "train"]
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "data_csv": str(args.data_csv),
            "data_csv_sha256": sha256_file(args.data_csv),
            "splits_dir": str(args.splits_dir),
        },
        "outputs": {"type_data_parquet_sha256": sha256_file(parquet_path)},
        "labels": list(TYPE_LABELS),
        "rows": {s: int((out["split"] == s).sum()) for s in SPLIT_NAMES} | {"all": len(out)},
        "unknown_labels": {lbl: int((out[mask_column(lbl)] == 0).sum()) for lbl in TYPE_LABELS},
        "label_logic": logic,
        "duplicate_groups_crossing_splits": dup_cross,
        "pos_weight_train": pos_weights(train),
        "word_lengths": {
            "title": length_stats(out["title"]),
            "lead": length_stats(out["lead"]),
            "content_full": length_stats(frame["content"]),
        },
        "content_head_words": args.content_words,
        "share_content_cut": round(float((out["content_words"] > args.content_words).mean()), 4),
        "empty_lead": int((out["lead"].str.strip() == "").sum()),
    }
    (out_dir / "prepare_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(stats.to_string(index=False))
    print(
        json.dumps(
            {k: report[k] for k in ("rows", "label_logic", "pos_weight_train")}, ensure_ascii=False
        )
    )
    print(f"Đã ghi: {', '.join(str(t) for t in targets)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
