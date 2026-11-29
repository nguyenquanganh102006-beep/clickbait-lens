"""Phân tích lỗi cho một run (mặc định: ensemble 3 seed PhoBERT BCE). CPU, numpy + pandas.

    python -m src.type_classification.transformer.error_analysis \
        --results data/output/type_clf/type_clf_results.zip \
        --data data/output/type_clf/type_data.parquet \
        --out data/output/type_clf/analysis/errors

Xuất ra --out:
  errors_<nhãn>.csv     top-K false positive (xác suất cao, nhãn 0) và false negative (nhãn 1, xác suất thấp)
                        kèm tiêu đề, sapo, chuyên mục, prompt version -> đọc tay để tìm nguyên nhân
  by_category.csv       F1 / AP từng nhãn theo category_normalized (chỉ nhóm đủ mẫu dương)
  by_length.csv         F1 / AP theo độ dài nội dung (số từ, chia tứ phân vị)
  cooccurrence.csv      nhãn thật và nhãn dự đoán cùng xuất hiện (nhầm lẫn giữa các type)
  error_summary.md      tóm tắt

Ngưỡng = per_label học trên val (giống T2.5).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.type_classification.labels import TYPE_LABELS
from src.type_classification.metrics import multilabel_report
from src.type_classification.transformer.analyze_results import (
    SHORT,
    _md,
    add_ensembles,
    arrays,
    load_runs,
    version_of,
)
from src.type_classification.transformer.thresholds import tune_per_label

TEXT_COLS = ["article_id", "title", "lead", "category_normalized", "content_words"]


def _clip(text, n: int = 160) -> str:
    text = "" if pd.isna(text) else str(text).replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def top_errors(test: pd.DataFrame, thr: np.ndarray, k: int) -> dict[str, pd.DataFrame]:
    out = {}
    for j, name in enumerate(TYPE_LABELS):
        y, p = test[f"y_{name}"], test[f"p_{name}"]
        others = [f"y_{n}" for n in TYPE_LABELS if n != name]
        base = test.assign(
            prob=p,
            gold=y,
            version=test["annotation_prompt_version"].map(version_of),
            other_gold=test[others].fillna(-1).astype(int).astype(str).agg("".join, axis=1),
        )
        fp = base[(y == 0) & (p >= thr[j])].nlargest(k, "prob").assign(error="FP")
        fn = base[(y == 1) & (p < thr[j])].nsmallest(k, "prob").assign(error="FN")
        cols = [
            "error",
            "prob",
            "gold",
            "clickbait_label",
            "version",
            "category_normalized",
            "content_words",
            "article_id",
            "title",
            "lead",
            "other_gold",
        ]
        frame = pd.concat([fp, fn])[cols]
        frame["lead"] = frame["lead"].map(_clip)
        frame.attrs["counts"] = (
            int(((y == 0) & (p >= thr[j])).sum()),
            int(((y == 1) & (p < thr[j])).sum()),
            int((y == 1).sum()),
        )
        out[name] = frame
    return out


def by_group(test: pd.DataFrame, key: pd.Series, thr: np.ndarray, min_pos: int) -> pd.DataFrame:
    rows = []
    for g in key.dropna().unique():
        sub = test[key == g]
        y, p = arrays(sub)
        rep = multilabel_report(y, p, thr)
        for name, s in rep["per_label"].items():
            if s["support_pos"] >= min_pos:
                rows.append(
                    {
                        "group": g,
                        "n": len(sub),
                        "label": SHORT[name],
                        "pos": s["support_pos"],
                        "f1": s["f1"],
                        "ap": s["ap"],
                        "precision": s["precision"],
                        "recall": s["recall"],
                    }
                )
    cols = ["group", "n", "label", "pos", "f1", "ap", "precision", "recall"]
    return pd.DataFrame(rows, columns=cols).sort_values(["label", "f1"], ignore_index=True)


def cooccurrence(test: pd.DataFrame, thr: np.ndarray) -> pd.DataFrame:
    """Ô (gold=a, pred=b): trong các bài có nhãn thật a, bao nhiêu % bị dự đoán b."""
    y, p = arrays(test)
    pred = p >= thr
    mat = {}
    for a, na in enumerate(TYPE_LABELS):
        m = y[:, a] == 1
        mat[f"gold_{SHORT[na]}"] = {
            f"pred_{SHORT[nb]}": float(pred[m, b].mean()) for b, nb in enumerate(TYPE_LABELS)
        }
    neg = np.nan_to_num(y, nan=0).sum(axis=1) == 0
    mat["gold_none"] = {
        f"pred_{SHORT[nb]}": float(pred[neg, b].mean()) for b, nb in enumerate(TYPE_LABELS)
    }
    return pd.DataFrame(mat).T


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--results",
        type=Path,
        nargs="+",
        default=[Path("data/output/type_clf/type_clf_results.zip")],
    )
    ap.add_argument("--data", type=Path, default=Path("data/output/type_clf/type_data.parquet"))
    ap.add_argument("--out", type=Path, default=Path("data/output/type_clf/analysis/errors"))
    ap.add_argument("--run", default="t2_2_phobert_ens3")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument(
        "--min-pos", type=int, default=15, help="số mẫu dương tối thiểu để báo một nhóm"
    )
    args = ap.parse_args()

    runs = load_runs(args.results)
    runs |= add_ensembles(runs)
    if args.run not in runs:
        raise SystemExit(f"Không có run {args.run}. Có: {', '.join(runs)}")
    d = runs[args.run]
    thr = tune_per_label(*arrays(d["val"]))

    meta = pd.read_parquet(args.data, columns=TEXT_COLS)
    test = d["test"].merge(meta, on="article_id", how="left", validate="one_to_one")
    if test["title"].isna().any():
        print(
            f"Cảnh báo: {int(test['title'].isna().sum())} bài test không tìm thấy trong {args.data}"
        )

    errors = top_errors(test, thr, args.top_k)
    # ~85% bài test không có chuyên mục ("" trong data) -> bỏ, chỉ báo các nhóm có nhãn chuyên mục.
    category = test["category_normalized"].replace("", np.nan)
    print(f"Có chuyên mục: {int(category.notna().sum())}/{len(test)} bài test")
    cat = by_group(test, category, thr, args.min_pos)
    length_bin = pd.qcut(
        test["content_words"], 4, labels=["Q1 ngắn", "Q2", "Q3", "Q4 dài"], duplicates="drop"
    )
    length = by_group(
        test, length_bin.astype(str).where(test["content_words"].notna()), thr, args.min_pos
    )
    co = cooccurrence(test, thr)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in errors.items():
        frame.to_csv(
            args.out / f"errors_{name}.csv", index=False, float_format="%.3f", encoding="utf-8-sig"
        )
    cat.to_csv(args.out / "by_category.csv", index=False, float_format="%.4f", encoding="utf-8-sig")
    length.to_csv(
        args.out / "by_length.csv", index=False, float_format="%.4f", encoding="utf-8-sig"
    )
    co.to_csv(args.out / "cooccurrence.csv", float_format="%.3f", encoding="utf-8-sig")

    counts = pd.DataFrame(
        [
            {
                "label": SHORT[n],
                "threshold": t,
                "pos": f.attrs["counts"][2],
                "FP": f.attrs["counts"][0],
                "FN": f.attrs["counts"][1],
            }
            for (n, f), t in zip(errors.items(), thr)
        ]
    )
    parts = [
        f"# Phân tích lỗi – {args.run}\n",
        "## Số lỗi trên test (ngưỡng per_label)\n",
        _md(counts),
        "",
        "## Nhầm lẫn giữa các type (hàng = nhãn thật, cột = % bị dự đoán)\n",
        _md(co.reset_index()),
        "",
        "## F1 theo độ dài nội dung\n",
        _md(length.pivot(index="group", columns="label", values="f1").reset_index()),
        "",
        f"## Chuyên mục kém nhất / tốt nhất theo nhãn (F1, nhóm có ≥{args.min_pos} mẫu dương)\n",
    ]
    if cat.empty:
        parts.append(
            "- Không chuyên mục nào đủ mẫu dương (đa số bài không có category_normalized)."
        )
    for lab, g in cat.groupby("label"):
        worst, best = g.iloc[0], g.iloc[-1]
        parts.append(
            f"- **{lab}**: kém nhất `{worst.group}` F1={worst.f1:.2f} (pos={worst.pos}), "
            f"tốt nhất `{best.group}` F1={best.f1:.2f} (pos={best.pos})"
        )
    (args.out / "error_summary.md").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"Đã ghi vào {args.out}")
    print((args.out / "error_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
