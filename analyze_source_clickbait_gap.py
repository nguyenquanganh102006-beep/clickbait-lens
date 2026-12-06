"""Standalone analyzer explaining why clickbait rates differ between mainstream and entertainment/lifestyle news outlets.

Zero dependencies on src/consistency or trained models; uses only Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

MAINSTREAM_SOURCES = {
    "baochinhphu.vn",
    "nhandan.vn",
    "qdnd.vn",
    "vov.vn",
    "vnexpress.net",
    "tuoitre.vn",
    "thanhnien.vn",
    "dantri.com.vn",
    "vietnamnet.vn",
    "tienphong.vn",
    "vietnamplus.vn",
    "baotintuc.vn",
}

ENTERTAINMENT_SOURCES = {
    "kenh14.vn",
    "eva.vn",
    "afamily.vn",
    "soha.vn",
    "saostar.vn",
    "tiin.vn",
    "yan.vn",
    "znews.vn",
    "docnhanh.vn",
}

CURIOSITY_PATTERNS = [
    r"\bsự thật\b",
    r"\bhé lộ\b",
    r"\btiết lộ\b",
    r"\bkhông ngờ\b",
    r"\bngỡ ngàng\b",
    r"\bbật ngửa\b",
    r"\bgây sốc\b",
    r"\bchấn động\b",
    r"\bcái kết\b",
    r"\bcận cảnh\b",
    r"\bnhư thế nào\b",
    r"\bra sao\b",
    r"\blà ai\b",
    r"\bvì sao\b",
    r"\btại sao\b",
    r"\bchoáng\b",
    r"\bsửng sốt\b",
    r"\bkhó tin\b",
    r"\bđắng lòng\b",
]

PRONOUN_HOOK_PATTERNS = [
    r"\bcô gái\b",
    r"\bchàng trai\b",
    r"\bngười đàn ông\b",
    r"\bngười phụ nữ\b",
    r"\bnữ diễn viên\b",
    r"\bnam ca sĩ\b",
    r"\bmỹ nhân\b",
    r"\bhot girl\b",
    r"\bđại gia\b",
]

HARD_NEWS_CATS = {
    "chính trị",
    "kinh tế",
    "kinh doanh",
    "thời sự",
    "pháp luật",
    "thế giới",
    "quốc phòng",
    "xã hội",
    "giáo dục",
}

SOFT_NEWS_CATS = {
    "giải trí",
    "star",
    "sao",
    "showbiz",
    "đời sống",
    "yêu",
    "tâm sự",
    "tâm sự - gia đình",
    "eva tám",
    "làm đẹp",
    "thời trang",
    "hậu trường",
    "musik",
    "cine",
}


def _norm_source(src: str) -> str:
    s = (src or "").strip().lower()
    s = re.sub(r"^https?://(www\.)?", "", s)
    return s.split("/")[0]


def _parse_clickbait(row: dict[str, str], col: str | None) -> int | None:
    candidates = [col] if col else [
        "clickbait",
        "is_clickbait",
        "clickbait_label",
        "detection_label",
        "label",
    ]
    for c in candidates:
        if not c or c not in row:
            continue
        val = (row[c] or "").strip().lower()
        if not val or val in {"none", "null", "nan", "-1"}:
            continue
        if val in {"1", "true", "yes", "clickbait"}:
            return 1
        if val in {"0", "false", "no", "non-clickbait", "non_clickbait", "clean"}:
            return 0
    return None


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _chi2_2x2(a: int, b: int, c: int, d: int) -> dict[str, float]:
    """2x2 chi-squared test (row1=[a,b], row2=[c,d]) with Cramér's V and Odds Ratio."""
    n = a + b + c + d
    if n == 0 or (a + b) == 0 or (c + d) == 0 or (a + c) == 0 or (b + d) == 0:
        return {"chi2": 0.0, "p_value": 1.0, "cramers_v": 0.0, "odds_ratio": 1.0}
    num = n * ((a * d - b * c) ** 2)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    chi2 = num / den
    # Exact p-value for df=1: P(Chi2_1 >= x) = erfc(sqrt(x / 2))
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    cramers_v = math.sqrt(chi2 / n)
    odds_ratio = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    return {
        "chi2": round(chi2, 4),
        "p_value": p_val,
        "cramers_v": round(cramers_v, 4),
        "odds_ratio": round(odds_ratio, 4),
    }


def _title_signals(title: str) -> dict[str, float]:
    t = (title or "").strip()
    tl = t.lower()
    words = t.split()
    has_q = 1.0 if "?" in t else 0.0
    has_excl = 1.0 if "!" in t else 0.0
    has_ellipsis = 1.0 if ("..." in t or "…" in t) else 0.0
    has_quote = 1.0 if ('"' in t or "“" in t or "'" in t) else 0.0
    has_curiosity = 1.0 if any(re.search(p, tl) for p in CURIOSITY_PATTERNS) else 0.0
    has_pronoun_hook = 1.0 if any(re.search(p, tl) for p in PRONOUN_HOOK_PATTERNS) else 0.0
    return {
        "word_count": float(len(words)),
        "char_count": float(len(t)),
        "has_question": has_q,
        "has_exclamation": has_excl,
        "has_ellipsis": has_ellipsis,
        "has_quote": has_quote,
        "has_curiosity_phrase": has_curiosity,
        "has_pronoun_hook": has_pronoun_hook,
    }


def _summarize_group(rows: list[dict]) -> dict:
    n = len(rows)
    cb = sum(r["clickbait"] for r in rows)
    ci_lo, ci_hi = _wilson_ci(cb, n)
    sig_keys = [
        "word_count",
        "char_count",
        "has_question",
        "has_exclamation",
        "has_ellipsis",
        "has_quote",
        "has_curiosity_phrase",
        "has_pronoun_hook",
    ]
    sig_means = {
        k: round(sum(r["signals"][k] for r in rows) / max(n, 1), 4) for k in sig_keys
    }
    hard_n = sum(1 for r in rows if r["cat_bucket"] == "hard_news")
    soft_n = sum(1 for r in rows if r["cat_bucket"] == "soft_news")
    return {
        "n": n,
        "clickbait_count": cb,
        "non_clickbait_count": n - cb,
        "clickbait_rate": round(cb / max(n, 1), 4),
        "ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "hard_news_share": round(hard_n / max(n, 1), 4),
        "soft_news_share": round(soft_n / max(n, 1), 4),
        "title_signals": sig_means,
    }


def analyze(
    data_csv: Path,
    out_dir: Path,
    label_col: str | None = None,
    split_csv: Path | None = None,
) -> dict:
    allowed_ids: set[str] | None = None
    if split_csv is not None:
        with split_csv.open("r", encoding="utf-8-sig", newline="") as f:
            allowed_ids = {r["article_id"] for r in csv.DictReader(f) if r.get("article_id")}

    grouped: dict[str, list[dict]] = {"mainstream": [], "entertainment": []}
    by_source: dict[str, list[dict]] = defaultdict(list)
    by_cat_group: dict[str, dict[str, list[int]]] = defaultdict(lambda: {"mainstream": [], "entertainment": []})
    unrecognized_sources: Counter[str] = Counter()

    with data_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            aid = row.get("article_id") or row.get("id") or ""
            if allowed_ids is not None and aid not in allowed_ids:
                continue
            y = _parse_clickbait(row, label_col)
            if y is None:
                continue
            src = _norm_source(row.get("source", ""))
            if src in MAINSTREAM_SOURCES:
                grp = "mainstream"
            elif src in ENTERTAINMENT_SOURCES:
                grp = "entertainment"
            else:
                unrecognized_sources[src or "unknown"] += 1
                continue

            cat_raw = (row.get("category_normalized") or row.get("category") or "unknown").strip()
            cat_l = cat_raw.lower()
            if cat_l in HARD_NEWS_CATS:
                cat_bucket = "hard_news"
            elif cat_l in SOFT_NEWS_CATS:
                cat_bucket = "soft_news"
            else:
                cat_bucket = "other"

            item = {
                "article_id": aid,
                "source": src,
                "category": cat_raw,
                "cat_bucket": cat_bucket,
                "title": row.get("title", ""),
                "clickbait": y,
                "signals": _title_signals(row.get("title", "")),
            }
            grouped[grp].append(item)
            by_source[src].append(item)
            by_cat_group[cat_raw][grp].append(y)

    main_stats = _summarize_group(grouped["mainstream"])
    ent_stats = _summarize_group(grouped["entertainment"])

    # Chi-squared test: Entertainment vs Mainstream
    stat_test = _chi2_2x2(
        ent_stats["clickbait_count"],
        ent_stats["non_clickbait_count"],
        main_stats["clickbait_count"],
        main_stats["non_clickbait_count"],
    )

    # Shared categories comparison (at least 15 samples in each group)
    shared_cats = []
    for cat, buckets in by_cat_group.items():
        m_vals, e_vals = buckets["mainstream"], buckets["entertainment"]
        if len(m_vals) >= 15 and len(e_vals) >= 15:
            m_rate = sum(m_vals) / len(m_vals)
            e_rate = sum(e_vals) / len(e_vals)
            shared_cats.append(
                {
                    "category": cat,
                    "mainstream_n": len(m_vals),
                    "mainstream_cb_rate": round(m_rate, 4),
                    "entertainment_n": len(e_vals),
                    "entertainment_cb_rate": round(e_rate, 4),
                    "gap_pp": round((e_rate - m_rate) * 100.0, 2),
                }
            )
    shared_cats.sort(key=lambda x: x["gap_pp"], reverse=True)

    # Per-source breakdown
    source_rows = []
    for src, items in sorted(by_source.items(), key=lambda kv: sum(x["clickbait"] for x in kv[1]) / max(len(kv[1]), 1), reverse=True):
        n = len(items)
        cb = sum(x["clickbait"] for x in items)
        source_rows.append(
            {
                "source": src,
                "group": "mainstream" if src in MAINSTREAM_SOURCES else "entertainment",
                "n": n,
                "clickbait_rate": round(cb / max(n, 1), 4),
                "curiosity_phrase_rate": round(sum(x["signals"]["has_curiosity_phrase"] for x in items) / max(n, 1), 4),
                "avg_title_words": round(sum(x["signals"]["word_count"] for x in items) / max(n, 1), 2),
            }
        )

    # Human-readable reasons synthesized from data
    reasons = [
        (
            f"1. Chênh lệch có ý nghĩa thống kê rất cao: Báo giải trí–đời sống có tỷ lệ clickbait "
            f"{ent_stats['clickbait_rate']*100:.2f}% so với {main_stats['clickbait_rate']*100:.2f}% "
            f"ở báo chính thống (Odds Ratio = {stat_test['odds_ratio']:.2f}x, "
            f"Chi2 = {stat_test['chi2']:.2f}, p = {stat_test['p_value']:.2e})."
        ),
        (
            f"2. Khác biệt phong cách đặt tiêu đề: Tiêu đề báo giải trí dài trung bình "
            f"{ent_stats['title_signals']['word_count']:.1f} từ (so với {main_stats['title_signals']['word_count']:.1f} từ ở báo chính thống), "
            f"dùng cụm từ gợi tò mò/phóng đại cao hơn ({ent_stats['title_signals']['has_curiosity_phrase']*100:.1f}% vs {main_stats['title_signals']['has_curiosity_phrase']*100:.1f}%) "
            f"và câu hỏi/cảm thán nhiều hơn ({ent_stats['title_signals']['has_question']*100:.1f}% vs {main_stats['title_signals']['has_question']*100:.1f}%)."
        ),
        (
            f"3. Cơ cấu chuyên mục khác biệt: Báo giải trí tập trung {ent_stats['soft_news_share']*100:.1f}% vào nhóm tin mềm "
            f"(Giải trí/Đời sống/Tâm sự), trong khi báo chính thống dành {main_stats['hard_news_share']*100:.1f}% cho tin cứng "
            f"(Chính trị/Kinh tế/Thời sự/Pháp luật) vốn đòi hỏi chuẩn mực thông tin trực diện."
        ),
    ]
    if shared_cats:
        top_c = shared_cats[0]
        reasons.append(
            f"4. Ngay trong cùng chuyên mục (ví dụ '{top_c['category']}'), tỷ lệ clickbait ở báo giải trí vẫn cao hơn "
            f"{top_c['gap_pp']:+.2f} điểm % ({top_c['entertainment_cb_rate']*100:.1f}% vs {top_c['mainstream_cb_rate']*100:.1f}%), "
            f"cho thấy nguyên nhân cốt lõi nằm ở phong cách biên tập tòa soạn."
        )

    summary = {
        "mainstream": main_stats,
        "entertainment": ent_stats,
        "statistical_test": stat_test,
        "shared_categories": shared_cats[:15],
        "per_source": source_rows,
        "unrecognized_sources": dict(unrecognized_sources),
        "reasons": reasons,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "source_gap_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Phân tích Nguyên nhân Chênh lệch Tỷ lệ Clickbait giữa Báo Chính thống và Báo Giải trí – Đời sống",
        "",
        "## Tóm tắt lý do chính",
        "",
        *[f"- {r}" for r in reasons],
        "",
        "## So sánh đặc trưng tiêu đề & cơ cấu chuyên mục",
        "",
        "| Chỉ số | Báo Chính thống | Báo Giải trí – Đời sống |",
        "|---|---:|---:|",
        f"| Số bài viết (`n`) | {main_stats['n']} | {ent_stats['n']} |",
        f"| Tỷ lệ Clickbait | {main_stats['clickbait_rate']*100:.2f}% | {ent_stats['clickbait_rate']*100:.2f}% |",
        f"| Độ dài tiêu đề TB (từ) | {main_stats['title_signals']['word_count']:.2f} | {ent_stats['title_signals']['word_count']:.2f} |",
        f"| Cụm từ gợi tò mò / phóng đại | {main_stats['title_signals']['has_curiosity_phrase']*100:.2f}% | {ent_stats['title_signals']['has_curiosity_phrase']*100:.2f}% |",
        f"| Đại từ phiếm chỉ ('cô gái', 'mỹ nhân'...) | {main_stats['title_signals']['has_pronoun_hook']*100:.2f}% | {ent_stats['title_signals']['has_pronoun_hook']*100:.2f}% |",
        f"| Dấu hỏi (`?`) | {main_stats['title_signals']['has_question']*100:.2f}% | {ent_stats['title_signals']['has_question']*100:.2f}% |",
        f"| Tỷ trọng tin cứng (Chính trị/KT/PL...) | {main_stats['hard_news_share']*100:.2f}% | {ent_stats['hard_news_share']*100:.2f}% |",
        f"| Tỷ trọng tin mềm (Giải trí/Đời sống...) | {main_stats['soft_news_share']*100:.2f}% | {ent_stats['soft_news_share']*100:.2f}% |",
        "",
    ]
    (out_dir / "source_gap_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone analyzer for clickbait rate gap by news source group.")
    parser.add_argument("--data-csv", required=True, help="Path to data.csv containing source, title, category, clickbait label.")
    parser.add_argument("--split-csv", default=None, help="Optional split CSV (train.csv / validation.csv / test.csv) to filter article_id.")
    parser.add_argument("--label-col", default=None, help="Optional explicit clickbait label column name.")
    parser.add_argument("--out-dir", default="results/source_gap_analysis", help="Output directory for JSON and Markdown report.")
    args = parser.parse_args()

    summary = analyze(
        data_csv=Path(args.data_csv),
        out_dir=Path(args.out_dir),
        label_col=args.label_col,
        split_csv=Path(args.split_csv) if args.split_csv else None,
    )
    print("\n".join(summary["reasons"]))
    print(f"\nSaved report to: {Path(args.out_dir).resolve()}")


if __name__ == "__main__":
    main()