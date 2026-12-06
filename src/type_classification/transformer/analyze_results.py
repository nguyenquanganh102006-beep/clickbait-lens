"""T2.5 + phân tích: đọc probs_*.csv của mọi run (từ zip Kaggle hoặc thư mục đã giải nén).

Chạy trên CPU, chỉ cần numpy + pandas (matplotlib có thì vẽ thêm hình).

    python -m src.type_classification.transformer.analyze_results \
        --results data/output/type_clf/type_clf_results.zip \
        --out data/output/type_clf/analysis

Xuất ra --out:
  thresholds_by_run.csv   T2.5: fixed / global / per_label cho từng run (val + test)
  seed_summary.csv        mean ± std qua các seed của cùng cấu hình (+ ensemble seed)
  per_label_test.csv      P/R/F1/AP từng nhãn trên test, ngưỡng per_label
  by_prompt_version.csv   test tách theo annotation_prompt_version
  bootstrap_vs_base.csv   paired bootstrap Δ test mAP / tuned macro-F1 so với run gốc
  logic_violation.csv     tỉ lệ dự đoán có type khi nhãn detection (gold) = 0
  summary.md              bảng tóm tắt để dán vào báo cáo
  fig_*.png               (nếu có matplotlib)

Ngưỡng luôn học trên validation rồi áp lên test – không chạm nhãn test khi chọn ngưỡng.
"""

from __future__ import annotations

import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.type_classification.labels import TYPE_LABELS
from src.type_classification.metrics import average_precision, multilabel_report
from src.type_classification.transformer.thresholds import compare_strategies

Y_COLS = [f"y_{n}" for n in TYPE_LABELS]
P_COLS = [f"p_{n}" for n in TYPE_LABELS]
SHORT = {
    "curiosity_gap": "cur",
    "exaggeration": "exa",
    "emotional_bait": "emo",
    "question_based": "que",
    "misleading_presentation": "mis",
}
VERSION_SHORT = {"fast": "fast-v1", "v4.1": "v4.1"}
BASELINE = "t2_2_phobert_s42"


# ----------------------------------------------------------------------------- đọc dữ liệu
def _reader(results: Path):
    """Trả về (danh sách run, hàm đọc csv theo run/tên file). Hỗ trợ zip hoặc thư mục."""
    if results.suffix == ".zip":
        zf = zipfile.ZipFile(results)
        names = zf.namelist()
        pat = re.compile(r"(?:^|/)runs/([^/]+)/probs_test\.csv$")
        runs = {m.group(1): n.rsplit("/", 1)[0] for n in names if (m := pat.search(n))}

        def read(run: str, fname: str) -> pd.DataFrame:
            return pd.read_csv(io.BytesIO(zf.read(f"{runs[run]}/{fname}")))

        return sorted(runs), read

    root = results / "runs" if (results / "runs").is_dir() else results
    runs = sorted(p.parent.name for p in root.glob("*/probs_test.csv"))

    def read(run: str, fname: str) -> pd.DataFrame:
        return pd.read_csv(root / run / fname)

    return runs, read


def load_runs(results: Path | list[Path]) -> dict[str, dict[str, pd.DataFrame]]:
    """Đọc một hoặc nhiều nguồn (zip/thư mục). Run trùng tên: nguồn đứng sau ghi đè nguồn trước."""
    sources = [results] if isinstance(results, Path) else list(results)
    out = {}
    for src in sources:
        names, read = _reader(src)
        if not names:
            raise SystemExit(f"Không tìm thấy runs/*/probs_test.csv trong {src}")
        for run in names:
            val, test = read(run, "probs_val.csv"), read(run, "probs_test.csv")
            out[run] = {
                "val": val.sort_values("article_id", ignore_index=True),
                "test": test.sort_values("article_id", ignore_index=True),
            }
    runs = sorted(out)
    # Mọi run phải cùng tập bài để so sánh / bootstrap ghép cặp.
    ref = out[runs[0]]
    for run in runs[1:]:
        for split in ("val", "test"):
            if not out[run][split]["article_id"].equals(ref[split]["article_id"]):
                raise SystemExit(f"{run}/{split}: tập article_id khác {runs[0]}")
    return out


def group_of(run: str) -> str:
    return re.sub(r"_s\d+$", "", run)


def version_of(raw: str) -> str:
    raw = str(raw)
    return next((short for key, short in VERSION_SHORT.items() if key in raw), raw)


def arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return frame[Y_COLS].to_numpy("float64"), frame[P_COLS].to_numpy("float64")


# ----------------------------------------------------------------------------- phân tích
def threshold_table(runs) -> tuple[pd.DataFrame, dict]:
    rows, chosen = [], {}
    for run, d in runs.items():
        yv, pv = arrays(d["val"])
        yt, pt = arrays(d["test"])
        res = compare_strategies(yv, pv, yt, pt)
        chosen[run] = res
        for strat, r in res.items():
            row = {"run": run, "group": group_of(run), "strategy": strat}
            for split in ("val", "test"):
                rep = r[split]
                row |= {
                    f"{split}_mAP": rep["mAP"],
                    f"{split}_macro_f1": rep["macro_f1"],
                    f"{split}_micro_f1": rep["micro_f1"],
                }
            for name, thr in zip(TYPE_LABELS, r["thresholds"]):
                row[f"thr_{SHORT[name]}"] = thr
                row[f"test_f1_{SHORT[name]}"] = r["test"]["per_label"][name]["f1"]
            rows.append(row)
    return pd.DataFrame(rows), chosen


def add_ensembles(runs) -> dict:
    """Trung bình xác suất của các seed cùng cấu hình -> run ảo '<group>_ens'."""
    groups: dict[str, list[str]] = {}
    for run in runs:
        groups.setdefault(group_of(run), []).append(run)
    extra = {}
    for g, members in groups.items():
        if len(members) < 2:
            continue
        ens = {}
        for split in ("val", "test"):
            base = runs[members[0]][split].copy()
            base[P_COLS] = np.mean([runs[m][split][P_COLS].to_numpy() for m in members], axis=0)
            ens[split] = base
        extra[f"{g}_ens{len(members)}"] = ens
    return extra


def seed_summary(table: pd.DataFrame) -> pd.DataFrame:
    metrics = ["val_mAP", "test_mAP", "test_macro_f1", "test_micro_f1"]
    single = table[~table["run"].str.contains("_ens")]
    g = single.groupby(["group", "strategy"])[metrics]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std"))
    out.insert(0, "n_seeds", g.size())
    return out.reset_index()


def per_label_test(runs, chosen) -> pd.DataFrame:
    rows = []
    for run, res in chosen.items():
        for name, s in res["per_label"]["test"]["per_label"].items():
            rows.append(
                {
                    "run": run,
                    "label": name,
                    **{
                        k: s[k]
                        for k in (
                            "ap",
                            "f1",
                            "precision",
                            "recall",
                            "threshold",
                            "support_pos",
                            "n_known",
                        )
                    },
                }
            )
    return pd.DataFrame(rows)


def by_prompt_version(runs, chosen) -> pd.DataFrame:
    rows = []
    for run, d in runs.items():
        test = d["test"]
        thr = chosen[run]["per_label"]["thresholds"]
        versions = test["annotation_prompt_version"].map(version_of)
        for ver in sorted(versions.unique()):
            sub = test[versions == ver]
            y, p = arrays(sub)
            rep = multilabel_report(y, p, thr)
            row = {
                "run": run,
                "version": ver,
                "n": len(sub),
                "mAP": rep["mAP"],
                "macro_f1": rep["macro_f1"],
                "micro_f1": rep["micro_f1"],
            }
            for name, s in rep["per_label"].items():
                row[f"ap_{SHORT[name]}"] = s["ap"]
                row[f"pos_{SHORT[name]}"] = s["support_pos"]
            rows.append(row)
    return pd.DataFrame(rows)


def _map_and_tuned_f1(y, p, thr) -> tuple[float, float]:
    aps, f1s = [], []
    pred = p >= thr
    for j in range(y.shape[1]):
        m = ~np.isnan(y[:, j])
        yt = y[m, j].astype(int)
        if yt.sum():
            aps.append(average_precision(yt, p[m, j]))
        tp = (pred[m, j] & (yt == 1)).sum()
        denom = 2 * tp + (pred[m, j] & (yt == 0)).sum() + (~pred[m, j] & (yt == 1)).sum()
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(aps)), float(np.mean(f1s))


def bootstrap_vs_base(runs, chosen, base: str, n_boot: int, seed: int = 0) -> pd.DataFrame:
    """Paired bootstrap trên test (cùng mẫu bài cho cả hai run). Ngưỡng giữ cố định từ val."""
    if base not in runs:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    n = len(runs[base]["test"])
    idx = rng.integers(0, n, size=(n_boot, n))
    yb, pb = arrays(runs[base]["test"])
    tb = np.asarray(chosen[base]["per_label"]["thresholds"])
    base_stats = np.array([_map_and_tuned_f1(yb[i], pb[i], tb) for i in idx])
    rows = []
    for run in runs:
        if run == base:
            continue
        y, p = arrays(runs[run]["test"])
        t = np.asarray(chosen[run]["per_label"]["thresholds"])
        stats = np.array([_map_and_tuned_f1(y[i], p[i], t) for i in idx]) - base_stats
        for k, metric in enumerate(("mAP", "tuned_macro_f1")):
            d = stats[:, k]
            rows.append(
                {
                    "run": run,
                    "metric": metric,
                    "delta_mean": d.mean(),
                    "ci_low": np.percentile(d, 2.5),
                    "ci_high": np.percentile(d, 97.5),
                    "p_le_0": float((d <= 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def logic_violation(runs, chosen) -> pd.DataFrame:
    """Dùng nhãn detection gold làm proxy: bài không clickbait mà vẫn bị gán ≥1 type."""
    rows = []
    for run, d in runs.items():
        test = d["test"]
        det = test["clickbait_label"].to_numpy("float64")
        known = ~np.isnan(det)
        _, p = arrays(test)
        for strat in ("fixed", "per_label"):
            pred_any = (p >= np.asarray(chosen[run][strat]["thresholds"])).any(axis=1)
            neg = known & (det == 0)
            rows.append(
                {
                    "run": run,
                    "strategy": strat,
                    "violation_rate_all": float((pred_any & neg).sum() / known.sum()),
                    "violation_rate_among_neg": (
                        float(pred_any[neg].mean()) if neg.any() else np.nan
                    ),
                    "n_neg": int(neg.sum()),
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- xuất
def _md(frame: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(out: Path, table, seeds, ver, boot) -> None:
    piv = table.pivot_table(index="run", columns="strategy", values="test_macro_f1")[
        ["fixed", "global", "per_label"]
    ]
    piv.insert(0, "test_mAP", table[table.strategy == "fixed"].set_index("run")["test_mAP"])
    parts = [
        "# Kết quả Type classification (Nhánh 2 – Người 2)\n",
        "## T2.5 – Test macro-F1 theo chiến lược ngưỡng (ngưỡng học trên val)\n",
        _md(piv.sort_values("test_mAP", ascending=False).reset_index()),
        "",
    ]
    multi = seeds[seeds.n_seeds > 1]
    if len(multi):
        parts += ["## Trung bình qua seed\n", _md(multi.round(4)), ""]
    vp = ver.pivot_table(index="run", columns="version", values="mAP")
    parts += ["## Test mAP theo annotation_prompt_version\n", _md(vp.reset_index()), ""]
    if len(boot):
        parts += [f"## Paired bootstrap so với {BASELINE} (95% CI)\n", _md(boot), ""]
    (out / "summary.md").write_text("\n".join(parts), encoding="utf-8")


def make_figures(out: Path, table, ver, per_label) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    single = table[~table["run"].str.contains("_ens")]
    piv = single.pivot_table(index="run", columns="strategy", values="test_macro_f1")[
        ["fixed", "global", "per_label"]
    ].sort_values("per_label")
    ax = piv.plot.barh(figsize=(8, 6), color=["#bbbbbb", "#7fa7d9", "#2b5d9c"])
    ax.set_xlabel("Test macro-F1"), ax.set_title("T2.5 – chiến lược ngưỡng")
    plt.tight_layout(), plt.savefig(out / "fig_thresholds.png", dpi=150), plt.close()
    made.append("fig_thresholds.png")

    ap = per_label[~per_label["run"].str.contains("_ens")].pivot(
        index="run", columns="label", values="ap"
    )[list(TYPE_LABELS)]
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(ap.to_numpy(), cmap="Blues", vmin=0, vmax=0.8)
    ax.set_xticks(range(5), [SHORT[n] for n in TYPE_LABELS]), ax.set_yticks(
        range(len(ap)), ap.index
    )
    for i in range(ap.shape[0]):
        for j in range(5):
            ax.text(j, i, f"{ap.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im), ax.set_title("Test AP theo nhãn")
    plt.tight_layout(), plt.savefig(out / "fig_ap_heatmap.png", dpi=150), plt.close()
    made.append("fig_ap_heatmap.png")

    vp = ver[~ver["run"].str.contains("_ens")].pivot(index="run", columns="version", values="mAP")
    ax = vp.sort_values(vp.columns[0]).plot.barh(figsize=(8, 6))
    ax.set_xlabel("Test mAP"), ax.set_title("Test mAP theo prompt version")
    plt.tight_layout(), plt.savefig(out / "fig_prompt_version.png", dpi=150), plt.close()
    made.append("fig_prompt_version.png")
    return made


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--results",
        type=Path,
        nargs="+",
        default=[Path("data/output/type_clf/type_clf_results.zip")],
        help="một hoặc nhiều zip/thư mục kết quả (vd. zip cũ + zip seed thêm)",
    )
    ap.add_argument("--out", type=Path, default=Path("data/output/type_clf/analysis"))
    ap.add_argument("--n-boot", type=int, default=500, help="0 = bỏ bootstrap")
    args = ap.parse_args()

    runs = load_runs(args.results)
    runs |= add_ensembles(runs)
    print(f"{len(runs)} run (kể cả ensemble): {', '.join(runs)}")

    table, chosen = threshold_table(runs)
    seeds = seed_summary(table)
    per_label = per_label_test(runs, chosen)
    ver = by_prompt_version(runs, chosen)
    logic = logic_violation(runs, chosen)
    boot = bootstrap_vs_base(runs, chosen, BASELINE, args.n_boot) if args.n_boot else pd.DataFrame()

    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("thresholds_by_run", table),
        ("seed_summary", seeds),
        ("per_label_test", per_label),
        ("by_prompt_version", ver),
        ("logic_violation", logic),
        ("bootstrap_vs_base", boot),
    ]:
        if len(frame):
            frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.4f")
    write_summary(args.out, table, seeds, ver, boot)
    figs = make_figures(args.out, table, ver, per_label)
    print(f"Đã ghi vào {args.out}" + ("" if figs else " (không có matplotlib -> bỏ qua hình)"))
    print((args.out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
