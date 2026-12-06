"""GĐ6 - evaluation and analysis of the NV1 models (run after train/report/insights scripts).

  python scripts/type_nv1_gd6.py --dataset-root ../data_pr/dataset_v2.0 --cache ../data_pr/nv1_cache_v2

1. Precision / Recall / F1 / accuracy per label and per model (validation, thresholds fit on
   train out-of-fold predictions).
2. Cross-domain: leave-one-category-out on `category_normalized` with the transparent linear model
   (same protocol as leave-one-source-out in type_nv1_insights.py).
3. Explainability: SHAP values (CatBoost built-in, exact TreeSHAP) of the 33-feature CatBoost model
   on validation: mean |SHAP| per feature and label, direction (Spearman of feature value vs SHAP)
   and the largest contributions for the most confident true positive of each label.
4. Error analysis: errors of the best model grouped by the annotation pipeline of the gold label
   (`annotation_quality_mode`); the pipeline is never a model feature, only used to read errors.
Writes nv1/gd6.json and nv1/gd6_tables.md (article ids only, no titles) and figures 13-15.
The test split is never read.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse, stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.common.contracts import TYPES  # noqa: E402
from src.common.dataset import read_csv  # noqa: E402
from report_type_nv1 import dataset_tag, latest_runs  # noqa: E402
from train_type_nv1 import Split, load_cache  # noqa: E402
from type_nv1_insights import LINEAR_KEY, SHORT, _plt, dumbbell, loso  # noqa: E402

OUT = ROOT / "docs/type_classification/nv1"
SHAP_KEY = "t1_3_hand_catboost"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PRF = ["#9ec5f4", "#3987e5", "#104281"]


def fmt(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


def precision_recall(runs, main_keys, best):
    models = {}
    for k in main_keys:
        r = runs[k]["metrics_by_threshold_mode"]["per_label"]
        pos = {t: r["per_label"][t]["per_class"]["1"] for t in TYPES}
        models[k] = {
            "macro_precision": float(np.mean([pos[t]["precision"] for t in TYPES])),
            "macro_recall": float(np.mean([pos[t]["recall"] for t in TYPES])),
            "macro_f1": r["macro_f1"],
            "micro_f1": r["micro_f1"],
            "subset_accuracy": r["subset_accuracy"],
            "hamming_loss": r["hamming_loss"],
        }
    r = runs[best]["metrics_by_threshold_mode"]["per_label"]
    per_label = {
        t: {
            "threshold": r["thresholds"][t],
            "support": r["per_label"][t]["per_class"]["1"]["support"],
            "precision": r["per_label"][t]["per_class"]["1"]["precision"],
            "recall": r["per_label"][t]["per_class"]["1"]["recall"],
            "f1": r["per_label"][t]["per_class"]["1"]["f1"],
            "accuracy": r["per_label"][t]["accuracy"],
            "auprc": r["per_label_auprc"][t],
        }
        for t in TYPES
    }
    return {"models": models, "best": best, "best_per_label": per_label}


def shap_analysis(run, val, top=10):
    import joblib
    from catboost import Pool

    model = joblib.load(ROOT / "checkpoints" / run["run_id"] / "model.joblib")  # own artifact
    feats, clf = model["features"], model["classifier"]
    X = feats.transform(val.view)
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    names = feats.names()
    P = clf.predict_proba(X)
    th = run["metrics_by_threshold_mode"]["per_label"]["thresholds"]
    out = {}
    for k, t in enumerate(TYPES):
        S = clf.models[k].get_feature_importance(Pool(X), type="ShapValues")[:, :-1]
        assert S.shape == X.shape
        mean_abs = np.abs(S).mean(0)
        order = np.argsort(mean_abs)[::-1][:top]
        feats_out = []
        for j in order:
            rho = stats.spearmanr(X[:, j], S[:, j]).statistic if X[:, j].std() > 0 else 0.0
            feats_out.append(
                {"feature": names[j], "mean_abs_shap": float(mean_abs[j]), "direction": float(rho)}
            )
        tp = np.where((P[:, k] >= th[t]) & (val.Y[:, k] == 1))[0]
        i = int(tp[np.argmax(P[tp, k])]) if len(tp) else int(np.argmax(P[:, k]))
        local = np.argsort(np.abs(S[i]))[::-1][:5]
        out[t] = {
            "global": feats_out,
            "all_mean_abs_shap": dict(zip(names, map(float, mean_abs))),
            "example": {
                "article_id": val.ids[i],
                "probability": float(P[i, k]),
                "contributions": [
                    {"feature": names[j], "value": float(X[i, j]), "shap": float(S[i, j])}
                    for j in local
                ],
            },
        }
    return out


def errors_by_pipeline(run, val, dataset_root, min_n=100):
    """Gold vs predicted positive rate, FP/FN counts and macro-F1 of the best model per pipeline."""
    mode = {
        r["article_id"]: r.get("annotation_quality_mode") or "unknown"
        for r in read_csv(Path(dataset_root) / "data.csv")
        if r["split"] == "validation"
    }
    gold_of = dict(zip(val.ids, val.Y.astype(int).tolist()))
    by = {}
    path = ROOT / "results" / run["run_id"] / "predictions.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        o = p["outputs"]["types"]
        g = by.setdefault(mode[p["article_id"]], ([], []))
        g[0].append(gold_of[p["article_id"]])
        g[1].append([o[t]["label"] for t in TYPES])
    out = {}
    for m, (gold, pred) in sorted(by.items(), key=lambda x: -len(x[1][0])):
        G, P = np.array(gold), np.array(pred)
        if len(G) < min_n:
            continue
        out[m] = {
            "n": len(G),
            "gold_rate": float(G.mean()),
            "pred_rate": float(P.mean()),
            "false_positives": int(((P == 1) & (G == 0)).sum()),
            "false_negatives": int(((P == 0) & (G == 1)).sum()),
            "macro_f1": float(f1_score(G, P, average="macro", zero_division=0)),
        }
    return out


def tables(g6, runs):
    L = []
    w = L.append
    w("### Bảng G1. Precision / Recall / F1 (macro) và accuracy theo mô hình (validation)\n")
    w("| Mô hình | Macro-P | Macro-R | Macro-F1 | Micro-F1 | Subset accuracy | Hamming ↓ |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    order = sorted(g6["pr"]["models"], key=lambda k: (runs[k]["experiment"], k))
    for k in order:
        m = g6["pr"]["models"][k]
        w(
            f"| `{k}` | {fmt(m['macro_precision'])} | {fmt(m['macro_recall'])} | "
            f"{fmt(m['macro_f1'])} | {fmt(m['micro_f1'])} | {fmt(m['subset_accuracy'])} | "
            f"{fmt(m['hamming_loss'])} |"
        )
    w(f"\n### Bảng G2. Từng nhãn của mô hình tốt nhất (`{g6['pr']['best']}`)\n")
    w("| Nhãn | Ngưỡng | Số bài dương | Precision | Recall | F1 | Accuracy | AUPRC |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|")
    for t, s in zip(TYPES, SHORT):
        m = g6["pr"]["best_per_label"][t]
        w(
            f"| {s} | {fmt(m['threshold'], 2)} | {m['support']} | {fmt(m['precision'])} | "
            f"{fmt(m['recall'])} | {fmt(m['f1'])} | {fmt(m['accuracy'])} | {fmt(m['auprc'])} |"
        )
    w(
        "\n### Bảng G3. Leave-one-category-out (`category_normalized`, TF-IDF tiêu đề + nội dung + BR)\n"
    )
    w(
        "| Chuyên mục | Bài train bị bỏ | Bài val | AUPRC trong phân phối | AUPRC bỏ chuyên mục | Δ |"
    )
    w("|---|---:|---:|---:|---:|---:|")
    lo = g6["leave_one_category_out"]
    for c in sorted(lo, key=lambda c: lo[c]["loso_macro_auprc"] - lo[c]["in_dist_macro_auprc"]):
        m = lo[c]
        d = m["loso_macro_auprc"] - m["in_dist_macro_auprc"]
        w(
            f"| {c} | {m['n_train_removed']} | {m['n_val']} | {fmt(m['in_dist_macro_auprc'])} | "
            f"{fmt(m['loso_macro_auprc'])} | {fmt(d)} |"
        )
    w(f"\n### Bảng G4. SHAP – 5 đặc trưng quan trọng nhất mỗi nhãn (`{SHAP_KEY}`, validation)\n")
    w("| Nhãn | Đặc trưng (mean \\|SHAP\\|, chiều tác động) |")
    w("|---|---|")
    for t, s in zip(TYPES, SHORT):
        cells = [
            f"`{f['feature']}` {fmt(f['mean_abs_shap'], 2)} {'↑' if f['direction'] > 0 else '↓'}"
            for f in g6["shap"][t]["global"][:5]
        ]
        w(f"| {s} | " + "; ".join(cells) + " |")
    w("\n↑: giá trị đặc trưng càng lớn càng đẩy xác suất nhãn lên (Spearman giá trị–SHAP > 0).")
    w("\n### Bảng G5. Giải thích một bài cụ thể: bài dương đúng tự tin nhất của mỗi nhãn\n")
    w("| Nhãn | Bài | Xác suất | Đóng góp lớn nhất (giá trị đặc trưng → SHAP log-odds) |")
    w("|---|---|---:|---|")
    for t, s in zip(TYPES, SHORT):
        e = g6["shap"][t]["example"]
        cells = [
            f"`{c['feature']}`={fmt(c['value'], 2)} → {c['shap']:+.2f}".replace(".", ",")
            for c in e["contributions"][:4]
        ]
        w(f"| {s} | `{e['article_id']}` | {fmt(e['probability'], 2)} | " + "; ".join(cells) + " |")
    w(f"\n### Bảng G6. Lỗi của `{g6['pr']['best']}` theo pipeline gán nhãn gold (validation)\n")
    w("| Pipeline | Bài | Tỉ lệ dương gold | Tỉ lệ dương dự đoán | FP | FN | Macro-F1 |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for m, e in g6["errors_by_pipeline"].items():
        w(
            f"| `{m}` | {e['n']} | {fmt(e['gold_rate'])} | {fmt(e['pred_rate'])} | "
            f"{e['false_positives']} | {e['false_negatives']} | {fmt(e['macro_f1'])} |"
        )
    return "\n".join(L) + "\n"


def figures(g6, fig_dir):
    dumbbell(
        g6["leave_one_category_out"],
        "chuyên mục",
        "Leave-one-category-out: mô hình có phụ thuộc chuyên mục?",
        fig_dir / "13_leave_one_category_out.png",
    )
    plt = _plt()
    # 14. SHAP heatmap: features most important for any label x 5 labels
    allv = {t: g6["shap"][t]["all_mean_abs_shap"] for t in TYPES}
    feats = sorted(allv[TYPES[0]], key=lambda f: -max(allv[t][f] for t in TYPES))[:14]
    M = np.array([[allv[t][f] for t in TYPES] for f in feats])
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(feats) + 1.4))
    vmax = min(M.max(), 0.5)  # one dominant cell (e.g. "?" for Question) would wash out the rest
    ax.imshow(M, cmap="Blues", aspect="auto", vmin=0, vmax=vmax)
    for i in range(len(feats)):
        for j in range(5):
            ax.text(
                j,
                i,
                fmt(M[i, j], 2),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if M[i, j] > vmax * 0.55 else INK,
            )
    ax.set_xticks(range(5), SHORT, fontsize=9)
    ax.set_yticks(range(len(feats)), feats, fontsize=8)
    ax.set_title(
        f"SHAP: mean |SHAP| (log-odds), {len(feats)}/33 đặc trưng thủ công quan trọng nhất\n"
        f"CatBoost, validation; thang màu cắt ở {fmt(vmax, 1)}",
        loc="left",
        color=INK,
        fontsize=10,
    )
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "14_shap.png", dpi=150)
    plt.close(fig)
    # 15. precision / recall / F1 per label of the best model
    b = g6["pr"]["best_per_label"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(5)
    for i, (key, lab) in enumerate(
        [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    ):
        v = [b[t][key] for t in TYPES]
        ax.bar(x + (i - 1) * 0.26, v, 0.24, color=PRF[i], label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi + (i - 1) * 0.26, vi + 0.01, fmt(vi, 2), ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, SHORT)
    ax.set_ylim(0, 1)
    ax.set_title(f"Precision / Recall / F1 từng nhãn – {g6['pr']['best']}", loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(fig_dir / "15_precision_recall.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--cache", required=True)
    args = ap.parse_args()
    runs = latest_runs(dataset_tag(args.dataset_root))
    main_keys = [k for k, m in runs.items() if not m.get("diagnostic")]
    best = json.loads((OUT / "results.json").read_text(encoding="utf-8"))["best_overall"]
    cache = load_cache(args.cache)
    groups = {
        r["article_id"]: r["leakage_group_id"]
        for r in read_csv(Path(args.dataset_root) / "split_assignments.csv")
    }
    train = Split(args.dataset_root, "train", cache, groups)
    val = Split(args.dataset_root, "validation", cache, groups)
    g6 = {
        "pr": precision_recall(runs, main_keys, best),
        "shap": shap_analysis(runs[SHAP_KEY], val),
        "category_coverage": {
            "train": float(np.mean([c != "" for c in train.category])),
            "validation": float(np.mean([c != "" for c in val.category])),
        },
        "errors_by_pipeline": errors_by_pipeline(runs[best], val, args.dataset_root),
        "leave_one_category_out": loso(
            train, val, runs[LINEAR_KEY], cache["hand_names"], attr="category"
        ),
    }
    (OUT / "gd6.json").write_text(json.dumps(g6, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "gd6_tables.md").write_text(tables(g6, runs), encoding="utf-8")
    figures(g6, OUT / "figures")
    print(json.dumps(g6["category_coverage"]))


if __name__ == "__main__":
    main()
