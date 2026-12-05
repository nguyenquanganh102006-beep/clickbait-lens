"""Score the NV1 models on the TEST split once (GĐ5/GĐ6 final check on dataset v2.0).

  python scripts/type_nv1_test.py --dataset-root ../data_pr/dataset_v2.0 --cache ../data_pr/nv1_cache_v2

Nothing is refit and nothing is chosen here: every model is the checkpoint saved by
train_type_nv1.py (fit on train only), with the per-label thresholds fit on train OOF. Model choice
and thresholds were frozen on 05/12/2026 before this script read the test split. Test labels are
the same AI (pseudo) labels as train/validation, so these are not gold-label results.

Writes results/<run_id>/test_probs.npy + test_metrics.json per run, and
docs/type_classification/nv1/test.json, test_tables.md, figures/17_test_vs_val.png.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from report_type_nv1 import BLUE, ORANGE, SHORT, dataset_tag, fmt, latest_runs  # noqa: E402
from train_type_nv1 import Split, check_snapshot, load_cache  # noqa: E402
from type_nv1_compare_nv2 import NV2_DIR, NV2_RUNS, git_json  # noqa: E402

from src.common.contracts import TYPES  # noqa: E402
from src.common.dataset import file_sha256, read_csv  # noqa: E402
from src.type_classification.evaluation import (  # noqa: E402
    bootstrap_ci,
    evaluate,
    paired_bootstrap,
)

OUT = ROOT / "docs/type_classification/nv1"


def pv(p):
    return "< 0,001" if p < 0.001 else fmt(p)


def sd(x):
    return fmt(0.0 if abs(x) < 5e-4 else x).replace("-", "−")


NAMES = {
    "t1_0_prior": "Mốc: đoán theo tỉ lệ",
    "t1_0_source_only": "Mốc: chỉ biết tên báo",
    "t1_1_tfidf_title_br": "TF-IDF tiêu đề, BR (baseline)",
    "t1_1_tfidf_title_content_br": "TF-IDF tiêu đề + nội dung, BR",
    "t1_2_tfidf_chains": "Classifier Chains",
    "t1_2_tfidf_label_powerset": "Label Powerset",
    "t1_2_tfidf_ovr_svm": "OvR SVM",
    "t1_3_hand_lr": "33 thủ công + LR",
    "t1_3_hand_catboost": "33 thủ công + CatBoost",
    "t1_4_semantic_lr": "Embedding + LR",
    "t1_4_semantic_hand_catboost": "Embedding + thủ công, CatBoost",
    "t1_5_combined_lr": "Ghép tất cả + LR (plan)",
    "t1_5_stacking": "Stacking (T1.5)",
    "t1_5_stacking_own_label": "Stacking chỉ logit cùng nhãn",
}
PAIRS = [  # same comparisons as Bảng 4 of the report (validation)
    ("t1_5_stacking", "t1_1_tfidf_title_br"),
    ("t1_1_tfidf_title_content_br", "t1_1_tfidf_title_br"),
    ("t1_5_stacking", "t1_5_combined_lr"),
    ("t1_5_combined_lr", "t1_1_tfidf_title_content_br"),
    ("t1_5_stacking", "t1_5_stacking_own_label"),
    ("t1_2_tfidf_chains", "t1_1_tfidf_title_content_br"),
    ("t1_3_hand_catboost", "t1_0_prior"),
]


def predict_test(runs, test):
    """Test probabilities from the saved checkpoints; stacks reuse their bases' test probs."""
    P, TH = {}, {}
    for key in sorted(runs, key=lambda k: "stack" in k):  # bases first
        ck = ROOT / "checkpoints" / runs[key]["dir"].name
        model = joblib.load(ck / "model.joblib")  # our own checkpoints (trusted)
        th = json.loads((ck / "provenance.json").read_text(encoding="utf-8"))["thresholds"]
        TH[key] = [th[t] for t in TYPES]
        if "meta" in model:
            P[key] = model["meta"].predict_proba(np.hstack([P[b] for b in model["bases"]]))
        else:
            P[key] = model["classifier"].predict_proba(model["features"].transform(test.view))
        # the checkpoint must reproduce its own saved validation thresholds' run
        assert np.allclose(
            TH[key],
            [runs[key]["metrics_by_threshold_mode"]["per_label"]["thresholds"][t] for t in TYPES],
        )
    return P, TH


def nv2_test(ref):
    out = {}
    for key in ("t2_2_phobert", "t2_4_focal"):
        label, seeds = NV2_RUNS[key]
        t = [
            git_json(ref, f"{NV2_DIR}/runs_T2/{key}_{s}/metrics.json")["test@tuned"] for s in seeds
        ]
        out[key] = {
            "label": label,
            "n": t[0]["n_rows"],
            "macro_f1": float(np.mean([x["macro_f1"] for x in t])),
            "micro_f1": float(np.mean([x["micro_f1"] for x in t])),
            "hamming": float(np.mean([x["hamming_loss"] for x in t])),
            "exact_match": float(np.mean([x["exact_match"] for x in t])),
            "macro_ap": float(np.mean([x["mAP"] for x in t])),
            "ap": {k: float(np.mean([x["per_label"][k]["ap"] for x in t])) for k in TYPES},
            "f1": {k: float(np.mean([x["per_label"][k]["f1"] for x in t])) for k in TYPES},
            "support": {k: t[0]["per_label"][k]["support_pos"] for k in TYPES},
        }
    return out


def tables(c):
    L = [
        "# NV1 trên tập test (dataset v2.0, nhãn AI)\n",
        f"Chấm một lần {c['n_test']:,} bài test".replace(",", ".")
        + f", mô hình và ngưỡng giữ nguyên như khi chấm validation "
        "(chọn trên OOF của train). Khoảng tin cậy 95%: bootstrap theo nhóm leakage, 1.000 lần.\n",
        "### Bảng T1. 14 cấu hình: validation và test\n",
        "| Mô hình | Macro-F1 val | Macro-F1 test [95% CI] | Micro-F1 test | Hamming test | Exact match test | Macro AUPRC test |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, m in sorted(c["models"].items(), key=lambda kv: -kv[1]["macro_f1"]):
        L.append(
            f"| {NAMES[k]} | {fmt(m['val_macro_f1'])} | {fmt(m['macro_f1'])} "
            f"[{fmt(m['ci95'][0])}; {fmt(m['ci95'][1])}] | {fmt(m['micro_f1'])} | {fmt(m['hamming'])} | "
            f"{fmt(m['exact_match'])} | {fmt(m['macro_auprc'])} |"
        )
    L += [
        "\n### Bảng T2. Stacking từng nhãn trên test\n",
        "| Nhãn | Ngưỡng | Bài dương | Precision | Recall | F1 test | F1 val | AUPRC test |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, t in zip(SHORT, TYPES):
        r = c["best_per_label"][t]
        L.append(
            f"| {s} | {fmt(r['threshold'], 2)} | {r['support']} | {fmt(r['precision'])} | {fmt(r['recall'])} | "
            f"{fmt(r['f1'])} | {fmt(r['val_f1'])} | {fmt(r['auprc'])} |"
        )
    lg = c["logic"]
    L.append(
        f"\nRàng buộc Detection–Type trên test: F1 {fmt(lg['derived_detection_f1'])}; "
        f"{lg['types_on_gold_nonclickbait_rate'] * 100:.1f}% bài không clickbait bị gán Type; "
        f"{lg['no_type_on_gold_clickbait_rate'] * 100:.1f}% bài clickbait không có Type nào.\n".replace(
            ".", ",", 2
        )
    )
    L += [
        "### Bảng T3. Kiểm định bootstrap ghép cặp trên test (theo nhóm, 2.000 lần)\n",
        "| So sánh (A − B) | ΔMacro-F1 test | 95% CI | p (A không tốt hơn) | Chênh điểm val |",
        "|---|---:|---|---:|---:|",
    ]
    for d in c["paired"]:
        L.append(
            f"| {NAMES[d['a']]} − {NAMES[d['b']]} | {sd(d['mean_diff'])} | "
            f"[{sd(d['ci95'][0])}; {sd(d['ci95'][1])}] | {pv(d['p_not_better'])} | {sd(d['val_diff'])} |"
        )
    b, n2 = c["models"]["t1_5_stacking"], c["nv2"]["t2_2_phobert"]
    L += [
        "\n### Bảng T4. So với NV2 trên cùng tập test\n",
        "NV1 chọn ngưỡng trên OOF của train; NV2 chọn ngưỡng trên validation. Cùng file nhãn, cùng split.\n",
        "| Mô hình | Macro-F1 | Micro-F1 | Hamming | Exact match | Macro AP | "
        + " | ".join(f"AP {s}" for s in SHORT)
        + " |",
        "|---|---:|---:|---:|---:|---:|" + "---:|" * 5,
    ]
    L.append(
        f"| NV1 Stacking | {fmt(b['macro_f1'])} | {fmt(b['micro_f1'])} | {fmt(b['hamming'])} | {fmt(b['exact_match'])} | "
        f"{fmt(b['macro_auprc'])} | "
        + " | ".join(fmt(c["best_per_label"][t]["auprc"]) for t in TYPES)
        + " |"
    )
    for g in c["nv2"].values():
        L.append(
            f"| NV2 {g['label']} | {fmt(g['macro_f1'])} | {fmt(g['micro_f1'])} | {fmt(g['hamming'])} | "
            f"{fmt(g['exact_match'])} | {fmt(g['macro_ap'])} | "
            + " | ".join(fmt(g["ap"][t]) for t in TYPES)
            + " |"
        )
    L.append(
        f"\nChênh Macro AP (NV2 PhoBERT 3 seed − NV1 Stacking) trên test: {fmt(n2['macro_ap'] - b['macro_auprc'])}."
    )
    return "\n".join(L) + "\n"


def figure(c, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = sorted(c["models"], key=lambda k: c["models"][k]["macro_f1"])
    y = np.arange(len(ks))
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=150)
    for i, k in enumerate(ks):
        m = c["models"][k]
        ax.plot([m["val_macro_f1"], m["macro_f1"]], [i, i], color="#c3c2bd", lw=2, zorder=1)
        ax.plot([m["ci95"][0], m["ci95"][1]], [i - 0.22, i - 0.22], color=BLUE[6], lw=1)
    ax.scatter(
        [c["models"][k]["val_macro_f1"] for k in ks],
        y,
        s=36,
        color=ORANGE,
        label="validation",
        zorder=2,
    )
    ax.scatter(
        [c["models"][k]["macro_f1"] for k in ks],
        y,
        s=36,
        color=BLUE[6],
        label="test (vạch: 95% CI)",
        zorder=3,
    )
    ax.set_yticks(y, [NAMES[k] for k in ks], fontsize=8)
    ax.set_xlabel("Macro-F1")
    ax.set_title("NV1 trên validation và test (dataset v2.0, nhãn AI)", fontsize=10)
    ax.grid(axis="x", color="#e4e3df")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--nv2-ref", default="origin/feat/Type_Classification/Ngoc_Nam")
    args = ap.parse_args()
    root = Path(args.dataset_root)
    meta = check_snapshot(root)
    pub = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["protected_sha256"]
    if file_sha256(root / "splits/test.csv") != pub["splits/test.csv"]:
        raise ValueError("Snapshot differs from its manifest: splits/test.csv")
    cache = load_cache(args.cache)
    if cache["meta"]["data_csv_sha256"] != meta["local_data_csv_sha256"]:
        raise ValueError("Feature cache was built from another data.csv")
    groups = {
        r["article_id"]: r["leakage_group_id"] for r in read_csv(root / "split_assignments.csv")
    }
    test = Split(root, "test", cache, groups, allow_pseudo_test=True)  # AI labels, see docstring
    runs = latest_runs(dataset_tag(root))
    assert len(runs) == 14, sorted(runs)
    P, TH = predict_test(runs, test)

    models = {}
    for k in runs:
        r = evaluate(P[k], test.Y, TH[k], test.detection)
        r["macro_f1_ci95"] = bootstrap_ci(P[k], test.Y, TH[k], test.groups)
        d = runs[k]["dir"]
        np.save(d / "test_probs.npy", P[k])
        (d / "test_metrics.json").write_text(
            json.dumps(
                {
                    "run_id": d.name,
                    "experiment_key": k,
                    "split": "test",
                    "n": len(test.ids),
                    "label_origin": "pseudo",
                    "threshold_fit_on": "train_oof",
                    "metrics": r,
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        models[k] = {
            "val_macro_f1": runs[k]["metrics_by_threshold_mode"]["per_label"]["macro_f1"],
            "macro_f1": r["macro_f1"],
            "ci95": r["macro_f1_ci95"],
            "micro_f1": r["micro_f1"],
            "hamming": r["hamming_loss"],
            "exact_match": r["subset_accuracy"],
            "macro_auprc": r["macro_auprc"],
            "_r": r,
        }
    rb = models["t1_5_stacking"].pop("_r")
    rv = runs["t1_5_stacking"]["metrics_by_threshold_mode"]["per_label"]
    best_per_label = {
        t: {
            "threshold": rb["thresholds"][t],
            "support": rb["per_label"][t]["per_class"]["1"]["support"],
            "precision": rb["per_label"][t]["per_class"]["1"]["precision"],
            "recall": rb["per_label"][t]["per_class"]["1"]["recall"],
            "f1": rb["per_label"][t]["per_class"]["1"]["f1"],
            "val_f1": rv["per_label"][t]["per_class"]["1"]["f1"],
            "accuracy": rb["per_label"][t]["accuracy"],
            "auprc": rb["per_label_auprc"][t],
        }
        for t in TYPES
    }
    for m in models.values():
        m.pop("_r", None)
    paired = []
    for a, b in PAIRS:
        d = paired_bootstrap(P[a], TH[a], P[b], TH[b], test.Y, test.groups)
        d["val_diff"] = models[a]["val_macro_f1"] - models[b]["val_macro_f1"]
        paired.append({"a": a, "b": b, **d})
    c = {
        "dataset": {
            k: meta[k] for k in ("dataset_version", "local_data_csv_sha256", "label_origin")
        },
        "test_csv_sha256": pub["splits/test.csv"],
        "n_test": len(test.ids),
        "label_rate_test": dict(zip(TYPES, map(float, test.Y.mean(0)))),
        "models": models,
        "best_per_label": best_per_label,
        "logic": rb["logic"],
        "paired": paired,
        "nv2_ref": args.nv2_ref,
        "nv2": nv2_test(args.nv2_ref),
    }
    (OUT / "test.json").write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "test_tables.md").write_text(tables(c), encoding="utf-8")
    figure(c, OUT / "figures/17_test_vs_val.png")
    s = models["t1_5_stacking"]
    print(
        f"TEST n={len(test.ids)} stacking macroF1={s['macro_f1']:.4f} {s['ci95']} (val {s['val_macro_f1']:.4f})"
    )


if __name__ == "__main__":
    main()
