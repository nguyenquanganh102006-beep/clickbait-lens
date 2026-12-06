"""Compare NV1 (classical ML, this branch) with NV2 (Transformer, Trần Ngọc Nam) on dataset v2.0.

  python scripts/type_nv1_compare_nv2.py --dataset-root ../data_pr/dataset_v2.0 \
      --nv2-ref origin/feat/Type_Classification/Ngoc_Nam

NV2 numbers are read from the run folders committed on NV2's branch (`git show`), so no checkpoint
or prediction file is needed. Before comparing, the script checks that both sides used the same
labelled file (SHA-256 of data_v2.csv) and the same 7,893 validation articles (row count and
positives per label).

What is fair and what is not:
* Macro AP on validation (threshold-free, same 7,893 articles, same AP definition as sklearn):
  directly comparable. This is the main comparison.
* Tuned macro-F1 is NOT paired: NV1 fits thresholds on train out-of-fold predictions and scores
  validation; NV2 fits thresholds on validation and scores test. Both are scored on articles the
  threshold fit never saw, drawn from the same stratified group split, so the gap is indicative.
* No paired bootstrap: NV2 did not commit per-article probabilities.
The test split is never read here; NV2's test numbers are quoted from NV2's own metrics.json.
Writes nv1/compare_nv2.json, nv1/compare_nv2.md and figure 16.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.common.contracts import TYPES  # noqa: E402
from report_type_nv1 import BLUE, ORANGE, SHORT, dataset_tag, fmt, latest_runs  # noqa: E402
from type_nv1_insights import _plt  # noqa: E402

OUT = ROOT / "docs/type_classification/nv1"
NV2_DIR = "research/type-classification/transformer/results/3_deep_learning"
NV2_RUNS = {  # run group -> (label, seeds)
    "t2_1_phobert_title": ("T2.1 PhoBERT đóng băng, chỉ tiêu đề", ["s42"]),
    "t2_1_phobert": ("T2.1 PhoBERT đóng băng, tiêu đề + nội dung", ["s42"]),
    "t2_2_phobert": ("T2.2 PhoBERT fine-tune + BCE (3 seed)", ["s42", "s13", "s2026"]),
    "t2_2_xlmr": ("T2.2 XLM-R fine-tune + BCE", ["s42"]),
    "t2_3_weighted_bce": ("T2.3 PhoBERT + Weighted BCE", ["s42"]),
    "t2_4_focal": ("T2.4 PhoBERT + Focal", ["s42"]),
    "t2_4_asl": ("T2.4 PhoBERT + ASL", ["s42"]),
    "t2_6_title": ("T2.6 PhoBERT fine-tune, chỉ tiêu đề", ["s42"]),
}
NV1_RUNS = {
    "t1_5_stacking": "T1.5 Stacking (tốt nhất NV1)",
    "t1_4_semantic_hand_catboost": "T1.4 e5 + thủ công, CatBoost",
    "t1_1_tfidf_title_content_br": "T1.1 TF-IDF + BR",
    "t1_3_hand_catboost": "T1.3 33 đặc trưng, CatBoost",
}


def git_json(ref, path):
    out = subprocess.run(
        ["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return json.loads(out.decode("utf-8"))


def nv2_runs(ref):
    commit = subprocess.run(
        ["git", "rev-parse", "--short", ref], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    prep = git_json(ref, f"{NV2_DIR}/prepare_report.json")
    groups = {}
    for key, (label, seeds) in NV2_RUNS.items():
        ms = [git_json(ref, f"{NV2_DIR}/runs_T2/{key}_{s}/metrics.json") for s in seeds]
        v = [m["val@0.5"] for m in ms]
        t = [m["test@tuned"] for m in ms]
        groups[key] = {
            "label": label,
            "n_seeds": len(ms),
            "val_n": v[0]["n_rows"],
            "val_support": {k: v[0]["per_label"][k]["support_pos"] for k in TYPES},
            "val_macro_ap": float(np.mean([x["mAP"] for x in v])),
            "val_macro_ap_std": float(np.std([x["mAP"] for x in v])),
            "val_ap": {k: float(np.mean([x["per_label"][k]["ap"] for x in v])) for k in TYPES},
            "val_macro_f1_at_05": float(np.mean([x["macro_f1"] for x in v])),
            "test_tuned_macro_f1": float(np.mean([x["macro_f1"] for x in t])),
            "test_tuned_micro_f1": float(np.mean([x["micro_f1"] for x in t])),
            "test_tuned_hamming": float(np.mean([x["hamming_loss"] for x in t])),
            "train_seconds": float(np.nanmean([m.get("train_seconds", np.nan) for m in ms])),
            "peak_gpu_gb": float(np.nanmean([m.get("peak_gpu_gb", np.nan) for m in ms])),
        }
    return commit, prep, groups


def nv1_runs(dataset_root):
    runs = latest_runs(dataset_tag(dataset_root))
    out = {}
    for key, label in NV1_RUNS.items():
        m = runs[key]
        mt = m["metrics_by_threshold_mode"]
        out[key] = {
            "label": label,
            "val_n": m["n"],
            "val_support": {
                k: mt["per_label"]["per_label"][k]["per_class"]["1"]["support"] for k in TYPES
            },
            "val_macro_ap": mt["per_label"]["macro_auprc"],
            "val_ap": mt["per_label"]["per_label_auprc"],
            "val_macro_f1_at_05": mt["fixed"]["macro_f1"],
            "val_tuned_macro_f1": mt["per_label"]["macro_f1"],
            "val_tuned_macro_f1_ci95": mt["per_label"]["macro_f1_ci95"],
            "val_tuned_micro_f1": mt["per_label"]["micro_f1"],
            "val_tuned_hamming": mt["per_label"]["hamming_loss"],
        }
    return out


def check_same_data(dataset_root, prep, nv1, nv2):
    manifest = json.loads((Path(dataset_root) / "manifest.json").read_text(encoding="utf-8"))
    same_file = manifest["source_sha256"] == prep["inputs"]["data_csv_sha256"]
    same_rows = prep["rows"] == manifest["split_counts"] | {
        "all": sum(manifest["split_counts"].values())
    }
    ref = nv1["t1_5_stacking"]
    same_val = all(
        g["val_n"] == ref["val_n"] and g["val_support"] == ref["val_support"]
        for g in list(nv1.values()) + list(nv2.values())
    )
    assert same_file and same_rows and same_val, "NV1 and NV2 did not use the same data/validation"
    return {
        "data_v2_csv_sha256": manifest["source_sha256"],
        "rows": prep["rows"],
        "validation_support": ref["val_support"],
    }


def tables(c):
    nv1, nv2 = c["nv1"], c["nv2"]
    rows = [(g["label"], "NV1 – ML cổ điển", g) for g in nv1.values()]
    rows += [(g["label"], "NV2 – Transformer", g) for g in nv2.values()]
    rows.sort(key=lambda r: -r[2]["val_macro_ap"])
    L = [
        "### Bảng C1. Macro AP trên cùng 7.893 bài validation (không phụ thuộc ngưỡng)",
        "",
        "| Mô hình | Nhóm | Macro AP | " + " | ".join(f"AP {s}" for s in SHORT) + " |",
        "|---|---|---|" + "---|" * len(SHORT),
    ]
    for label, fam, g in rows:
        sd = f" ± {fmt(g['val_macro_ap_std'])}" if g.get("n_seeds", 1) > 1 else ""
        L.append(
            f"| {label} | {fam} | {fmt(g['val_macro_ap'])}{sd} | "
            + " | ".join(fmt(g["val_ap"][k]) for k in TYPES)
            + " |"
        )
    b1, b2 = nv1["t1_5_stacking"], nv2["t2_2_phobert"]
    L += [
        "",
        "### Bảng C2. Macro-F1 sau khi chọn ngưỡng riêng từng nhãn (không ghép cặp – xem chú thích)",
        "",
        "| Mô hình | Ngưỡng chọn trên | Chấm trên | Macro-F1 | Micro-F1 | Hamming loss |",
        "|---|---|---|---|---|---|",
        f"| {b1['label']} | OOF của train | validation | {fmt(b1['val_tuned_macro_f1'])} | "
        f"{fmt(b1['val_tuned_micro_f1'])} | {fmt(b1['val_tuned_hamming'])} |",
        f"| {b2['label']} | validation | test | {fmt(b2['test_tuned_macro_f1'])} | "
        f"{fmt(b2['test_tuned_micro_f1'])} | {fmt(b2['test_tuned_hamming'])} |",
        "",
        "### Bảng C3. Chênh lệch AP (NV2 PhoBERT 3 seed − NV1 Stacking) trên validation",
        "",
        "| Nhãn | NV1 | NV2 | Chênh |",
        "|---|---|---|---|",
    ]
    for k, s in zip(TYPES, SHORT):
        L.append(
            f"| {s} | {fmt(b1['val_ap'][k])} | {fmt(b2['val_ap'][k])} | "
            f"{b2['val_ap'][k] - b1['val_ap'][k]:+.3f} |".replace(".", ",")
        )
    L.append(
        f"| **Macro** | **{fmt(b1['val_macro_ap'])}** | **{fmt(b2['val_macro_ap'])}** | "
        f"**{b2['val_macro_ap'] - b1['val_macro_ap']:+.3f}** |".replace(".", ",")
    )
    return "\n".join(L) + "\n"


def figure(c, path):
    plt = _plt()
    nv1, nv2 = c["nv1"], c["nv2"]
    items = [(g["label"], g["val_macro_ap"], BLUE[5]) for g in nv1.values()]
    items += [(g["label"], g["val_macro_ap"], ORANGE) for g in nv2.values()]
    items.sort(key=lambda r: r[1])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})
    y = np.arange(len(items))
    a1.barh(y, [r[1] for r in items], color=[r[2] for r in items])
    a1.set_yticks(y, [r[0] for r in items], fontsize=8.5)
    for i, r in enumerate(items):
        a1.text(r[1] + 0.004, i, f"{r[1]:.3f}".replace(".", ","), va="center", fontsize=8)
    a1.set_xlim(0, 0.6)
    a1.set_xlabel("Macro AP trên validation (7.893 bài)")
    a1.set_title("Xanh = NV1 (ML cổ điển) · Cam = NV2 (Transformer)", fontsize=10)
    b1, b2 = nv1["t1_5_stacking"], nv2["t2_2_phobert"]
    x = np.arange(len(TYPES))
    w = 0.38
    a2.bar(x - w / 2, [b1["val_ap"][k] for k in TYPES], w, color=BLUE[5], label="NV1 Stacking")
    a2.bar(
        x + w / 2, [b2["val_ap"][k] for k in TYPES], w, color=ORANGE, label="NV2 PhoBERT (3 seed)"
    )
    for i, k in enumerate(TYPES):
        for dx, v in ((-w / 2, b1["val_ap"][k]), (w / 2, b2["val_ap"][k])):
            a2.text(i + dx, v + 0.01, f"{v:.2f}".replace(".", ","), ha="center", fontsize=7.5)
    a2.set_xticks(x, SHORT, fontsize=8.5)
    a2.set_ylim(0, 0.8)
    a2.set_ylabel("AP trên validation")
    a2.set_title("AP từng nhãn: mô hình tốt nhất mỗi bên", fontsize=10)
    a2.legend(frameon=False, fontsize=8.5)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--nv2-ref", default="origin/feat/Type_Classification/Ngoc_Nam")
    args = ap.parse_args()
    commit, prep, nv2 = nv2_runs(args.nv2_ref)
    nv1 = nv1_runs(args.dataset_root)
    c = {
        "nv2_ref": args.nv2_ref,
        "nv2_commit": commit,
        "same_data": check_same_data(args.dataset_root, prep, nv1, nv2),
        "nv1": nv1,
        "nv2": nv2,
    }
    (OUT / "compare_nv2.json").write_text(
        json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (OUT / "compare_nv2.md").write_text(tables(c), encoding="utf-8")
    figure(c, OUT / "figures/16_nv1_vs_nv2.png")
    b1, b2 = nv1["t1_5_stacking"], nv2["t2_2_phobert"]
    print(f"NV2 {commit}: macro AP NV1 {b1['val_macro_ap']:.3f} vs NV2 {b2['val_macro_ap']:.3f}")


if __name__ == "__main__":
    main()
