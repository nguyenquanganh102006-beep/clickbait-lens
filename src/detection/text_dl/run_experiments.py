"""CLI for text-based clickbait detection: prepare-slim, profile, cache-rpr, train, eval, compare."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.detection.text_dl.dataset import (
    TextClickbaitDataset,
    export_slim_text_dataset,
    normalize_text,
    verify_text_dataset,
    word_segmenter,
)
from src.detection.text_dl.features import load_tokenizer, precompute_rpr_e5
from src.detection.text_dl.trainer import (
    evaluate_frozen,
    find_completed_run,
    load_config,
    run_experiment,
)


def _pct(vals: list[int]) -> dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
        "pct_gt_256": float((a > 256).mean() * 100),
        "pct_gt_512": float((a > 512).mean() * 100),
    }


def _save_plots(runs: list[dict[str, Any]], plot_dir: Path) -> None:
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)
    labels = [
        f"{r['experiment_id']}\n{r['long_text_strategy']}\n({r['backbone_id'].split('/')[-1]})"
        for r in runs
    ]
    f1s = [r["metrics"]["detection"]["macro_f1"] for r in runs]

    fig, ax = plt.subplots(figsize=(max(8, len(runs) * 0.9), 4.5))
    ax.bar(range(len(runs)), f1s)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Detection Text-DL Experiments (D2.1-D2.5)")
    fig.tight_layout()
    fig.savefig(plot_dir / "1_experiments_macro_f1.png", dpi=150)
    plt.close(fig)

    vrams = [r["compute_profile"]["peak_vram_mb"] for r in runs]
    times = [r["compute_profile"]["train_time_total_sec"] / 60.0 for r in runs]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(times, f1s, s=[max(40, v / 40) for v in vrams], alpha=0.75)
    for t, f, r in zip(times, f1s, runs):
        ax.annotate(f"{r['experiment_id']}:{r['long_text_strategy']}", (t, f), fontsize=7)
    ax.set_xlabel("Total Train Time (min)")
    ax.set_ylabel("Validation Macro-F1")
    ax.set_title("Performance vs Compute Cost (bubble size = Peak VRAM)")
    fig.tight_layout()
    fig.savefig(plot_dir / "2_cost_tradeoff.png", dpi=150)
    plt.close(fig)


def render_comparison(
    results_root: Path, *, csv_path: Path | None = None, plot_dir: Path | None = None
) -> str:
    """Aggregate `results/detection__*/metrics.json` into Markdown, optional CSV, and optional PNG charts."""
    runs = [
        d
        for p in sorted(results_root.glob("detection__*/metrics.json"))
        if "experiment_id" in (d := json.loads(p.read_text(encoding="utf-8")))
        and "compute_profile" in d
    ]
    if not runs:
        return "No detection text-DL runs found.\n"
    runs.sort(key=lambda r: (r["experiment_id"], -(r["metrics"]["detection"]["macro_f1"] or 0.0)))
    fmt = lambda v, n=4: "-" if v is None else f"{v:.{n}f}"

    lines = [
        "# Detection Text-DL Comparison (Validation)",
        "",
        "| Run ID | Exp | Backbone | Long-Text | F1 @0.5 | **Macro-F1** | CB F1 | PR-AUC | Thr | Train (min) | VRAM (MB) | ms/art | Tokens |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        m, cp = r["metrics"]["detection"], r["compute_profile"]
        lines.append(
            f"| `{r['run_id']}` | `{r['experiment_id']}` | `{r['backbone_id']}` | `{r['long_text_strategy']}` "
            f"| {fmt(r['fixed_0_5']['macro_f1'])} | **{fmt(m['macro_f1'])}** | {fmt(m['per_class']['1']['f1'])} "
            f"| {fmt(m['pr_auc'])} | {fmt(r['detection_threshold'], 2)} | {fmt(cp['train_time_total_sec']/60, 2)} "
            f"| {fmt(cp['peak_vram_mb'], 0)} | {fmt(cp['eval_ms_per_article'], 2)} | {fmt(cp['val_tokens']['effective_tokens_mean'], 1)} |"
        )
    lines += [
        "",
        "## Macro-F1 by Content Word Length",
        "",
        "| Run ID | Long-Text | `<256` | `256-658` | `659-1496` | `>1496` |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in runs:
        bl = r["error_analysis"]["by_length"]
        lines.append(
            f"| `{r['run_id']}` | `{r['long_text_strategy']}` | {fmt(bl['short_<256']['macro_f1'])} | {fmt(bl['medium_256_658']['macro_f1'])} | {fmt(bl['long_659_1496']['macro_f1'])} | {fmt(bl['very_long_>1496']['macro_f1'])} |"
        )

    if csv_path:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "run_id",
            "experiment_id",
            "backbone_id",
            "long_text_strategy",
            "macro_f1_05",
            "macro_f1_tuned",
            "clickbait_f1",
            "pr_auc",
            "roc_auc",
            "threshold",
            "train_sec",
            "peak_vram_mb",
            "eval_ms_per_article",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in runs:
                m, cp = r["metrics"]["detection"], r["compute_profile"]
                w.writerow(
                    {
                        "run_id": r["run_id"],
                        "experiment_id": r["experiment_id"],
                        "backbone_id": r["backbone_id"],
                        "long_text_strategy": r["long_text_strategy"],
                        "macro_f1_05": r["fixed_0_5"]["macro_f1"],
                        "macro_f1_tuned": m["macro_f1"],
                        "clickbait_f1": m["per_class"]["1"]["f1"],
                        "pr_auc": m["pr_auc"],
                        "roc_auc": m["roc_auc"],
                        "threshold": r["detection_threshold"],
                        "train_sec": cp["train_time_total_sec"],
                        "peak_vram_mb": cp["peak_vram_mb"],
                        "eval_ms_per_article": cp["eval_ms_per_article"],
                    }
                )
    if plot_dir:
        _save_plots(runs, plot_dir)
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Detection text-DL runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    sps = sub.add_parser("prepare-slim")
    sps.add_argument("--dataset-root", required=True)
    sps.add_argument("--output-dir", required=True)
    sps.add_argument("--manifest-dir", default=None)

    sp = sub.add_parser("profile")
    sp.add_argument("--dataset-root", required=True)
    sp.add_argument("--manifest-dir", default=None)
    sp.add_argument(
        "--models",
        nargs="+",
        default=[
            "vinai/phobert-base-v2",
            "FacebookAI/xlm-roberta-base",
            "intfloat/multilingual-e5-base",
        ],
    )
    sp.add_argument("--output", default=None)

    sr = sub.add_parser("cache-rpr")
    sr.add_argument("--dataset-root", required=True)
    sr.add_argument("--output", required=True)
    sr.add_argument("--splits", nargs="+", default=["train", "validation"])
    sr.add_argument("--manifest-dir", default=None)

    st = sub.add_parser("train")
    st.add_argument("--config", default="configs/detection_text_dl.yaml")
    st.add_argument("--preset", required=True)
    st.add_argument("--dataset-root", required=True)
    st.add_argument("--output-root", default=".")
    st.add_argument("--manifest-dir", default=None)
    st.add_argument("--train-seed", type=int, default=None)
    st.add_argument("--rpr-cache", default=None)
    st.add_argument("--epochs", type=int, default=None)
    st.add_argument("--max-train-samples", type=int, default=None)
    st.add_argument("--max-val-samples", type=int, default=None)
    st.add_argument("--not-official", action="store_true")
    st.add_argument("--skip-existing", action="store_true")

    se = sub.add_parser("eval")
    se.add_argument("--checkpoint", required=True)
    se.add_argument("--dataset-root", required=True)
    se.add_argument("--output", required=True)
    se.add_argument("--manifest-dir", default=None)
    se.add_argument("--gold-csv", default=None)
    se.add_argument("--allow-pseudo-test", action="store_true")
    se.add_argument("--rpr-cache", default=None)

    sc = sub.add_parser("compare")
    sc.add_argument("--results-root", default="results")
    sc.add_argument("--output", default=None)
    sc.add_argument("--csv", default=None)
    sc.add_argument("--plot-dir", default=None)

    args = p.parse_args()
    if args.cmd == "prepare-slim":
        print(
            json.dumps(
                export_slim_text_dataset(
                    args.dataset_root, args.output_dir, manifest_dir=args.manifest_dir
                ),
                indent=2,
            )
        )
    elif args.cmd == "profile":
        ds = TextClickbaitDataset(args.dataset_root, "train", manifest_dir=args.manifest_dir)
        rows = [ds[i] for i in range(len(ds))]
        rep = {
            "dataset_version": ds.provenance["dataset_version"],
            "split": "train",
            "n": len(rows),
            "words": _pct([len(normalize_text(r["content"]).split()) for r in rows]),
            "tokenizers": {},
        }
        for mid in args.models:
            seg, tok = word_segmenter("phobert" in mid.lower()), load_tokenizer(mid)
            rep["tokenizers"][mid] = {
                "content_tokens": _pct(
                    [len(tok.encode(seg(r["content"]), add_special_tokens=False)) for r in rows]
                )
            }
        txt = json.dumps(rep, indent=2)
        if args.output:
            Path(args.output).write_text(txt + "\n", encoding="utf-8")
        print(txt)
    elif args.cmd == "cache-rpr":
        print(
            precompute_rpr_e5(
                args.dataset_root,
                args.output,
                splits=args.splits,
                manifest_dir=args.manifest_dir,
            )
        )
    elif args.cmd == "train":
        ov: dict[str, Any] = {}
        if args.manifest_dir is not None:
            ov.setdefault("data", {})["manifest_dir"] = args.manifest_dir
        if args.train_seed is not None:
            ov["train_seed"] = args.train_seed
        if args.rpr_cache:
            ov.setdefault("text", {})["rpr_cache_path"] = args.rpr_cache
        if args.epochs is not None:
            ov.setdefault("training", {})["epochs"] = args.epochs
        if args.max_train_samples is not None:
            ov.setdefault("data", {})["max_train_samples"] = args.max_train_samples
        if args.max_val_samples is not None:
            ov.setdefault("data", {})["max_val_samples"] = args.max_val_samples
        if args.not_official:
            ov.setdefault("evaluation", {})["official_benchmark"] = False
        cfg = load_config(args.config, preset=args.preset, overrides=ov)
        if args.skip_existing:
            ver = verify_text_dataset(
                args.dataset_root,
                manifest_dir=cfg["data"].get("manifest_dir"),
                allow_source_csv=bool(cfg["data"]["allow_source_csv"]),
            )["dataset_version"]
            existing = find_completed_run(cfg, args.output_root, ver)
            if existing is not None:
                print(json.dumps(existing, indent=2))
                return
        print(
            json.dumps(
                run_experiment(
                    cfg,
                    dataset_root=args.dataset_root,
                    output_root=args.output_root,
                ),
                indent=2,
            )
        )
    elif args.cmd == "eval":
        print(
            json.dumps(
                evaluate_frozen(
                    args.checkpoint,
                    dataset_root=args.dataset_root,
                    output_dir=args.output,
                    manifest_dir=args.manifest_dir,
                    gold_csv=args.gold_csv,
                    allow_pseudo_test=args.allow_pseudo_test,
                    rpr_cache=args.rpr_cache,
                ),
                indent=2,
            )
        )
    elif args.cmd == "compare":
        md = render_comparison(
            Path(args.results_root),
            csv_path=Path(args.csv) if args.csv else None,
            plot_dir=Path(args.plot_dir) if args.plot_dir else None,
        )
        if args.output:
            Path(args.output).write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
