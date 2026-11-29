"""Unified CLI for text-based clickbait detection experiments (D2.1-D2.5)."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.detection.text_dl.dataset import (
    TextClickbaitDataset,
    make_word_segmenter,
    normalize_text,
    split_into_passages,
)
from src.detection.text_dl.features import (
    cache_title_embeddings,
    load_hf_tokenizer,
    precompute_e5_rpr_cache,
)
from src.detection.text_dl.trainer import (
    evaluate_frozen,
    load_config,
    predict_article,
    run_experiment,
    run_source_folds,
)


def _percentiles(values: list[int]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
        "pct_gt_256": float((arr > 256).mean() * 100.0),
        "pct_gt_512": float((arr > 512).mean() * 100.0),
    }


def _cmd_profile(args: argparse.Namespace) -> None:
    ds = TextClickbaitDataset(args.dataset_root, "train", max_samples=args.max_samples)
    rows = [ds[i] for i in range(len(ds))]
    report: dict[str, Any] = {
        "split": "train",
        "n_articles": len(rows),
        "content_whitespace_words": _percentiles(
            [len(normalize_text(r["content"]).split()) for r in rows]
        ),
        "passages_per_article": _percentiles(
            [len(split_into_passages(r["content"])) for r in rows]
        ),
        "tokenizers": {},
    }
    for model_id in args.models:
        use_seg = "phobert" in model_id.lower()
        seg, tok = make_word_segmenter(use_seg), load_hf_tokenizer(model_id)
        report["tokenizers"][model_id] = {
            "word_segmented": use_seg,
            "title_tokens": _percentiles(
                [len(tok.encode(seg(r["title"]), add_special_tokens=False)) for r in rows]
            ),
            "content_tokens": _percentiles(
                [len(tok.encode(seg(r["content"]), add_special_tokens=False)) for r in rows]
            ),
        }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


def _extract_overrides(args: argparse.Namespace) -> dict[str, Any]:
    ov: dict[str, Any] = {}
    if getattr(args, "train_seed", None) is not None:
        ov["train_seed"] = args.train_seed
    if getattr(args, "backbone_id", None):
        ov.setdefault("model", {})["backbone_id"] = args.backbone_id
    if getattr(args, "model_name", None):
        ov.setdefault("model", {})["name"] = args.model_name
    if getattr(args, "thaw_layers", None) is not None:
        ov.setdefault("model", {})["thaw_layers"] = args.thaw_layers
    if getattr(args, "feature_cache", None):
        ov.setdefault("model", {})["feature_cache_dir"] = args.feature_cache
    if getattr(args, "rpr_cache", None):
        ov.setdefault("text", {})["rpr_cache_path"] = args.rpr_cache
    if getattr(args, "epochs", None) is not None:
        ov.setdefault("training", {})["epochs"] = args.epochs
    if getattr(args, "batch_size", None) is not None:
        ov.setdefault("training", {})["batch_size"] = args.batch_size
    if getattr(args, "grad_accum", None) is not None:
        ov.setdefault("training", {})["grad_accum_steps"] = args.grad_accum
    if getattr(args, "precision", None):
        ov.setdefault("training", {})["precision"] = args.precision
    if getattr(args, "max_train_samples", None) is not None:
        ov.setdefault("data", {})["max_train_samples"] = args.max_train_samples
    if getattr(args, "max_val_samples", None) is not None:
        ov.setdefault("data", {})["max_val_samples"] = args.max_val_samples
    if getattr(args, "not_official", False):
        ov.setdefault("evaluation", {})["official_benchmark"] = False
    return ov


def render_comparison(results_root: Path, *, csv_path: Path | None = None) -> str:
    """Aggregate `results/detection__*/metrics.json` into a Markdown table and optional CSV."""
    runs = []
    for path in sorted(results_root.glob("detection__*/metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "experiment_id" in data and "compute_profile" in data:
            runs.append(data)
    if not runs:
        return "No detection text-DL runs found.\n"

    runs.sort(key=lambda r: (r["experiment_id"], -(r["metrics"]["detection"]["macro_f1"] or 0.0)))

    def fmt(val: float | None, digits: int = 4) -> str:
        return "-" if val is None else f"{val:.{digits}f}"

    lines = [
        "# Detection Text-DL Comparison (Validation)",
        "",
        "| Run ID | Exp | Seed | Backbone | Long-Text | F1 @0.5 | **Macro-F1** | Clickbait F1 | PR-AUC | ROC-AUC | Thr | Train (min) | VRAM (MB) | Lat (ms) | Tokens |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        m, m05, cp = r["metrics"]["detection"], r["fixed_0_5"], r["compute_profile"]
        cb_f1 = m["per_class"]["1"]["f1"]
        lines.append(
            f"| `{r['run_id']}` | `{r['experiment_id']}` | {r.get('train_seed', 42)} | `{r['backbone_id']}` "
            f"| `{r['long_text_strategy']}` | {fmt(m05['macro_f1'])} | **{fmt(m['macro_f1'])}** "
            f"| {fmt(cb_f1)} | {fmt(m['pr_auc'])} | {fmt(m['roc_auc'])} | {fmt(r['detection_threshold'], 2)} "
            f"| {fmt(cp['train_time_total_sec'] / 60.0, 2)} | {fmt(cp['peak_vram_mb'], 0)} "
            f"| {fmt(cp['eval_latency_ms_per_article_bs1'], 2)} | {fmt(cp['val_tokens']['effective_tokens_mean'], 1)} |"
        )

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        grouped[(r["experiment_id"], r["backbone_id"], r["long_text_strategy"])].append(r)
    multi = {k: v for k, v in grouped.items() if len(v) >= 2}
    if multi:
        lines += [
            "",
            "## Multi-Seed Summary (Mean +/- Std)",
            "",
            "| Exp | Backbone | Long-Text | Seeds | Macro-F1 @0.5 | **Macro-F1 Tuned** | Clickbait F1 | PR-AUC |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for (exp, bb, lt), items in sorted(multi.items()):
            s05 = [x["fixed_0_5"]["macro_f1"] for x in items]
            st = [x["metrics"]["detection"]["macro_f1"] for x in items]
            cbf = [x["metrics"]["detection"]["per_class"]["1"]["f1"] for x in items]
            pra = [
                x["metrics"]["detection"]["pr_auc"]
                for x in items
                if x["metrics"]["detection"]["pr_auc"] is not None
            ]
            pra_str = f"{np.mean(pra):.4f} +/- {np.std(pra):.4f}" if pra else "-"
            lines.append(
                f"| `{exp}` | `{bb}` | `{lt}` | {len(items)} | {np.mean(s05):.4f} +/- {np.std(s05):.4f} "
                f"| **{np.mean(st):.4f} +/- {np.std(st):.4f}** | {np.mean(cbf):.4f} +/- {np.std(cbf):.4f} | {pra_str} |"
            )

    lines += [
        "",
        "## Macro-F1 by Content Length Bucket (Words)",
        "",
        "| Run ID | Exp | Long-Text | `<256` | `256-658` | `659-1496` | `>1496` |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in runs:
        ea = r["error_analysis"]["by_content_word_length"]
        lines.append(
            f"| `{r['run_id']}` | `{r['experiment_id']}` | `{r['long_text_strategy']}` "
            f"| {fmt(ea['short_<256']['macro_f1'])} | {fmt(ea['medium_256_658']['macro_f1'])} "
            f"| {fmt(ea['long_659_1496']['macro_f1'])} | {fmt(ea['very_long_>1496']['macro_f1'])} |"
        )

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "run_id",
            "experiment_id",
            "train_seed",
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
            "latency_ms",
            "effective_tokens_mean",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for r in runs:
                m, cp = r["metrics"]["detection"], r["compute_profile"]
                writer.writerow(
                    {
                        "run_id": r["run_id"],
                        "experiment_id": r["experiment_id"],
                        "train_seed": r.get("train_seed", 42),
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
                        "latency_ms": cp["eval_latency_ms_per_article_bs1"],
                        "effective_tokens_mean": cp["val_tokens"]["effective_tokens_mean"],
                    }
                )
    return "\n".join(lines) + "\n"


def _add_train_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="configs/detection_text_dl.yaml")
    p.add_argument("--preset", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--backbone-id", default=None)
    p.add_argument("--model-name", default=None)
    p.add_argument("--thaw-layers", type=int, default=None)
    p.add_argument("--feature-cache", default=None)
    p.add_argument("--rpr-cache", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default=None)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--max-val-samples", type=int, default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Detection text-DL experiment runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prof = sub.add_parser("profile", help="Profile train token-length distributions")
    p_prof.add_argument("--dataset-root", required=True)
    p_prof.add_argument(
        "--models",
        nargs="+",
        default=[
            "vinai/phobert-base-v2",
            "FacebookAI/xlm-roberta-base",
            "intfloat/multilingual-e5-base",
        ],
    )
    p_prof.add_argument("--max-samples", type=int, default=None)
    p_prof.add_argument("--output", default=None)

    p_ct = sub.add_parser("cache-title", help="Cache sharded FP16 frozen title embeddings")
    p_ct.add_argument("--config", default="configs/detection_text_dl.yaml")
    p_ct.add_argument("--preset", required=True)
    p_ct.add_argument("--dataset-root", required=True)
    p_ct.add_argument("--output-dir", required=True)

    p_rpr = sub.add_parser("cache-rpr", help="Precompute dense E5 passage relevance scores")
    p_rpr.add_argument("--dataset-root", required=True)
    p_rpr.add_argument("--output", required=True)
    p_rpr.add_argument("--splits", nargs="+", default=["train", "validation"])

    p_tr = sub.add_parser("train", help="Train a single detection preset")
    _add_train_flags(p_tr)
    p_tr.add_argument("--output-root", default=".")
    p_tr.add_argument("--train-seed", type=int, default=None)
    p_tr.add_argument("--not-official", action="store_true")

    p_sf = sub.add_parser("source-folds", help="Run 5-fold source-held-out diagnostic on train+val")
    _add_train_flags(p_sf)
    p_sf.add_argument("--output", required=True)
    p_sf.add_argument("--seeds", type=int, nargs="+", default=[42])

    p_ev = sub.add_parser("eval", help="Evaluate frozen checkpoint on gold or pseudo-test")
    p_ev.add_argument("--checkpoint", required=True)
    p_ev.add_argument("--dataset-root", required=True)
    p_ev.add_argument("--output", required=True)
    p_ev.add_argument("--split", default="test", choices=["validation", "test"])
    p_ev.add_argument("--gold-csv", default=None)
    p_ev.add_argument("--allow-pseudo-test", action="store_true")
    p_ev.add_argument("--rpr-cache", default=None)

    p_pr = sub.add_parser("predict", help="Predict clickbait probability for one article")
    p_pr.add_argument("--checkpoint", required=True)
    p_pr.add_argument("--title", required=True)
    p_pr.add_argument("--content-file", type=Path, required=True)

    p_cp = sub.add_parser("compare", help="Generate Markdown and CSV comparison tables")
    p_cp.add_argument("--results-root", default="results")
    p_cp.add_argument("--output", default=None)
    p_cp.add_argument("--csv", default=None)

    args = parser.parse_args()
    if args.cmd == "profile":
        _cmd_profile(args)
    elif args.cmd == "cache-title":
        cfg = load_config(args.config, preset=args.preset)
        cdir = cache_title_embeddings(
            args.dataset_root,
            args.output_dir,
            backbone_id=cfg["model"]["backbone_id"],
            revision=cfg["model"].get("revision"),
            pooling=cfg["model"]["pooling"],
            max_length=int(cfg["text"]["max_length"]),
            word_segment=bool(cfg["text"]["word_segment"]),
            use_e5_prefix=bool(cfg["text"]["use_e5_prefix"]),
        )
        print(json.dumps({"cache_dir": str(cdir), "preset": args.preset}))
    elif args.cmd == "cache-rpr":
        out = precompute_e5_rpr_cache(args.dataset_root, args.output, splits=args.splits)
        print(json.dumps({"rpr_cache": str(out)}))
    elif args.cmd == "train":
        cfg = load_config(args.config, preset=args.preset, overrides=_extract_overrides(args))
        res = run_experiment(cfg, dataset_root=args.dataset_root, output_root=args.output_root)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "source-folds":
        cfg = load_config(args.config, preset=args.preset, overrides=_extract_overrides(args))
        res = run_source_folds(
            cfg, dataset_root=args.dataset_root, output_dir=args.output, seeds=args.seeds
        )
        print(json.dumps(res["mean_over_folds"], indent=2))
    elif args.cmd == "eval":
        res = evaluate_frozen(
            args.checkpoint,
            dataset_root=args.dataset_root,
            output_dir=args.output,
            split=args.split,
            gold_csv=args.gold_csv,
            allow_pseudo_test=args.allow_pseudo_test,
            rpr_cache_path=args.rpr_cache,
        )
        print(
            json.dumps(
                {
                    "run_id": res["run_id"],
                    "split": res["split"],
                    "label_origin": res["label_origin"],
                    "macro_f1": res["frozen_validation_threshold"]["macro_f1"],
                },
                indent=2,
            )
        )
    elif args.cmd == "predict":
        out = predict_article(
            args.checkpoint,
            title=args.title,
            content=args.content_file.read_text(encoding="utf-8-sig"),
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
    elif args.cmd == "compare":
        md = render_comparison(
            Path(args.results_root), csv_path=Path(args.csv) if args.csv else None
        )
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(md, encoding="utf-8")
        print(md)


if __name__ == "__main__":
    main()
