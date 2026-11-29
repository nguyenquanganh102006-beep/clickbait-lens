"""Run the Task 3 experiments (D3.1-D3.5, Late) from cached embeddings.

    python -m src.detection.multimodal.run_experiments \
        --config configs/detection_multimodal.yaml --cache-dir <cache> --mode official

Modes
  official     fixed split from the release; test is scored once per seed
               (diagnostic while test is pseudo-labelled -> official_benchmark=false).
  source_folds source-held-out diagnostic over TRAIN+VALIDATION only; the test split
               is not touched. `source` is used for grouping, never as a feature.
Outputs: results/<run_id>/{metrics.json,predictions.jsonl}, experiments/<run_id>/run.json
(both folders are git-ignored).
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.common.dataset import file_sha256

from .extract_embeddings import FEATURES, SPLITS
from .fit import fit_predict

METRICS = ("f1", "macro", "prauc")


def load_cache(cache_dir):
    feats = {n: [] for n in FEATURES}
    labels, ids, sources, ranges, pos = [], [], [], {}, 0
    for s in SPLITS:
        d = Path(cache_dir) / s
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        for n in FEATURES:
            feats[n].append(np.load(d / f"{n}.npy").astype(np.float32))
        k = len(meta["article_ids"])
        if any(len(feats[n][-1]) != k for n in FEATURES):
            raise ValueError(f"{s}: embedding rows do not match meta")
        ids += meta["article_ids"]
        labels += meta["labels"]
        sources += meta["sources"]
        ranges[s] = np.arange(pos, pos + k)
        pos += k
    return (
        {n: np.concatenate(v) for n, v in feats.items()},
        np.array(labels, dtype=int),
        ids,
        np.array(sources),
        ranges,
    )


def _git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def _agg(rows):
    return {
        "mean": {m: float(np.mean([r[m] for r in rows])) for m in METRICS},
        "std": {
            m: float(np.std([r[m] for r in rows], ddof=1)) if len(rows) > 1 else None
            for m in METRICS
        },
        "n": len(rows),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--mode", choices=["official", "source_folds"], default="official")
    p.add_argument("--dataset-root", help="release folder; only used to fingerprint the split")
    p.add_argument("--out-root", default=".")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    tcfg, hidden, dropout = cfg["training"], cfg["model"]["hidden_dim"], cfg["model"]["dropout"]
    feats, y, ids, sources, rng = load_cache(args.cache_dir)
    exps = {e["id"]: e for e in cfg["experiments"]}
    run_id = f"detection-multimodal-{args.mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    res_dir = Path(args.out_root) / "results" / run_id
    exp_dir = Path(args.out_root) / "experiments" / run_id
    res_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    def run(exp_id, tr, va, te, seed):
        e = exps[exp_id]
        return fit_predict(
            e["fusion"],
            {n: feats[n] for n in e["features"]},
            y,
            tr,
            va,
            te,
            seed,
            epochs=tcfg["epochs"],
            hidden=hidden,
            dropout=dropout,
            lr=tcfg["learning_rate"],
            weight_decay=tcfg["weight_decay"],
            batch_size=tcfg["batch_size"],
            patience=tcfg["patience"],
        )

    metrics, preds = {}, []
    if args.mode == "official":
        tr, va, te = rng["train"], rng["validation"], rng["test"]
        for exp_id in exps:
            rows = [run(exp_id, tr, va, te, s) for s in tcfg["seeds"]]
            metrics[exp_id] = {
                "features": exps[exp_id]["features"],
                "fusion": exps[exp_id]["fusion"],
                **_agg(rows),
                "per_seed": [{m: r[m] for m in METRICS} | {"thr": r["thr"]} for r in rows],
            }
            if exps[exp_id]["fusion"] == "late":
                metrics[exp_id]["combiner_weights"] = rows[0]["combiner_weights"]
            pt = np.mean([r["pt"] for r in rows], 0)
            preds += [
                {"article_id": ids[i], "experiment": exp_id, "prob_mean_over_seeds": float(p_)}
                for i, p_ in zip(te, pt)
            ]
            print(exp_id, metrics[exp_id]["mean"], flush=True)
    else:
        pool = np.concatenate([rng["train"], rng["validation"]])  # test stays untouched
        folds, names = cfg["source_folds"], list(cfg["source_folds"])
        if set(sum(folds.values(), [])) != set(np.unique(sources[pool])):
            raise ValueError("source_folds must cover exactly the sources in train+validation")
        for exp_id in cfg["source_fold_experiments"]:
            per = []
            for i, k in enumerate(names):
                v = names[(i + 1) % len(names)]
                te = pool[np.isin(sources[pool], folds[k])]
                va = pool[np.isin(sources[pool], folds[v])]
                tr = pool[~np.isin(sources[pool], folds[k] + folds[v])]
                for s in cfg["source_fold_seeds"]:
                    r = run(exp_id, tr, va, te, s)
                    per.append({"fold": k, "seed": s, **{m: r[m] for m in METRICS}})
            by_fold = [_agg([r for r in per if r["fold"] == k])["mean"] for k in names]
            metrics[exp_id] = {
                "features": exps[exp_id]["features"],
                "fusion": exps[exp_id]["fusion"],
                "mean_over_folds": {m: float(np.mean([f[m] for f in by_fold])) for m in METRICS},
                "per_fold": dict(zip(names, by_fold)),
                "per_run": per,
            }
            print(exp_id, metrics[exp_id]["mean_over_folds"], flush=True)

    out = {
        "run_id": run_id,
        "mode": args.mode,
        "task": cfg["task"],
        "official_benchmark": False,  # test labels are pseudo until the gold receipt exists
        "target_origin": "pseudo",
        "split_used_for_reporting": (
            "test" if args.mode == "official" else "none (source-held-out on train+validation)"
        ),
        "metrics": metrics,
    }
    (res_dir / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if preds:
        (res_dir / "predictions.jsonl").write_text(
            "\n".join(json.dumps(r) for r in preds) + "\n", encoding="utf-8"
        )

    root = Path(args.dataset_root) if args.dataset_root else None
    prov = {
        "run_id": run_id,
        "git_sha": _git_sha(),
        "config": cfg,
        "mode": args.mode,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "dataset_manifest_sha256": (
            file_sha256(root / "manifest.json")
            if root and (root / "manifest.json").exists()
            else None
        ),
        "split_assignments_sha256": (
            file_sha256(root / "split_assignments.csv")
            if root and (root / "split_assignments.csv").exists()
            else None
        ),
        "argv": sys.argv,
    }
    (exp_dir / "run.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("saved", res_dir)


if __name__ == "__main__":
    main()
