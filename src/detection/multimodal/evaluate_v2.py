"""Evaluate the Task 3 models on dataset v2 (labels are pseudo: official_benchmark=false).

transfer  train on v1 train, early-stop and pick the threshold on v1 validation, then score the
          v2 articles that are not in v1 and whose leakage group has no v1 member. No v2 label
          is used for training; v2 validation only chooses a recalibrated threshold.
retrain   train on v2 train, validate on v2 validation, score v2 test (the v2 split).

    python -m src.detection.multimodal.evaluate_v2 --config configs/detection_multimodal.yaml \
        --v1-cache <cache_by_split> --v2-cache <cache_v2> --protocol both --out-root <output_directory>
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from .extract_embeddings import FEATURES, SPLITS
from .fit import fit_predict
from .run_experiments import load_cache
from .v2_metrics import best_threshold, per_source, source_only_scores, summarize

SEED_METRICS = ("f1", "macro", "prauc")


def load_v2(cache_dir):
    feats = {n: [] for n in FEATURES}
    cols = {k: [] for k in ("labels", "sources", "groups", "v1_split", "split")}
    for s in SPLITS:
        d = Path(cache_dir) / s
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        for n in FEATURES:
            feats[n].append(np.load(d / f"{n}.npy").astype(np.float32))
        k = len(meta["article_ids"])
        for key in ("labels", "sources", "groups", "v1_split"):
            cols[key] += meta[key]
        cols["split"] += [s] * k
    feats = {n: np.concatenate(v) for n, v in feats.items()}
    return feats, {
        "y": np.array(cols["labels"], dtype=int),
        "src": np.array(cols["sources"]),
        "groups": np.array(cols["groups"]),
        "is_v1": np.array([v is not None for v in cols["v1_split"]]),
        "split": np.array(cols["split"]),
    }


def _kw(cfg):
    t = cfg["training"]
    return dict(
        epochs=t["epochs"],
        hidden=cfg["model"]["hidden_dim"],
        dropout=cfg["model"]["dropout"],
        lr=t["learning_rate"],
        weight_decay=t["weight_decay"],
        batch_size=t["batch_size"],
        patience=t["patience"],
    )


def _ensemble(runs):
    return np.mean([r["pt"] for r in runs], 0), float(np.mean([r["thr"] for r in runs]))


def _seed_stats(runs):
    return {
        m: {
            "mean": float(np.mean([r[m] for r in runs])),
            "std": float(np.std([r[m] for r in runs], ddof=1)) if len(runs) > 1 else None,
        }
        for m in SEED_METRICS
    }


def transfer(cfg, exps, v1, f2, c2):
    f1, y1, _, src1, rng1 = v1
    n1 = len(y1)
    groups_with_v1 = set(c2["groups"][c2["is_v1"]].tolist())
    clean = ~c2["is_v1"] & ~np.array([g in groups_with_v1 for g in c2["groups"].tolist()])
    idx = np.where(clean)[0]
    print(
        f"v2 articles: {len(clean)} | not in v1: {(~c2['is_v1']).sum()} | "
        f"leakage-free new: {len(idx)}",
        flush=True,
    )
    y2, src2, sp2 = c2["y"][idx], c2["src"][idx], c2["split"][idx]
    in_test, in_val = sp2 == "test", sp2 == "validation"
    pool_y = np.concatenate([y1, y2])
    tr, va, te = rng1["train"], rng1["validation"], n1 + np.arange(len(idx))

    out = {
        "protocol": "transfer",
        "eval_set": {
            "n": int(len(idx)),
            "pos_rate": float(y2.mean()),
            "n_in_v2_test": int(in_test.sum()),
            "n_in_v2_val": int(in_val.sum()),
        },
        "experiments": {},
    }
    base_va = source_only_scores(src1[tr], y1[tr], src1[va])
    base_thr = best_threshold(y1[va], base_va)
    base_p = source_only_scores(src1[tr], y1[tr], src2)
    out["source_only_v1"] = summarize(y2, base_p, base_thr)
    for eid, e in exps.items():
        pool = {n: np.concatenate([f1[n], f2[n][idx]]) for n in e["features"]}
        runs = [
            fit_predict(e["fusion"], pool, pool_y, tr, va, te, s, **_kw(cfg))
            for s in cfg["training"]["seeds"]
        ]
        p, thr = _ensemble(runs)
        thr_v2 = best_threshold(y2[in_val], p[in_val])
        out["experiments"][eid] = {
            "features": e["features"],
            "fusion": e["fusion"],
            "seeds_all_new": _seed_stats(runs),
            "all_new": summarize(y2, p, thr),
            "new_in_v2_test": summarize(y2[in_test], p[in_test], thr),
            "new_in_v2_test_recalibrated": summarize(y2[in_test], p[in_test], thr_v2),
            "per_source": per_source(y2, p, thr, src2),
        }
        r = out["experiments"][eid]["all_new"]
        print(
            f"[transfer] {eid:6s} prauc {r['prauc']:.4f} (lift {r['prauc_lift']:.2f}) "
            f"roc {r['roc_auc']:.4f} macro {r['macro']:.4f}",
            flush=True,
        )
    return out


def retrain(cfg, exps, f2, c2):
    y, src, sp = c2["y"], c2["src"], c2["split"]
    tr, va, te = (np.where(sp == s)[0] for s in SPLITS)
    new_te = ~c2["is_v1"][te]
    out = {
        "protocol": "retrain",
        "eval_set": {
            "n": int(len(te)),
            "pos_rate": float(y[te].mean()),
            "n_new_articles": int(new_te.sum()),
            "n_v1_articles": int((~new_te).sum()),
        },
        "experiments": {},
    }
    bva = source_only_scores(src[tr], y[tr], src[va])
    bthr = best_threshold(y[va], bva)
    out["source_only"] = summarize(y[te], source_only_scores(src[tr], y[tr], src[te]), bthr)
    for eid, e in exps.items():
        feats = {n: f2[n] for n in e["features"]}
        runs = [
            fit_predict(e["fusion"], feats, y, tr, va, te, s, **_kw(cfg))
            for s in cfg["training"]["seeds"]
        ]
        p, thr = _ensemble(runs)
        yt, st = y[te], src[te]
        out["experiments"][eid] = {
            "features": e["features"],
            "fusion": e["fusion"],
            "seeds_test": _seed_stats(runs),
            "test": summarize(yt, p, thr),
            "test_new_articles": summarize(yt[new_te], p[new_te], thr),
            "test_v1_articles": summarize(yt[~new_te], p[~new_te], thr),
            "per_source": per_source(yt, p, thr, st),
        }
        r = out["experiments"][eid]["test"]
        print(
            f"[retrain]  {eid:6s} prauc {r['prauc']:.4f} (lift {r['prauc_lift']:.2f}) "
            f"roc {r['roc_auc']:.4f} macro {r['macro']:.4f}",
            flush=True,
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--v1-cache", required=True)
    p.add_argument("--v2-cache", required=True)
    p.add_argument("--protocol", choices=["transfer", "retrain", "both"], default="both")
    p.add_argument("--experiments", nargs="*", help="experiment ids (default: all in the config)")
    p.add_argument("--out-root", default=".")
    a = p.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    exps = {e["id"]: e for e in cfg["experiments"] if not a.experiments or e["id"] in a.experiments}
    f2, c2 = load_v2(a.v2_cache)
    run_id = f"detection-multimodal-v2eval-{time.strftime('%Y%m%d-%H%M%S')}"
    res_dir = Path(a.out_root) / "results" / run_id
    res_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "run_id": run_id,
        "official_benchmark": False,
        "target_origin": "pseudo",
        "config": cfg,
    }
    if a.protocol in ("transfer", "both"):
        result["transfer"] = transfer(cfg, exps, load_cache(a.v1_cache), f2, c2)
    if a.protocol in ("retrain", "both"):
        result["retrain"] = retrain(cfg, exps, f2, c2)
    result["argv"] = sys.argv
    (res_dir / "v2_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("saved", res_dir)


if __name__ == "__main__":
    main()
