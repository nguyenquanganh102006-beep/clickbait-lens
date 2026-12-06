"""Stage 2 (Title-Content): train on cached chunk features, write contract-compliant outputs.

  python -m src.consistency.train --config configs/consistency_tc.yaml --features-dir DIR
  python -m src.consistency.train --config configs/consistency_tc.yaml --features-dir DIR \
      --eval-test RUN_ID --allow-pseudo-test

Training, early stopping, best checkpoint and logit offsets use VALIDATION only. The test split
is touched by --eval-test alone, after the run is frozen, and its outputs cannot be overwritten.
Only the tc relation is trained: ti/ic columns are masked (-100), so their predictions in the
output files are untrained and must be ignored.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from src.common.contracts import prediction_record, write_predictions
from src.common.metrics import compute_metrics
from src.common.runtime import (
    load_checkpoint,
    log_event,
    new_run,
    save_checkpoint,
    seed_everything,
    write_json,
)
from src.consistency.head import ConsistencyHead
from src.consistency.tuning import (
    average_precision,
    class_weights,
    trivial_macro_f1,
    tune_offsets,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET_VERSION = "1.0"
NO_MANIFEST = "unavailable-text-only"


def imbalance_settings(config):
    """Optional imbalance handling, all off by default (= original behaviour)."""
    t = config["training"]
    return {
        "loss": t.get("loss", "ce"),
        "focal_gamma": float(t.get("focal_gamma", 2.0)),
        "oversample_power": float(t.get("oversample_power", 0.0)),
    }


def weighted_loss(logits, y, weight, loss_name, gamma):
    """Class-weighted cross-entropy, or focal loss with the same weighted-mean normalisation."""
    if loss_name == "ce":
        return F.cross_entropy(logits, y, weight=weight)
    logp = F.log_softmax(logits, dim=-1).gather(1, y[:, None]).squeeze(1)
    pt = logp.exp()
    w = weight[y]
    return -(w * (1.0 - pt) ** gamma * logp).sum() / w.sum()


def epoch_order(y, power, generator):
    """Sample indices for one epoch. power=0: plain shuffle. power>0: draw with replacement,
    P(i) ~ 1/count(class_i)**power (power=1 -> classes balanced), same epoch length."""
    if power <= 0:
        return torch.randperm(len(y), generator=generator)
    counts = torch.bincount(y).float()
    p = (1.0 / counts[y]) ** power
    return torch.multinomial(p / p.sum(), len(y), replacement=True, generator=generator)


def load_tc_config(path):
    """Own config reader: runtime.load_config only accepts run_mode 'smoke' (shared smoke runner)."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if config["seed"] != 20261124:
        raise ValueError("Shared dataset seed is fixed at 20261124")
    if config["data"]["dataset_version"] != DATASET_VERSION:
        raise ValueError("Unsupported dataset version")
    if config["training"]["batch_size"] < 1 or config["training"]["epochs"] < 1:
        raise ValueError("Invalid training size")
    config.setdefault("run_mode", "experiment")
    config.setdefault("task", "consistency")
    return config


class TCModel(nn.Module):
    """Standardise -> fusion MLP -> ConsistencyHead ([B,3,3]). mu/sd/bias_tc are buffers so the
    checkpoint is self-contained. bias_tc shifts the tc logits and is set after validation tuning.
    """

    def __init__(self, input_dim, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.register_buffer("mu", torch.zeros(input_dim))
        self.register_buffer("sd", torch.ones(input_dim))
        self.register_buffer("bias_tc", torch.zeros(3))
        self.fusion = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)
        )
        self.head = ConsistencyHead(hidden_dim)

    def forward(self, x):
        logits = self.head(self.fusion((x - self.mu) / self.sd))
        shift = torch.zeros_like(logits)
        shift[:, 0, :] = self.bias_tc
        return {"consistency": logits + shift}


def build_model(config, input_dim):
    m = config["model"]
    return TCModel(input_dim, m["hidden_dim"], m["dropout"])


def load_features(features_dir):
    d = Path(features_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    z = np.load(d / "features.npz")
    data = {
        s: {
            "X": z[f"X_{s}"],
            "y": z[f"y_{s}"],
            "ids": [str(i) for i in z[f"ids_{s}"]],
            "group": [str(g) for g in z[f"group_{s}"]],
        }
        for s in ("train", "validation", "test")
    }
    return data, meta


def hashes_of(meta):
    h = meta.get("hashes") or {}
    return {
        "manifest": h.get("manifest") or NO_MANIFEST,
        "split": h["split"],
        "schema": h["schema"],
    }


def check_meta(config, meta):
    m = config["model"]
    if meta["encoder_id"] != m["encoder_id"]:
        raise ValueError(f"Features come from {meta['encoder_id']}, config says {m['encoder_id']}")
    for k, v in m["chunking"].items():
        if meta["chunking"].get(k) != v:
            raise ValueError(
                f"Chunking mismatch on {k}: features {meta['chunking'].get(k)} vs config {v}"
            )
    if meta.get("subset_limit"):
        print(
            "WARNING: DIAGNOSTIC SUBSET features (prevalence distorted). Do not report these numbers."
        )


def make_targets(y):
    """Contract shapes: targets [N,3] int64 (only tc column used), masks [N,3] float32."""
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    targets = torch.full((len(y), 3), -100, dtype=torch.long)
    targets[:, 0] = y
    masks = torch.zeros(len(y), 3)
    masks[:, 0] = (y != -100).float()
    return {"consistency": targets}, {"consistency": masks}


def forward_all(model, X):
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(X))["consistency"]


def _num(v):
    return None if v is None or not np.isfinite(v) else float(v)


def diagnostics(logits, d):
    """Threshold-free and baseline context for the report. Annotator groups are diagnostics only."""
    y = np.asarray(d["y"])
    probs = logits[:, 0].softmax(-1).numpy()
    keep = y >= 0
    out = {"trivial_all_consistent_macro_f1": _num(trivial_macro_f1(y))}
    for name, c in (("inconsistent", 1), ("insufficient_evidence", 2)):
        pos = int((y[keep] == c).sum())
        out[name] = {
            "n_positive": pos,
            "prevalence": float(pos / max(int(keep.sum()), 1)),
            "pr_auc": average_precision(y[keep] == c, probs[keep, c]),
        }
    groups = np.asarray(d["group"])
    per_group = {}
    for g in sorted(set(groups.tolist())):
        sel = keep & (groups == g)
        pos = int((y[sel] == 1).sum())
        if pos >= 5:
            per_group[g] = {
                "n": int(sel.sum()),
                "n_inconsistent": pos,
                "pr_auc_inconsistent": average_precision(y[sel] == 1, probs[sel, 1]),
            }
    out["pr_auc_inconsistent_by_annotator_group"] = per_group
    return out


def report(model, d, *, split, run_id, resultdir):
    logits = forward_all(model, d["X"])
    outputs = {"consistency": logits}
    targets, masks = make_targets(d["y"])
    metrics = compute_metrics(outputs, targets, masks, "consistency")
    records = [
        prediction_record(
            aid,
            outputs,
            i,
            run_id=run_id,
            dataset_version=DATASET_VERSION,
            split=split,
            task="consistency",
            label_origin="pseudo",
        )
        for i, aid in enumerate(d["ids"])
    ]
    resultdir.mkdir(parents=True, exist_ok=True)
    write_predictions(resultdir / "predictions.jsonl", records, d["ids"])
    diag = diagnostics(logits, d)
    write_json(
        resultdir / "metrics.json",
        {
            "format_version": "1.0",
            "run_id": run_id,
            "split": split,
            "label_origin": "pseudo",
            "official_benchmark": False,
            "n": len(records),
            "metrics": metrics,
            "diagnostics": diag,
        },
    )
    return metrics, diag


def print_summary(split, metrics, diag):
    tc = metrics["consistency"]["tc"]
    print(f"\n== {split} (pseudo labels) ==")
    print(
        f"tc macro-F1 (3 classes) = {tc['macro_f1']:.3f} | trivial all-Consistent = "
        f"{diag['trivial_all_consistent_macro_f1']:.3f}"
    )
    for i, name in enumerate(("Consistent", "Inconsistent", "Insufficient Evidence")):
        r = tc["per_class"][str(i)]
        print(
            f"  {name:22s} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} n={r['support']}"
        )
    for name in ("inconsistent", "insufficient_evidence"):
        v = diag[name]
        ap = "n/a" if v["pr_auc"] is None else f"{v['pr_auc']:.3f}"
        print(f"  PR-AUC {name}: {ap} (random ~ {v['prevalence']:.3f}, n+={v['n_positive']})")


def apply_overrides(config, args):
    t, m = config["training"], config["model"]
    if args.loss:
        t["loss"] = args.loss
    if args.gamma is not None:
        t["focal_gamma"] = args.gamma
    if args.oversample is not None:
        t["oversample_power"] = args.oversample
    if args.hidden_dim:
        m["hidden_dim"] = args.hidden_dim
    if args.dropout is not None:
        m["dropout"] = args.dropout
    if args.tag:
        m["name"] = f"{m['name']}-{args.tag}"
    return config


def run_training(config_path, features_dir, output_root=ROOT, args=None):
    output_root = Path(output_root)
    config = load_tc_config(config_path)
    if args is not None:
        config = apply_overrides(config, args)
    imb = imbalance_settings(config)
    seed_everything(config["seed"])
    data, meta = load_features(features_dir)
    check_meta(config, meta)
    hashes = hashes_of(meta)
    tc = config["training"]

    tr, va = data["train"], data["validation"]
    keep = tr["y"] >= 0
    Xtr = torch.from_numpy(tr["X"][keep])
    ytr = torch.from_numpy(tr["y"][keep]).long()
    weights = torch.from_numpy(class_weights(tr["y"], tc["class_weight_alpha"])).float()
    if imb["oversample_power"] > 0:
        weights = torch.ones(3)  # resampling already rebalances; avoid double compensation

    model = build_model(config, Xtr.shape[1])
    model.mu.copy_(Xtr.mean(0))
    model.sd.copy_(Xtr.std(0).clamp_min(1e-6))

    run_id, run_path, metadata = new_run(config, output_root)
    metadata.update(
        {
            "dataset_version": DATASET_VERSION,
            "dataset_manifest_sha256": hashes["manifest"],
            "split_assignments_sha256": hashes["split"],
            "label_schema_sha256": hashes["schema"],
            "label_origin": "pseudo",
            "official_benchmark": False,
            "relations_trained": ["tc"],
            "diagnostic_subset": bool(meta.get("subset_limit")),
            "encoder_revision_resolved": meta.get("encoder_revision_resolved"),
            "features_settings_key": meta.get("settings_key"),
            "imbalance": imb,
        }
    )
    write_json(run_path / "run.json", metadata)
    events = run_path / "events.jsonl"
    log_event(events, event="start", run_id=run_id)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"]
    )
    gen = torch.Generator().manual_seed(config["seed"])
    best_score, best_state, best_epoch, bad = -1.0, None, 0, 0
    epoch = 0
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        perm = epoch_order(ytr, imb["oversample_power"], gen)
        total = 0.0
        for i in range(0, len(perm), tc["batch_size"]):
            idx = perm[i : i + tc["batch_size"]]
            logits = model(Xtr[idx])["consistency"][:, 0, :]
            loss = weighted_loss(logits, ytr[idx], weights, imb["loss"], imb["focal_gamma"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        probs = forward_all(model, va["X"])[:, 0].softmax(-1).numpy()
        yv = np.asarray(va["y"])
        aps = [average_precision(yv == c, probs[:, c]) for c in (1, 2)]
        valid_aps = [a for a in aps if a is not None]
        score = float(np.mean(valid_aps)) if valid_aps else 0.0
        log_event(
            events,
            event="epoch",
            step=epoch,
            train_loss=total / len(perm),
            val_selection_score=score,
        )
        print(f"epoch {epoch:02d} loss={total / len(perm):.4f} val_ap_mean={score:.4f}", flush=True)
        if score > best_score:
            best_score, best_state, best_epoch, bad = (
                score,
                copy.deepcopy(model.state_dict()),
                epoch,
                0,
            )
        else:
            bad += 1
            if bad >= tc["patience"]:
                break

    ckpt_dir = output_root / "checkpoints" / run_id
    save_checkpoint(
        ckpt_dir / "last.pt", model, optimizer, metadata=metadata, step=epoch, config=config
    )
    model.load_state_dict(best_state)
    f1, b1, b2 = tune_offsets(forward_all(model, va["X"]).numpy()[:, 0, :], va["y"])
    model.bias_tc.copy_(torch.tensor([0.0, b1, b2]))
    save_checkpoint(
        ckpt_dir / "best.pt", model, optimizer, metadata=metadata, step=best_epoch, config=config
    )

    reloaded = build_model(config, Xtr.shape[1])
    load_checkpoint(
        ckpt_dir / "best.pt",
        reloaded,
        expected_split_sha256=hashes["split"],
        expected_schema_sha256=hashes["schema"],
    )
    if not torch.equal(forward_all(model, va["X"]), forward_all(reloaded, va["X"])):
        raise AssertionError("Checkpoint roundtrip changed predictions")

    resultdir = output_root / "results" / run_id
    metrics, diag = report(model, va, split="validation", run_id=run_id, resultdir=resultdir)
    write_json(
        resultdir / "selection.json",
        {
            "selection_metric": "mean PR-AUC of Inconsistent and Insufficient Evidence on validation",
            "best_epoch": best_epoch,
            "best_score": best_score,
            "logit_offsets_inconsistent_insufficient": [b1, b2],
            "validation_macro_f1_at_offsets": f1,
        },
    )
    log_event(events, event="complete", step=best_epoch, checkpoint_roundtrip=True)
    print_summary("validation", metrics, diag)
    print(json.dumps({"run_id": run_id, "best_epoch": best_epoch, "offsets": [b1, b2]}))
    return run_id


def run_eval_test(config_path, features_dir, run_id, output_root=ROOT):
    output_root = Path(output_root)
    saved = output_root / "experiments" / run_id / "config.yaml"
    config = load_tc_config(saved if saved.exists() else config_path)
    data, meta = load_features(features_dir)
    check_meta(config, meta)
    hashes = hashes_of(meta)
    model = build_model(config, data["test"]["X"].shape[1])
    load_checkpoint(
        output_root / "checkpoints" / run_id / "best.pt",
        model,
        expected_split_sha256=hashes["split"],
        expected_schema_sha256=hashes["schema"],
    )
    metrics, diag = report(
        model,
        data["test"],
        split="test",
        run_id=run_id,
        resultdir=output_root / "results" / run_id / "test",
    )
    print_summary("test", metrics, diag)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs/consistency_tc.yaml"))
    p.add_argument("--features-dir", required=True)
    p.add_argument("--eval-test", metavar="RUN_ID")
    p.add_argument("--allow-pseudo-test", action="store_true")
    p.add_argument("--loss", choices=["ce", "focal"], help="default: from config (ce)")
    p.add_argument("--gamma", type=float, help="focal loss gamma (default 2.0)")
    p.add_argument("--oversample", type=float, help="0 = off, 0.5 = partial, 1 = balanced")
    p.add_argument("--hidden-dim", type=int)
    p.add_argument("--dropout", type=float)
    p.add_argument("--tag", help="suffix for the model name in run_id, e.g. focal")
    a = p.parse_args()
    if a.eval_test:
        if not a.allow_pseudo_test:
            raise SystemExit("Test labels are pseudo. Add --allow-pseudo-test to confirm.")
        run_eval_test(a.config, a.features_dir, a.eval_test)
    else:
        run_training(a.config, a.features_dir, args=a)


if __name__ == "__main__":
    main()
