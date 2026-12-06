"""Classic models (logistic regression, gradient boosting) on the cached e5 chunk features.
Same outputs as train.py (results/<run_id>/metrics.json, predictions.jsonl, selection.json), so
scripts/tc_results_table.py can put them in the same table. Offsets are tuned on VALIDATION only.

  python scripts/train_classic.py --features-dir DIR --models logreg hgb
  python scripts/train_classic.py --features-dir DIR --eval-test RUN_ID --allow-pseudo-test
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, so "src" imports work

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common.runtime import log_event, new_run, seed_everything, write_json
from src.consistency.train import (
    DATASET_VERSION,
    ROOT,
    check_meta,
    hashes_of,
    load_features,
    load_tc_config,
    print_summary,
    report,
)
from src.consistency.tuning import class_weights, tune_offsets

NAMES = {"logreg": "e5s-chunk-logreg", "hgb": "e5s-chunk-hgb"}


class SkModel(torch.nn.Module):
    """Adapter so report() can treat a sklearn classifier like the torch model ([N,3,3] logits)."""

    def __init__(self, clf, bias):
        super().__init__()
        self.clf = clf
        self.bias = np.asarray(bias, dtype=np.float32)

    def forward(self, x):
        p = self.clf.predict_proba(x.numpy())
        logits = np.log(np.clip(p, 1e-9, 1.0)) + self.bias
        out = torch.zeros(len(p), 3, 3)
        out[:, 0, :] = torch.from_numpy(logits.astype(np.float32))
        return {"consistency": out}


def make_classifier(kind, weights, seed):
    cw = {i: float(w) for i, w in enumerate(weights)}
    if kind == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.05, max_iter=2000, class_weight=cw, random_state=seed),
        )
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        class_weight=cw,
        random_state=seed,
    )


def train_one(kind, config, data, meta, hashes):
    config = json.loads(json.dumps(config))
    config["model"]["name"] = NAMES[kind]
    seed = config["seed"]
    seed_everything(seed)
    tr, va = data["train"], data["validation"]
    keep = tr["y"] >= 0
    weights = class_weights(tr["y"], config["training"]["class_weight_alpha"])
    clf = make_classifier(kind, weights, seed)
    clf.fit(tr["X"][keep], tr["y"][keep])
    if list(clf.classes_) != [0, 1, 2]:
        raise ValueError(f"Train split lacks a class: {clf.classes_}")

    run_id, run_path, metadata = new_run(config, ROOT)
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
            "model_kind": kind,
        }
    )
    write_json(run_path / "run.json", metadata)
    log_event(run_path / "events.jsonl", event="start", run_id=run_id)

    zero = SkModel(clf, [0, 0, 0])
    with torch.no_grad():
        val_logits = zero(torch.from_numpy(va["X"]))["consistency"][:, 0, :].numpy()
    f1, b1, b2 = tune_offsets(val_logits, va["y"])
    model = SkModel(clf, [0.0, b1, b2])
    (ROOT / "checkpoints" / run_id).mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, ROOT / "checkpoints" / run_id / "model.joblib")

    resultdir = ROOT / "results" / run_id
    metrics, diag = report(model, va, split="validation", run_id=run_id, resultdir=resultdir)
    write_json(
        resultdir / "selection.json",
        {
            "selection_metric": "validation macro-F1 after offset tuning (classic model)",
            "logit_offsets_inconsistent_insufficient": [b1, b2],
            "validation_macro_f1_at_offsets": f1,
        },
    )
    log_event(run_path / "events.jsonl", event="complete")
    print(f"\n##### {kind}")
    print_summary("validation", metrics, diag)
    print(json.dumps({"run_id": run_id, "offsets": [b1, b2]}))
    return run_id


def eval_test(config_path, features_dir, run_id):
    config = load_tc_config(config_path)
    data, meta = load_features(features_dir)
    check_meta(config, meta)
    clf = joblib.load(ROOT / "checkpoints" / run_id / "model.joblib")
    sel = json.loads((ROOT / "results" / run_id / "selection.json").read_text(encoding="utf-8"))
    b1, b2 = sel["logit_offsets_inconsistent_insufficient"]
    model = SkModel(clf, [0.0, b1, b2])
    metrics, diag = report(
        model,
        data["test"],
        split="test",
        run_id=run_id,
        resultdir=ROOT / "results" / run_id / "test",
    )
    print_summary("test", metrics, diag)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(ROOT / "configs/consistency_tc.yaml"))
    p.add_argument("--features-dir", required=True)
    p.add_argument("--models", nargs="+", choices=list(NAMES), default=["logreg", "hgb"])
    p.add_argument("--eval-test", metavar="RUN_ID")
    p.add_argument("--allow-pseudo-test", action="store_true")
    a = p.parse_args()
    if a.eval_test:
        if not a.allow_pseudo_test:
            raise SystemExit("Test labels are pseudo. Add --allow-pseudo-test to confirm.")
        eval_test(a.config, a.features_dir, a.eval_test)
        return
    config = load_tc_config(a.config)
    data, meta = load_features(a.features_dir)
    check_meta(config, meta)
    hashes = hashes_of(meta)
    for kind in a.models:
        train_one(kind, config, data, meta, hashes)


if __name__ == "__main__":
    main()
