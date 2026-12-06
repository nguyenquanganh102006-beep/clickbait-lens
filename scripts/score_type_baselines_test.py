"""Replay saved Type baselines and the two selected rank ensembles."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit
import torch
from torch import nn

from scripts.evaluate_advanced_type_gold import score_shortlist, summarize_seeds
from scripts.finetune_type import body_text
from scripts.optimize_type_macro import embeddings, reuse_lexical
from scripts.score_type_transformers_test import score
from scripts.train_type_lexical_context import surface
from scripts.train_type_trees import input_features
from src.common.contracts import TYPES
from src.common.dataset import ClickbaitDataset, file_sha256
from src.type_classification.features import load_features

RESULTS = ROOT / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mlp(folder, prefix, data):
    features = embeddings(data)
    network = nn.Sequential(
        nn.Linear(features.shape[1], 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, len(TYPES)),
    ).eval()
    scores = []
    for seed in (42, 123, 2026):
        state = torch.load(folder / f"{prefix}-{seed}.pt", map_location="cpu", weights_only=True)
        network.load_state_dict(state["state_dict"])
        with torch.inference_mode():
            scores.append(network(features).sigmoid().numpy().astype(float))
    return np.mean(scores, axis=0)


def run(args):
    root, out = args.dataset_root, args.output
    torch.set_num_threads(4)
    dataset = ClickbaitDataset(root, "test", allow_pseudo_test=True)
    rows = dataset.rows
    ids, data = load_features(root, "test", args.text_cache, args.image_cache)
    if ids != [row["article_id"] for row in rows]:
        raise ValueError("Test embeddings and article IDs differ")
    truth = data["types"].numpy().astype(bool)
    split_hash = file_sha256(root / "split_assignments.csv")

    def save(name, values, metrics):
        score(
            out / name,
            ids,
            truth,
            values,
            metrics["thresholds"],
            {
                "split_sha256": split_hash,
                "validation_selection_macro_f1": metrics.get("selection_macro_f1"),
            },
        )

    if args.ensembles:
        for ensemble in ("type-vote-blend-v1", "type-blend-phobert-v1"):
            folder = RESULTS / ensemble
            m = read(folder / "metrics.json")
            recipe = m["shared_weights"]
            if ensemble == "type-blend-phobert-v1":
                adjustment = read(folder / "bootstrap_calibration.json")["models"][ensemble]
                recipe = {
                    **recipe,
                    "thresholds": adjustment["thresholds"],
                    "selection_macro_f1": adjustment["macro_f1"],
                }
            rank_path = folder / "calibration_scores.npz"
            if rank_path.is_file():
                with np.load(rank_path) as saved:
                    refs = saved["scores"]
            else:
                from src.common.dataset import read_csv

                part = read_csv(RESULTS / "type-macro-f1-opt-v1/validation_partition.csv")
                cal = np.array([r["partition"] == "calibration" for r in part])
                values = []
                for p in m["provenance"]:
                    path = ROOT / p["path"]
                    if file_sha256(path) != p["sha256"]:
                        raise ValueError("Original calibration predictions changed")
                    saved = np.load(path)
                    if path.suffix == ".npz":
                        with saved:
                            if saved["ids"].tolist() != [r["article_id"] for r in part]:
                                raise ValueError("Calibration prediction IDs differ")
                            values.append(saved["probabilities"])
                    else:
                        values.append(saved)
                refs = np.stack([np.sort(v[cal], axis=0) for v in values])
            combined = np.zeros(truth.shape, dtype=float)
            for i, (weight, provenance) in enumerate(zip(recipe["weights"][0], m["provenance"])):
                if not weight:
                    continue
                path = Path(provenance["path"])
                source = (
                    (out / "type-macro-f1-opt-v1")
                    if path.suffix == ".npy"
                    else (args.transformers / path.parent.name)
                )
                with np.load(source / "predictions.npz") as predicted:
                    if predicted["ids"].tolist() != ids:
                        raise ValueError("Ensemble member test IDs differ")
                    v = predicted["probabilities"]
                rank = np.column_stack(
                    [
                        np.searchsorted(refs[i, :, j], v[:, j], side="right") / len(refs[i])
                        for j in range(len(TYPES))
                    ]
                )
                combined += weight * rank
            save(ensemble, combined, recipe)
        return

    base = RESULTS / "type-macro-f1-opt-v1"
    report = read(base / "results.json")
    if report["text_cache_settings"] != read(args.text_cache / "settings.json"):
        raise ValueError("Wrong E5 feature revision for the baselines")
    ref = read(base / "comparison.json")["winner"]
    lexical = reuse_lexical(base, [r["title"] for r in rows])
    save(base.name, 0.75 * mlp(base, "mlp-0", data) + 0.25 * lexical["tfidf-1"], ref)
    soft = RESULTS / "type-macro-f1-softloss"
    ref = read(soft / "results.json")["runs"][0]
    save(soft.name, mlp(soft, ref["name"].removesuffix("-ensemble"), data), ref)

    svm = RESULTS / "type-lexical-context-v1"
    model = joblib.load(svm / "model.joblib")
    cfg = model["config"]
    x = sparse.hstack(
        [
            model["title"].transform([r["title"] for r in rows]),
            model["body"].transform([body_text(r, True) for r in rows]) * cfg["body_weight"],
            sparse.csr_matrix(model["scale"].transform(surface(rows))) * 0.1,
        ],
        format="csr",
    )
    save(
        svm.name,
        expit(np.column_stack([clf.decision_function(x) for clf in model["classifiers"]])),
        cfg,
    )

    trees = RESULTS / "type-trees-v1"
    model = joblib.load(trees / "model.joblib")
    cfg = model["config"]
    x = input_features(data)
    if cfg["images"]:
        x = np.column_stack((x, data["image"].numpy()))
    save(trees.name, np.column_stack([p[:, 1] for p in model["model"].predict_proba(x)]), cfg)

    knn = RESULTS / "type-knn-e5-v1"
    ref = read(knn / "metrics.json")
    cfg = ref["knn"]
    _, train = load_features(root, "train", args.text_cache)

    def vectors(d):
        return (
            torch.nn.functional.normalize(d["title"].float(), dim=-1).numpy(),
            torch.nn.functional.normalize(
                (d["content"].float() * d["content_mask"][..., None]).sum(1), dim=-1
            ).numpy(),
        )

    tt, tc = vectors(train)
    vt, vc = vectors(data)
    alpha, k = cfg["title_weight"], cfg["neighbors"]
    values = []
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=4, user_api="blas"):
        for start in range(0, len(ids), 128):
            section = slice(start, start + 128)
            similarity = alpha * (vt[section] @ tt.T)
            if alpha < 1:
                similarity += (1 - alpha) * (vc[section] @ tc.T)
            index = np.argpartition(similarity, -k, axis=1)[:, -k:]
            near = np.take_along_axis(similarity, index, axis=1)
            weights = np.exp((near - near.max(1, keepdims=True)) / ref["softmax_temperature"])
            values.append(
                np.einsum("bk,bkl->bl", weights, train["types"].numpy()[index])
                / weights.sum(1, keepdims=True)
            )
    save(knn.name, np.concatenate(values), cfg)

    freeze = read(RESULTS / "advanced-type-final/frozen_shortlist.json")
    if (
        freeze["split_sha256"] != split_hash
        or freeze["text_settings"] != read(args.text_cache / "settings.json")
        or freeze["image_settings"] != read(args.image_cache / "settings.json")
    ):
        raise ValueError("Wrong shortlist or cache")
    for member in freeze["runs"]:
        for field in ("checkpoint", "config", "thresholds"):
            if file_sha256(ROOT / member[field]) != member[field + "_sha256"]:
                raise ValueError(f"Frozen shortlist {field} changed")
    advanced = out / "advanced"
    advanced.mkdir(exist_ok=False)
    runs = score_shortlist(freeze, ids, rows, data, torch.device("cpu"), advanced, "test", "pseudo")
    (advanced / "metrics.json").write_text(
        json.dumps(
            {
                "rows": len(ids),
                "label_origin": "pseudo",
                "runs": runs,
                "across_seeds": summarize_seeds(runs),
            },
            indent=2,
        )
    )
    print("Replayed frozen advanced shortlist", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "text-cache", "image-cache", "output", "transformers"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ensembles", action="store_true")
    run(parser.parse_args())
