"""Select by v2 validation, freeze the choices, then score the pseudo-test."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.metrics import average_precision_score
import torch

from scripts.optimize_type_macro import calibrate
from scripts.run_type_v2_lexical import predict, targets
from scripts.score_type_transformers_test import inference
from src.common.contracts import TYPES, write_predictions
from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import dataset_rows


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def rank_scores(reference, scores):
    return np.column_stack([
        np.searchsorted(reference[:, i], scores[:, i], side="right") / len(reference)
        for i in range(len(TYPES))
    ])


def metrics(truth, probability, cuts):
    prediction = probability >= cuts
    tp = (prediction & truth).sum(axis=0)
    fp = (prediction & ~truth).sum(axis=0)
    fn = (~prediction & truth).sum(axis=0)
    f1 = 2*tp / np.maximum(2*tp + fp + fn, 1)
    return {
        "rows": len(truth),
        "macro_f1": float(f1.mean()),
        "micro_f1": float(2*tp.sum()/max(2*tp.sum()+fp.sum()+fn.sum(), 1)),
        "exact_match": float((prediction == truth).all(1).mean()),
        "mAP": float(average_precision_score(truth, probability, average="macro"))
               if truth.any(axis=0).all() else None,
        "per_label": {
            name: {
                "precision": float(tp[i]/max(1, tp[i]+fp[i])),
                "recall": float(tp[i]/max(1, tp[i]+fn[i])),
                "f1": float(f1[i]), "positive": int(tp[i]+fn[i]),
                "tp": int(tp[i]), "fp": int(fp[i]), "fn": int(fn[i]),
            }
            for i, name in enumerate(TYPES)
        },
    }


def group_bootstrap(truth, baseline, selected, groups):
    _, group_ids = np.unique(groups, return_inverse=True)
    n_groups = int(group_ids.max()) + 1
    counts = np.zeros((n_groups, 2, 2, len(TYPES)), dtype=np.int32)
    for i, pred in enumerate((baseline, selected)):
        np.add.at(counts[:, i, 0], group_ids, 2*(pred & truth))
        np.add.at(counts[:, i, 1], group_ids, pred.astype(int)+truth)
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(1000):
        totals = counts[rng.integers(0, n_groups, size=n_groups)].sum(axis=0)
        f1 = (totals[:, 0] / np.maximum(totals[:, 1], 1)).mean(axis=1)
        deltas.append(float(f1[1]-f1[0]))
    return {"unit": "leakage_group_id", "groups": n_groups, "replicates": len(deltas),
            "delta_macro_f1_ci95": np.quantile(deltas, [.025, .975]).tolist()}


def bagged_thresholds(labels, scores, groups):
    _, membership = np.unique(groups, return_inverse=True)
    ordered = np.argsort(membership, kind="stable")
    parts = np.split(ordered, np.flatnonzero(np.diff(membership[ordered])) + 1)
    rng = np.random.default_rng(42)
    cuts = []
    for _ in range(128):
        indexes = np.concatenate([parts[i] for i in rng.integers(0, len(parts), size=len(parts))])
        cuts.append(calibrate(labels[indexes], scores[indexes]))
    return np.median(cuts, axis=0)


def saved_scores(path, expected_ids):
    with np.load(path) as bundle:
        p = bundle["probabilities"]
        if (bundle["ids"].tolist() != expected_ids or p.shape != (len(expected_ids), len(TYPES))
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
            raise ValueError(f"Invalid predictions at {path}")
    return p


def records(ids, probability, cuts, name, split, score_kind, *, run_prefix="type-v2-round1"):
    for aid, values in zip(ids, probability):
        yield {
            "format_version": "1.0", "article_id": aid, "run_id": f"{run_prefix}-{name}",
            "dataset_version": "2.0", "split": split, "task": "type_classification",
            "label_origin": "pseudo", "score_kind": score_kind,
            "outputs": {"types": {t: {"probability": float(v), "label": int(v >= c), "threshold": float(c)}
                                  for t, v, c in zip(TYPES, values, cuts)}},
        }


def run(root, lexical, neural, out):
    release = verify_release(root)
    data_hash = file_sha256(root / "data.csv")
    split_hash = file_sha256(root / "split_assignments.csv")
    partition_path = root / "validation_partition.csv"
    partition_hash = file_sha256(partition_path)
    lexical_recipe = read_json(lexical / "selection_frozen.json")
    for key, expected in (("data_sha256", data_hash), ("split_sha256", split_hash),
                          ("partition_sha256", partition_hash)):
        if lexical_recipe[key] != expected:
            raise ValueError(f"Lexical run does not match v2: {key}")
    train_candidates = lexical_recipe["results"]
    base, lexical_best = lexical_recipe["baseline"], lexical_recipe["selected"]
    validation = dataset_rows(root, "validation")
    val_ids = [row["article_id"] for row in validation]
    partition = read_csv(partition_path)
    if val_ids != [row["article_id"] for row in partition]:
        raise ValueError("Validation IDs differ from the frozen partition")
    cal = np.asarray([row["partition"] == "calibration" for row in partition])
    y_val = targets(validation)
    val_scores, cuts, artifacts, recipes = {}, {}, {}, {}

    def register_lexical(name):
        directory = lexical / name
        spec = train_candidates[name]
        for filename, key in (("model.joblib", "model_sha256"), ("validation.npz", "validation_sha256")):
            if file_sha256(directory / filename) != spec[key]:
                raise ValueError(f"Lexical run changed: {name}/{filename}")
        val_scores[name] = saved_scores(directory / "validation.npz", val_ids)
        cuts[name] = np.asarray(spec["thresholds"])
        artifacts[name] = {"checkpoint": str(directory / "model.joblib"), "sha256": spec["model_sha256"]}
        recipes[name] = {"kind": "lexical", "score_kind": "model_score"}

    for name in dict.fromkeys((base, lexical_best)):
        register_lexical(name)

    if neural:
        n = neural.name
        cfg = read_json(neural / "config.json")
        info = read_json(neural / "metrics.json")
        if (
            Path(cfg["dataset_root"]).resolve() != root.resolve() or cfg["split_sha256"] != split_hash
            or cfg["partition_sha256"] != partition_hash
        ):
            raise ValueError("Neural run does not match v2")
        val_scores[n] = saved_scores(neural / "validation.npz", val_ids)
        cuts[n] = np.asarray(info["thresholds"])
        artifacts[n] = {name: file_sha256(neural / name) for name in (
            "trainable.pt", "config.json", "metrics.json", "validation.npz",
        )}
        recipes[n] = {"kind": "neural", "score_kind": "model_score"}
        bagged = "phobert-bagged-cuts"
        cal_groups = np.asarray([row["leakage_group_id"] for row in validation])[cal]
        cuts[bagged] = bagged_thresholds(y_val[cal], val_scores[n][cal], cal_groups)
        val_scores[bagged] = val_scores[n]
        recipes[bagged] = {"kind": "thresholds", "score_kind": "model_score", "member": n,
                           "calibration_group_bootstrap_replicates": 128}
        pair = (lexical_best, n)
        references = {name: np.sort(val_scores[name][cal], axis=0) for name in pair}
        ranks = {name: rank_scores(references[name], val_scores[name]) for name in pair}
        blends = {}
        for weight in (0.25, 0.5, 0.75):
            values = (1-weight)*ranks[lexical_best] + weight*ranks[n]
            threshold = calibrate(y_val[cal], values[cal])
            blends[weight] = (metrics(y_val[cal], values[cal], threshold)["macro_f1"],
                              values, threshold)
        weight = max(blends, key=lambda w: blends[w][0])
        _, val_scores["rank-blend"], cuts["rank-blend"] = blends[weight]
        recipes["rank-blend"] = {"kind": "blend", "score_kind": "calibration_percentile",
                                 "members": list(pair), "neural_weight": weight}

    selection = {name: metrics(y_val[~cal], values[~cal], cuts[name])
                 for name, values in val_scores.items()}
    winner = max(selection, key=lambda name: selection[name]["macro_f1"])
    out.mkdir(parents=True, exist_ok=False)
    if "rank-blend" in recipes:
        np.savez(out / "rank_reference.npz", **references)
    locked = {
        "dataset_version": release["dataset_version"], "label_origin": "pseudo",
        "dataset_sha256": data_hash, "split_sha256": split_hash, "partition_sha256": partition_hash,
        "baseline": base, "selected": winner, "lexical_comparisons": train_candidates,
        "validation_selection": selection,
        "recipes": {name: {**recipe, "thresholds": cuts[name].tolist()}
                    for name, recipe in recipes.items()},
        "artifact_hashes": artifacts,
        "scoring_code_sha256": file_sha256(Path(__file__)),
    }
    write_json(out / "selection_frozen.json", locked)
    print(f"Frozen on validation: {winner}", flush=True)

    test = dataset_rows(root, "test")
    test_ids = [row["article_id"] for row in test]
    test_y = targets(test)
    levels = np.asarray([row["source_level"] for row in test])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    scores = {}

    def score_input(name):
        if name in scores:
            return scores[name]
        kind = recipes[name]["kind"]
        if kind == "lexical":
            p = predict(joblib.load(lexical / name / "model.joblib"), test)
        elif kind == "neural":
            p = inference(root, test, cfg, neural, device, "test", {}, {})
        elif kind == "thresholds":
            p = score_input(recipes[name]["member"])
        else:
            left, right = recipes[name]["members"]
            weight = recipes[name]["neural_weight"]
            p = (1-weight)*rank_scores(references[left], score_input(left))
            p += weight*rank_scores(references[right], score_input(right))
        if p.shape != test_y.shape or not np.isfinite(p).all():
            raise ValueError(f"Invalid test scores at {name}")
        scores[name] = p
        return p

    results = {}
    for name in dict.fromkeys((base, winner)):
        prob = score_input(name)
        kind = recipes[name]["score_kind"]
        folder = out / name
        folder.mkdir()
        write_predictions(folder / "predictions_validation.jsonl",
                          records(val_ids, val_scores[name], cuts[name], name, "validation", kind), val_ids)
        write_predictions(folder / "predictions_test.jsonl",
                          records(test_ids, prob, cuts[name], name, "test", kind), test_ids)
        results[name] = {
            "official_benchmark": False, "label_origin": "pseudo", "score_kind": kind,
            "validation_selection": selection[name], "pseudo_test": metrics(test_y, prob, cuts[name]),
            "pseudo_test_by_source_level": {
                level: metrics(test_y[levels == level], prob[levels == level], cuts[name])
                for level in sorted(set(levels.tolist()))
            },
            "thresholds": cuts[name].tolist(),
        }
        write_json(folder / "metrics.json", results[name])
        print(f"{name}: pseudo-test Macro-F1 {results[name]['pseudo_test']['macro_f1']:.6f}", flush=True)
    comparison = group_bootstrap(
        test_y, scores[base] >= cuts[base], scores[winner] >= cuts[winner],
        [row["leakage_group_id"] for row in test],
    )
    write_json(out / "metrics.json", {
        "baseline": base, "selected": winner, "results": results, "comparison": comparison,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--lexical", required=True, type=Path)
    parser.add_argument("--neural", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.dataset_root, args.lexical, args.neural, args.output)
