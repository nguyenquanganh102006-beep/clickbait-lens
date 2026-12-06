"""Run a train-only lexical shortlist and misleading Type reranker on v2."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from scripts.finetune_type import body_text
from scripts.optimize_type_macro import calibrate
from scripts.run_type_v2_lexical import targets
from scripts.score_type_v2_round import (
    bagged_thresholds, group_bootstrap, metrics, saved_scores, write_json,
)
from scripts.train_type_lexical_context import surface
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import dataset_rows


def gate_scores(titles, bodies, truth, fit, evaluation):
    matrices = []
    for texts, settings, scale in (
        (titles, {"analyzer": "char", "ngram_range": (2, 5), "min_df": 3}, 1),
        (bodies, {"ngram_range": (1, 2), "min_df": 4}, 0.5),
    ):
        vectorizer = TfidfVectorizer(
            **settings, max_features=100000, sublinear_tf=True, dtype=np.float32,
        )
        training = vectorizer.fit_transform(texts[fit])
        held_out = vectorizer.transform(texts[evaluation])
        matrices.append((training * scale, held_out * scale))
    x, unseen = (sparse.hstack(parts, format="csr") for parts in zip(*matrices))
    model = LinearSVC(
        C=0.25, class_weight="balanced", dual=True, max_iter=3000, random_state=42,
    ).fit(x, truth[fit])
    return expit(model.decision_function(unseen))


def run(root, baseline_path, output):
    if verify_release(root)["dataset_version"] != "2.0":
        raise ValueError("Expected the v2 snapshot")
    train, valid = (dataset_rows(root, split) for split in ("train", "validation"))
    rows = train + valid
    ids = [row["article_id"] for row in valid]
    partition_path = root / "validation_partition.csv"
    partition = read_csv(partition_path)
    if ids != [row["article_id"] for row in partition]:
        raise ValueError("Validation partition IDs are out of order")
    cal = np.array([row["partition"] == "calibration" for row in partition])
    sel = np.array([row["partition"] == "selection" for row in partition])
    groups = np.array([row["leakage_group_id"] for row in rows])
    tt, vt = groups[:len(train)], groups[len(train):]
    if not np.all(cal | sel) or set(tt) & set(vt) or set(vt[cal]) & set(vt[sel]):
        raise ValueError("Group overlap or unknown partition")
    titles = np.asarray([row["title"] for row in rows], dtype=object)
    bodies = np.asarray([body_text(row, True) for row in rows], dtype=object)
    labels = targets(rows)
    label = TYPES.index("misleading_presentation")
    train_truth, valid_truth = labels[:len(train), label], labels[len(train):, label]
    oof = np.full(len(train), np.nan)
    for fold, (fit, held_out) in enumerate(GroupKFold(3).split(train, train_truth, tt), 1):
        oof[held_out] = gate_scores(titles, bodies, train_truth, fit, held_out)
        print(f"Gate train fold {fold}: {len(held_out)} held-out articles", flush=True)
    if not np.isfinite(oof).all():
        raise ValueError("Missing train out-of-fold scores")
    gate = gate_scores(
        titles, bodies, train_truth, np.arange(len(train)), np.arange(len(train), len(rows)),
    )
    positives = np.sort(gate[cal & valid_truth])[::-1]
    gate_cut = positives[int(np.ceil(0.8 * len(positives))) - 1]
    shortlist = gate >= gate_cut
    fit_rows = train_truth | (oof >= gate_cut)
    features = surface(rows)
    training = np.column_stack((oof, features[:len(train)]))
    validation = np.column_stack((gate, features[len(train):]))
    reranker = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, random_state=42))
    reranker.fit(training[fit_rows], train_truth[fit_rows])
    ranked = np.full(len(valid), -1.0)
    ranked[shortlist] = reranker.predict_proba(validation[shortlist])[:, 1]
    baseline = saved_scores(baseline_path, ids)
    baseline_cuts = bagged_thresholds(labels[len(train):][cal], baseline[cal], vt[cal])
    candidate = baseline.copy()
    candidate[:, label] = ranked
    cuts = baseline_cuts.copy()
    cuts[label] = max(0, calibrate(
        valid_truth[cal, None], ranked[cal, None],
    )[0])
    valid_labels = labels[len(train):]
    report = {
        "partition_sha256": file_sha256(partition_path),
        "baseline_score_sha256": file_sha256(baseline_path),
        "gate_folds": 3,
        "gate_cut": float(gate_cut),
        "score_kind": "gated_probability_with_excluded_value_minus_one",
        "gate_train_rows": int(fit_rows.sum()),
        "shortlist": {
            name: {
                "rows": int((shortlist & mask).sum()),
                "total": int(mask.sum()),
                "positives_retained": int((shortlist & mask & valid_truth).sum()),
                "positives": int((mask & valid_truth).sum()),
            }
            for name, mask in (("calibration", cal), ("selection", sel))
        },
        "thresholds": cuts.tolist(),
        "baseline": metrics(valid_labels[sel], baseline[sel], baseline_cuts),
        "candidate": metrics(valid_labels[sel], candidate[sel], cuts),
        "paired": group_bootstrap(
            valid_labels[sel], baseline[sel] >= baseline_cuts, candidate[sel] >= cuts, vt[sel],
        ),
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "summary.json", report)
    np.savez_compressed(output / "scores.npz", ids=ids, scores=candidate, shortlist=shortlist)
    print(report["shortlist"], report["candidate"]["per_label"]["misleading_presentation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--baseline-scores", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.dataset_root, args.baseline_scores, args.output)
