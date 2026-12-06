"""Train and select local Detection and Consistency models on the fixed v2 split."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import f1_score

from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import dataset_rows, load_features

FIELDS = ("clickbait_label", "consistency_tc", "consistency_ti", "consistency_ic")
BODY_LIMIT = 2800
CLASSES = ("Consistent", "Inconsistent", "Insufficient Evidence")


def matrix(field, titles, bodies, images):
    if field in {"clickbait_label", "consistency_tc"}:
        return sparse.hstack((titles, bodies * 0.5), format="csr")
    return sparse.hstack((titles if field == "consistency_ti" else bodies * 0.5,
                          sparse.csr_matrix(images * 2)), format="csr")


def decision(model, features):
    values = model.decision_function(features)
    return np.column_stack((np.zeros(len(values)), values)) if values.ndim == 1 else values


def thresholds(scores, truth, classes):
    offsets = np.zeros(len(classes))
    grid = (-8,-5,-3,-2,-1.25,-0.5,-0.25,-0.1,-0.05,0,0.05,0.1,0.25,0.5,1,2,3,5,8)
    for _ in range(3):
        previous = offsets.copy()
        for i in range(1, len(classes)):
            best = None
            for offset in sorted(set(grid) | {float(offsets[i])}, key=lambda v: abs(v - offsets[i])):
                candidate = offsets.copy()
                candidate[i] = offset
                labels = classes[(scores + candidate).argmax(axis=1)]
                f1 = f1_score(truth, labels, labels=classes, average="macro", zero_division=0)
                if not best or f1 > best[0]:
                    best = (f1, offset)
            offsets[i] = best[1]
        if np.array_equal(previous, offsets):
            break
    return offsets


def train(dataset, image_cache, output):
    verify_release(dataset)
    train, valid = (dataset_rows(dataset, split) for split in ("train", "validation"))
    partition_path = dataset / "validation_partition.csv"
    partition = read_csv(partition_path)
    if [row["article_id"] for row in valid] != [row["article_id"] for row in partition]:
        raise ValueError("Wrong validation partition order")
    calibration = np.array([row["partition"] == "calibration" for row in partition])
    selection = np.array([row["partition"] == "selection" for row in partition])
    if not calibration.any() or not selection.any() or not np.all(calibration | selection):
        raise ValueError("Invalid validation partition")
    vectorizers = {
        "title": TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4,
                                 max_features=80000, sublinear_tf=True, dtype=np.float32),
        "body": TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=90000,
                                sublinear_tf=True, dtype=np.float32),
    }
    features = []
    for i, rows in enumerate((train, valid)):
        text = [(vector.fit_transform if i == 0 else vector.transform)(
            [row[field] if field == "title" else row[field][:BODY_LIMIT] for row in rows])
            for field, vector in (("title", vectorizers["title"]), ("content", vectorizers["body"]))]
        ids, cached = load_features(dataset, "validation" if i else "train", None, image_cache)
        if ids != [row["article_id"] for row in rows] or not cached["image_mask"].all():
            raise ValueError("Image rows do not match the release")
        features.append((*text, cached["image"].numpy().astype(np.float32)))
        print(f"Prepared {len(rows)} rows", flush=True)
    models, report = {}, {}
    for field in FIELDS:
        expected = ("0", "1") if field == "clickbait_label" else CLASSES
        y = [row[field] for row in train]
        truth = np.asarray([row[field] for row in valid])
        training, evaluation = (matrix(field, *inputs) for inputs in features)
        freq = {label: y.count(label) for label in expected}
        weights = {label: (len(y) / (len(expected) * count)) ** 0.5
                   for label, count in freq.items() if count}
        samples = np.asarray([weights[label] for label in y])
        candidates = {
            "ridge": RidgeClassifier(alpha=5, solver="lsqr", max_iter=60, tol=0.003),
            "sgd": SGDClassifier(loss="log_loss", alpha=0.0001,
                                 random_state=42, max_iter=40, tol=0.001),
        }
        if field == "clickbait_label":
            candidates["logistic"] = LogisticRegression(
                solver="liblinear", C=1, random_state=42, max_iter=80,
            )
        results, bundles = {}, {}
        for name, model in candidates.items():
            model.fit(training, y, sample_weight=samples)
            scores = decision(model, evaluation)
            offsets = thresholds(scores[calibration], truth[calibration], model.classes_)
            predictions = model.classes_[(scores[selection] + offsets).argmax(axis=1)]
            results[name] = {
                "macro_f1": f1_score(truth[selection], predictions, labels=expected,
                                     average="macro", zero_division=0),
                "per_class_f1": dict(zip(expected, f1_score(
                    truth[selection], predictions, labels=expected, average=None, zero_division=0).tolist())),
            }
            bundles[name] = (model, offsets)
            print(field, name, results[name], flush=True)
        selected = max(results, key=lambda name: results[name]["macro_f1"])
        models[field] = bundles[selected]
        report[field] = {"selected": selected, "candidates": results,
                         "selection_support": {label: int((truth[selection] == label).sum()) for label in expected}}
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump({"vectorizers": vectorizers, "models": models}, output / "models.joblib", compress=3)
    (output / "metrics.json").write_text(json.dumps({
        "split_sha256": file_sha256(dataset / "split_assignments.csv"),
        "train_rows": len(train), "validation_rows": len(valid),
        "calibration_rows": int(calibration.sum()), "selection_rows": int(selection.sum()),
        "partition_sha256": file_sha256(partition_path), "models": report,
        "image_cache": json.loads((image_cache / "settings.json").read_text()),
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--image-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train(args.dataset, args.image_cache, args.output)
