"""Fit Type v2 lexical comparisons using train and validation only."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from scripts.finetune_type import body_text
from scripts.optimize_type_macro import calibrate, f1_columns
from scripts.train_type_lexical_context import surface
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import dataset_rows


BASELINE = "svm-focus"


def body_view(row, mode):
    focused = body_text(row, focus=True)
    if mode == "focus-tail":
        words = row["content"].split()
        if len(words) > 140:
            focused += " " + " ".join(words[-80:])
    return focused


def feature_matrix(title, body=None, structure=None):
    if body is None:
        return title
    return sparse.hstack([title, body * 0.5, structure], format="csr", dtype=np.float32)


def evaluate_scores(model, matrix):
    if model["classifier"] == "svm":
        return expit(np.column_stack([head.decision_function(matrix) for head in model["heads"]]))
    scores = np.column_stack([head.predict_proba(matrix)[:, 1] for head in model["heads"]])
    if model["detection_head"] is not None:
        scores *= model["detection_head"].predict_proba(matrix)[:, 1, None]
    return scores


def predict(model, rows):
    title = model["title_vectorizer"].transform([row["title"] for row in rows])
    body, structure = None, None
    if model["body_vectorizer"] is not None:
        body = model["body_vectorizer"].transform([body_view(row, model["body_mode"]) for row in rows])
        structure = sparse.csr_matrix(model["scaler"].transform(surface(rows))) * 0.1
    return evaluate_scores(model, feature_matrix(title, body, structure))


def targets(rows):
    return np.asarray([[int(row[f"type_{name}"]) for name in TYPES] for row in rows], dtype=bool)


def run(root, out):
    release = verify_release(root)
    if release["dataset_version"] != "2.0":
        raise ValueError("Expected the v2 release")
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    train, val = (dataset_rows(root, split) for split in ("train", "validation"))
    partition_file = root / "validation_partition.csv"
    partition = read_csv(partition_file)
    ids = [row["article_id"] for row in val]
    if ids != [row["article_id"] for row in partition]:
        raise ValueError("Validation partition IDs differ")
    cal = np.asarray([row["partition"] == "calibration" for row in partition])
    y_train, y_val = targets(train), targets(val)
    y_det = y_train.any(axis=1)
    title_vocab = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3,
                                 max_features=100000, sublinear_tf=True, dtype=np.float32)
    matrices = (
        title_vocab.fit_transform([row["title"] for row in train]),
        title_vocab.transform([row["title"] for row in val]),
    )
    surface_train = surface(train)
    scale = StandardScaler().fit(surface_train)
    structures = tuple(sparse.csr_matrix(scale.transform(data)) * 0.1
                       for data in (surface_train, surface(val)))
    results = {}
    best = None
    fingerprint = {
        "dataset_version": "2.0", "target_origin": "pseudo",
        "data_sha256": file_sha256(root / "data.csv"),
        "split_sha256": file_sha256(root / "split_assignments.csv"),
        "partition_sha256": file_sha256(partition_file),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "training_code_sha256": file_sha256(Path(__file__)),
    }

    def compare(name, x, v, *, classifier="svm", body_vocab=None, body_mode=None, conditional=False):
        nonlocal best
        print(f"Fitting {name}", flush=True)

        def fit(matrix, labels):
            if classifier == "svm":
                head = LinearSVC(C=0.25, class_weight="balanced", dual=True, max_iter=3000, random_state=42)
            else:
                head = LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced",
                                          max_iter=300, random_state=42)
            return head.fit(matrix, labels)

        x_types = x[y_det] if conditional else x
        y_types = y_train[y_det] if conditional else y_train
        payload = {
            "classifier": classifier, "heads": [fit(x_types, col) for col in y_types.T],
            "detection_head": fit(x, y_det) if conditional else None,
            "title_vectorizer": title_vocab, "body_vectorizer": body_vocab, "body_mode": body_mode,
            "scaler": scale if body_vocab is not None else None,
        }
        values = evaluate_scores(payload, v)
        cuts = calibrate(y_val[cal], values[cal])
        per_label = f1_columns(y_val[~cal], values[~cal] >= cuts)
        results[name] = {
            "selection_macro_f1": float(per_label.mean()),
            "selection_per_label_f1": dict(zip(TYPES, per_label.tolist())),
            "thresholds": cuts.tolist(), "classifier": classifier, "body_mode": body_mode,
            "conditional": conditional, "seed": 42,
        }
        folder = out / name
        folder.mkdir()
        np.savez(folder / "validation.npz", ids=ids, probabilities=values)
        (folder / "metrics.json").write_text(json.dumps(results[name], indent=2), encoding="utf-8")
        if best is None or results[name]["selection_macro_f1"] > results[best]["selection_macro_f1"]:
            former = best
            best = name
            if former is not None and former != BASELINE:
                (out / former / "model.joblib").unlink(missing_ok=True)
        if name in {BASELINE, best}:
            joblib.dump(payload, folder / "model.joblib", compress=3)
        print(json.dumps({"run": name, **results[name]}), flush=True)

    for body_mode in ("focus", "focus-tail"):
        body_vocab = TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=100000,
                                    sublinear_tf=True, dtype=np.float32)
        fit_body = body_vocab.fit_transform([body_view(row, body_mode) for row in train])
        val_body = body_vocab.transform([body_view(row, body_mode) for row in val])
        x, v = (feature_matrix(title, body, structure) for title, body, structure
                in zip(matrices, (fit_body, val_body), structures))
        del fit_body, val_body
        if body_mode == "focus":
            compare(BASELINE, x, v, body_vocab=body_vocab, body_mode=body_mode)
            compare("logistic-focus", x, v, classifier="logistic", body_vocab=body_vocab, body_mode=body_mode)
            compare("conditional-logistic", x, v, classifier="logistic", body_vocab=body_vocab,
                    body_mode=body_mode, conditional=True)
        else:
            compare("svm-focus-tail", x, v, body_vocab=body_vocab, body_mode=body_mode)
        del x, v
    compare("svm-title", *matrices)
    for name in {BASELINE, best}:
        model_path = out / name / "model.joblib"
        results[name]["model_sha256"] = file_sha256(model_path)
        results[name]["validation_sha256"] = file_sha256(out / name / "validation.npz")
    frozen = {**fingerprint, "baseline": BASELINE, "selected": best, "results": results,
              "selection_rows": int((~cal).sum()), "calibration_rows": int(cal.sum()),
              "seconds": round(perf_counter()-start, 1)}
    (out / "selection_frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(f"Selected on validation: {best}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.dataset_root, args.output)
