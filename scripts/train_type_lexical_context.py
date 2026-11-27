"""Compare lexical context and title/body overlap features for Type classification."""

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

from scripts.finetune_type import body_text
from scripts.optimize_type_macro import calibrate, f1_columns
from src.common.contracts import TYPES
from src.common.dataset import read_csv, verify_release
from src.type_classification.features import dataset_rows


def surface(rows):
    number = re.compile(r"\d+(?:[.,]\d+)*")
    token = re.compile(r"\w{3,}")
    features = []
    for row in rows:
        title, body = row["title"], row["content"]
        evidence = body_text(row, focus=True)
        title_tokens = set(token.findall(title.casefold()))
        full_tokens = set(token.findall(body.casefold()))
        evidence_tokens = set(token.findall(evidence.casefold()))
        title_numbers, body_numbers = set(number.findall(title)), set(number.findall(body))
        features.append(
            [
                np.log1p(len(title)),
                np.log1p(len(body)),
                title.count("?"),
                title.count("!"),
                sum(ch.isupper() for ch in title) / max(1, len(title)),
                len(title_tokens - full_tokens) / max(1, len(title_tokens)),
                len(title_tokens - evidence_tokens) / max(1, len(title_tokens)),
                len(title_numbers),
                len(title_numbers - body_numbers),
                len(set(number.findall(evidence))),
                title.count('"') + title.count("“"),
                np.log1p(body.count("\n")),
                title.count("…") + title.count("..."),
            ]
        )
    return np.asarray(features, dtype=np.float32)


def run(root, partition_path, output):
    verify_release(root)
    train, valid = (dataset_rows(root, split) for split in ("train", "validation"))
    partition = read_csv(partition_path)
    ids = [r["article_id"] for r in valid]
    if ids != [r["article_id"] for r in partition]:
        raise ValueError("Partition alignment mismatch")
    calibration = np.asarray([r["partition"] == "calibration" for r in partition])
    labels = [
        np.asarray([[int(r["type_" + t]) for t in TYPES] for r in rows], dtype=bool)
        for rows in (train, valid)
    ]
    title_vectors = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=3,
        max_features=100000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    body_vectors = TfidfVectorizer(
        ngram_range=(1, 2), min_df=4, max_features=100000, sublinear_tf=True, dtype=np.float32
    )
    scales = StandardScaler().fit(surface(train))
    titles = [
        title_vectors.fit_transform([r["title"] for r in train]),
        title_vectors.transform([r["title"] for r in valid]),
    ]
    bodies = [
        body_vectors.fit_transform([body_text(r, focus=True) for r in train]),
        body_vectors.transform([body_text(r, focus=True) for r in valid]),
    ]
    structure = [
        sparse.csr_matrix(scales.transform(surface(rows))) * 0.1 for rows in (train, valid)
    ]
    output.mkdir(parents=True, exist_ok=False)
    candidates = []
    best_calibration = -1.0
    for body_weight in (0.0, 0.5, 1.0):
        x, v = [
            sparse.hstack([a, b * body_weight, c], format="csr")
            for a, b, c in zip(titles, bodies, structure)
        ]
        for strength in (0.25, 1.0, 4.0):
            classifiers = [
                LinearSVC(
                    C=strength, class_weight="balanced", dual=True, random_state=42, max_iter=3000
                ).fit(x, y)
                for y in labels[0].T
            ]
            probs = expit(np.column_stack([clf.decision_function(v) for clf in classifiers]))
            cuts = calibrate(labels[1][calibration], probs[calibration])
            calibration_score = f1_columns(
                labels[1][calibration], probs[calibration] >= cuts
            ).mean()
            selection_scores = f1_columns(labels[1][~calibration], probs[~calibration] >= cuts)
            result = {
                "C": strength,
                "body_weight": body_weight,
                "calibration_macro_f1": float(calibration_score),
                "selection_macro_f1": float(selection_scores.mean()),
                "selection_per_label": dict(zip(TYPES, selection_scores.tolist())),
                "thresholds": cuts.tolist(),
            }
            print(json.dumps(result), flush=True)
            candidates.append(result)
            if calibration_score > best_calibration:
                best_calibration = calibration_score
                np.savez(output / "validation.npz", ids=ids, probabilities=probs)
                joblib.dump(
                    {
                        "title": title_vectors,
                        "body": body_vectors,
                        "scale": scales,
                        "classifiers": classifiers,
                        "config": result,
                    },
                    output / "model.joblib",
                    compress=3,
                )
    best = max(candidates, key=lambda result: result["calibration_macro_f1"])
    (output / "metrics.json").write_text(
        json.dumps(
            {
                "split": "validation_selection",
                "label_origin": "pseudo",
                "winner": best,
                "candidates": candidates,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", required=True, type=Path)
    p.add_argument("--partition", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    run(args.dataset_root, args.partition, args.output)
