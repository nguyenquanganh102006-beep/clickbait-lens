"""Test nonlinear tree ensembles on cached text and image representations."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from scripts.optimize_type_macro import calibrate, f1_columns
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import load_features


def input_features(data):
    title = data["title"].numpy().astype(np.float32)
    chunks = data["content"].numpy().astype(np.float32)
    mask = data["content_mask"].numpy().astype(bool)
    title_similarity = np.einsum("bd,bkd->bk", title, chunks)
    nearest = chunks[np.arange(len(title)), np.where(mask, title_similarity, -np.inf).argmax(1)]
    nearest *= mask.any(1, keepdims=True)
    average = (chunks * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True).clip(min=1)
    features = [
        title,
        average,
        np.abs(title - nearest),
        np.where(mask, title_similarity, 0),
        mask.sum(1, keepdims=True),
    ]
    return np.concatenate(features, axis=1).astype(np.float32)


def run(args):
    verify_release(args.dataset_root)
    _, train = load_features(args.dataset_root, "train", args.text_cache, args.image_cache)
    ids, validation = load_features(
        args.dataset_root, "validation", args.text_cache, args.image_cache
    )
    partition = read_csv(args.partition)
    if ids != [row["article_id"] for row in partition]:
        raise ValueError("Partition does not match validation cache")
    cal = np.asarray([row["partition"] == "calibration" for row in partition])
    y_train = train["types"].numpy().astype(bool)
    y_valid = validation["types"].numpy().astype(bool)
    x_train, x_valid = input_features(train), input_features(validation)
    results = []
    args.output.mkdir(parents=True, exist_ok=False)
    best_cal = -1
    for images, balancing in [(False, None), (False, "balanced"), (True, None), (True, "balanced")]:
        # Joint splits share information across the output labels.
        x = np.column_stack([x_train, train["image"].numpy()]) if images else x_train
        v = np.column_stack([x_valid, validation["image"].numpy()]) if images else x_valid
        model = ExtraTreesClassifier(
            n_estimators=160,
            min_samples_leaf=8,
            max_features=0.10,
            class_weight=balancing,
            random_state=42,
            n_jobs=4,
        )
        model.fit(x, y_train)
        score = np.column_stack([p[:, 1] for p in model.predict_proba(v)])
        cuts = calibrate(y_valid[cal], score[cal])
        calibration_f1 = f1_columns(y_valid[cal], score[cal] >= cuts).mean()
        f1 = f1_columns(y_valid[~cal], score[~cal] >= cuts)
        row = {
            "images": images,
            "min_samples_leaf": 8,
            "class_weight": balancing,
            "thresholds": cuts.tolist(),
            "calibration_macro_f1": float(calibration_f1),
            "selection_macro_f1": float(f1.mean()),
            "selection_per_label": dict(zip(TYPES, f1.tolist())),
        }
        results.append(row)
        print(json.dumps(row), flush=True)
        if calibration_f1 > best_cal:
            best_cal = calibration_f1
            np.savez(args.output / "validation.npz", ids=ids, probabilities=score)
            joblib.dump({"model": model, "config": row}, args.output / "model.joblib", compress=3)
    report = {
        "split": "validation_selection",
        "label_origin": "pseudo",
        "partition_sha256": file_sha256(args.partition),
        "winner": max(results, key=lambda r: r["calibration_macro_f1"]),
        "runs": results,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("dataset-root", "partition", "text-cache", "image-cache", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    run(parser.parse_args())
