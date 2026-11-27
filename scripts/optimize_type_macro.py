"""Compare lightweight Type improvements on a grouped validation partition."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy import sparse
from scipy.special import expit
import torch
from torch import nn
from src.common.contracts import TYPES
from src.common.dataset import file_sha256, read_csv, verify_release
from src.type_classification.features import dataset_rows, load_features


def f1_columns(labels, predicted):
    matched = (labels & predicted).sum(axis=0)
    total = labels.sum(axis=0) + predicted.sum(axis=0)
    return 2 * matched / np.maximum(total, 1)


def calibrate(labels, probabilities):
    cuts = []
    for target, score in zip(labels.T, probabilities.T):
        order = np.argsort(-score, kind="stable")
        sorted_score = score[order]
        if not target.any():
            cuts.append(float(np.nextafter(sorted_score[0], np.inf)))
            continue
        ends = np.r_[np.flatnonzero(sorted_score[:-1] != sorted_score[1:]), len(order) - 1]
        f1 = 2 * np.cumsum(target[order])[ends] / (ends + 1 + target.sum())
        cuts.append(float(sorted_score[ends[f1.argmax()]]))
    return np.asarray(cuts)


def embeddings(data, interaction=False):
    keep = data["content_mask"].float().unsqueeze(-1)
    title, chunks = data["title"].float(), data["content"].float()
    pooled = (chunks * keep).sum(1) / keep.sum(1).clamp_min(1)
    features = [title, pooled]
    if interaction:
        similarity = (
            (chunks * title[:, None]).sum(-1).masked_fill(~keep.squeeze(-1).bool(), -torch.inf)
        )
        closest = chunks[torch.arange(len(title)), similarity.argmax(1)]
        closest = closest * keep.any(1)
        features.extend([(title - pooled).abs(), (title - closest).abs(), title * closest])
    return torch.cat(features, dim=1)


def train_mlp(
    train,
    target,
    val,
    labels,
    calibration,
    seed,
    power,
    device,
    epochs,
    hierarchical=False,
    sample_weight=None,
    soft_f1_weight=0.0,
):
    torch.manual_seed(seed)
    network = nn.Sequential(
        nn.Linear(train.shape[1], 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, len(TYPES) + int(hierarchical)),
    ).to(device)
    pos = target.sum(0)
    detection = target.amax(dim=1)
    population = detection.sum() if hierarchical else len(target)
    weights = ((population - pos) / pos.clamp_min(1)).pow(power).clamp(max=20)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weights, reduction="none")
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.001, weight_decay=0.0001)
    best, checkpoint, probabilities, best_epoch = -1.0, None, None, 0
    for epoch in range(1, epochs + 1):
        network.train()
        for idx in torch.randperm(len(train), device=device).split(256):
            optimizer.zero_grad(set_to_none=True)
            output = network(train[idx])
            raw = loss_fn(output[:, : len(TYPES)], target[idx]).mean(1)
            if hierarchical:
                active = detection[idx]
                loss = (raw * active).sum() / active.sum().clamp_min(1)
                loss += nn.functional.binary_cross_entropy_with_logits(output[:, -1], active)
            else:
                if sample_weight is None:
                    loss = raw.mean()
                else:
                    weight = sample_weight[idx]
                    loss = (raw * weight).sum() / weight.sum()
            if soft_f1_weight:
                truth = target[idx]
                prob = output[:, : len(TYPES)].sigmoid()
                supported = truth.sum(0) > 0
                numerator = 2 * (truth * prob).sum(0)
                denominator = truth.sum(0) + prob.sum(0)
                per_type = 1 - numerator / denominator.clamp_min(1e-6)
                loss = loss + soft_f1_weight * (
                    per_type * supported
                ).sum() / supported.sum().clamp_min(1)
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.inference_mode():
            scores = network(val).sigmoid()
            if hierarchical:
                scores = scores[:, : len(TYPES)] * scores[:, -1:]
            prob = scores.cpu().numpy().astype(np.float64)
        cut = calibrate(labels[calibration], prob[calibration])
        score = f1_columns(labels[calibration], prob[calibration] >= cut).mean()
        if score > best:
            best, probabilities, best_epoch = score, prob, epoch
            checkpoint = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
        if epoch - best_epoch >= 5:
            break
    return probabilities, checkpoint, best_epoch


def fit_lexical(train_titles, val_titles, labels, output):
    vectorizers = [
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            min_df=3,
            max_features=120000,
            sublinear_tf=True,
            dtype=np.float32,
        ),
        TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True, dtype=np.float32
        ),
    ]
    train = sparse.hstack([v.fit_transform(train_titles) for v in vectorizers], format="csr")
    valid = sparse.hstack([v.transform(val_titles) for v in vectorizers], format="csr")
    outputs = {}
    for strength in (1, 4):
        estimators = [
            LogisticRegression(
                C=strength, class_weight="balanced", solver="liblinear", max_iter=300
            ).fit(train, column)
            for column in labels.T
        ]
        name = f"tfidf-{strength}"
        outputs[name] = np.column_stack([model.predict_proba(valid)[:, 1] for model in estimators])
        joblib.dump((vectorizers, estimators), output / f"{name}.joblib", compress=3)
        print(f"Finished {name}", flush=True)
    return outputs


def reuse_lexical(folder, val_titles):
    outputs = {}
    for strength in (1, 4):
        name = f"tfidf-{strength}"
        vectorizers, estimators = joblib.load(folder / f"{name}.joblib")
        valid = sparse.hstack([v.transform(val_titles) for v in vectorizers], format="csr")
        outputs[name] = np.column_stack([model.predict_proba(valid)[:, 1] for model in estimators])
    return outputs


def run(args):
    verify_release(args.dataset_root)
    torch.set_num_threads(4)
    started = perf_counter()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    train_ids, train_data = load_features(args.dataset_root, "train", args.text_cache)
    valid_ids, val_data = load_features(args.dataset_root, "validation", args.text_cache)
    val_rows = dataset_rows(args.dataset_root, "validation")
    train_rows = dataset_rows(args.dataset_root, "train")
    assert train_ids == [r["article_id"] for r in train_rows]
    assert valid_ids == [r["article_id"] for r in val_rows]
    membership = read_csv(args.dataset_root / "splits/validation.csv")
    assert valid_ids == [r["article_id"] for r in membership]
    calibration = np.asarray(
        [
            int(
                hashlib.sha256(("type-opt-v1:" + r["leakage_group_id"]).encode()).hexdigest()[:8],
                16,
            )
            % 10
            < 4
            for r in membership
        ]
    )
    select = ~calibration
    labels = val_data["types"].numpy().astype(bool)
    y_train = train_data["types"].numpy().astype(bool)
    if min(labels[calibration].sum(0).min(), labels[select].sum(0).min()) < 10:
        raise ValueError("Grouped split underrepresents a Type label")
    results = []
    probabilities = {}

    def record(name, prob, thresholds=None):
        cuts = (
            calibrate(labels[calibration], prob[calibration]) if thresholds is None else thresholds
        )
        scores = f1_columns(labels[select], prob[select] >= cuts)
        results.append(
            {
                "name": name,
                "selection_macro_f1": float(scores.mean()),
                "selection_per_type": dict(zip(TYPES, scores.tolist())),
                "thresholds": cuts.tolist(),
            }
        )
        return cuts

    locked = json.loads((ROOT / "results/advanced-type-final/frozen_shortlist.json").read_text())
    baseline = []
    for item in locked["runs"]:
        if item["experiment"] != "T3.1c":
            continue
        with (ROOT / "results" / item["run_id"] / "predictions.jsonl").open(
            encoding="utf-8"
        ) as stream:
            rows = [json.loads(line) for line in stream]
        assert valid_ids == [r["article_id"] for r in rows]
        prob = expit(np.asarray([r["logits"]["types"] for r in rows]))
        cfg = json.loads((ROOT / item["thresholds"]).read_text())
        record(f"old-locked-{item['seed']}", prob, np.asarray([cfg["types"][t] for t in TYPES]))
        record(f"old-recalibrated-{item['seed']}", prob)
        baseline.append(prob)
    assert len(baseline) == 3
    probabilities["old-seed-ensemble"] = np.mean(baseline, axis=0)
    record("old-seed-ensemble", probabilities["old-seed-ensemble"])
    print(
        f"Grouped validation: {calibration.sum()} calibration, {select.sum()} selection", flush=True
    )
    print(f"Existing ensemble: {results[-1]['selection_macro_f1']:.4f}", flush=True)

    device = torch.device(args.device)
    x_train = embeddings(train_data, args.interaction).to(device)
    x_valid = embeddings(val_data, args.interaction).to(device)
    target = train_data["types"].to(device)
    prefix = "hierarchical" if args.hierarchical else "interaction" if args.interaction else "mlp"
    if args.soft_f1_weight:
        prefix = f"softf1-{args.soft_f1_weight:g}-{prefix}"
    sample_weight = None
    if args.source_weight:
        source_counts = Counter(row["source"] for row in train_rows)
        weight = np.asarray(
            [1 / source_counts[r["source"]] ** args.source_weight for r in train_rows]
        )
        weight = np.clip(weight / weight.mean(), 0.3, 4.0)
        sample_weight = torch.as_tensor(weight, dtype=torch.float32, device=device)
        prefix = f"source-{args.source_weight:g}-{prefix}"
    for power in (
        (0.0, 0.5)
        if (args.interaction or args.hierarchical or args.source_weight or args.soft_f1_weight)
        else (0.0, 0.5, 1.0)
    ):
        runs = []
        for seed in (42, 123, 2026):
            name = f"{prefix}-{power:g}-{seed}"
            prob, state, epoch = train_mlp(
                x_train,
                target,
                x_valid,
                labels,
                calibration,
                seed,
                power,
                device,
                args.epochs,
                args.hierarchical,
                sample_weight,
                args.soft_f1_weight,
            )
            record(name, prob)
            runs.append(prob)
            torch.save(
                {
                    "state_dict": state,
                    "seed": seed,
                    "positive_weight_power": power,
                    "hierarchical": args.hierarchical,
                    "source_weight": args.source_weight,
                    "soft_f1_weight": args.soft_f1_weight,
                    "best_epoch": epoch,
                    "thresholds": results[-1]["thresholds"],
                },
                output / f"{name}.pt",
            )
            print(f"{name}: selection macro-F1 {results[-1]['selection_macro_f1']:.4f}", flush=True)
        name = f"{prefix}-{power:g}-ensemble"
        probabilities[name] = np.mean(runs, axis=0)
        record(name, probabilities[name])

    val_titles = [r["title"] for r in val_rows]
    if args.reuse_lexical:
        prior = json.loads((args.reuse_lexical / "results.json").read_text())
        if prior["split_sha256"] != file_sha256(
            args.dataset_root / "split_assignments.csv"
        ) or prior["text_cache_settings"] != json.loads(
            (args.text_cache / "settings.json").read_text()
        ):
            raise ValueError("Lexical models belong to a different dataset or cache")
        lexical = reuse_lexical(args.reuse_lexical, val_titles)
    else:
        lexical = fit_lexical([r["title"] for r in train_rows], val_titles, y_train, output)
    for name, prob in lexical.items():
        record(name, prob)
    for name, semantic in probabilities.items():
        candidates = [
            (lex_name, weight, (1 - weight) * semantic + weight * lex)
            for lex_name, lex in lexical.items()
            for weight in (0.25, 0.5, 0.75)
        ]
        lex_name, weight, prob = max(
            candidates,
            key=lambda p: f1_columns(
                labels[calibration],
                p[2][calibration] >= calibrate(labels[calibration], p[2][calibration]),
            ).mean(),
        )
        record(f"{name}+{lex_name}@{weight:g}", prob)
        np.save(output / f"fusion-{name}.npy", prob)
    results.sort(key=lambda row: -row["selection_macro_f1"])
    with (output / "validation_partition.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["article_id", "leakage_group_id", "partition"])
        writer.writerows(
            (r["article_id"], r["leakage_group_id"], "calibration" if c else "selection")
            for r, c in zip(membership, calibration)
        )
    (output / "results.json").write_text(
        json.dumps(
            {
                "label_origin": "pseudo",
                "selection_rows": int(select.sum()),
                "calibration_rows": int(calibration.sum()),
                "split_sha256": file_sha256(args.dataset_root / "split_assignments.csv"),
                "text_cache_settings": json.loads((args.text_cache / "settings.json").read_text()),
                "seconds": perf_counter() - started,
                "runs": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(results[:5], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--interaction", action="store_true")
    parser.add_argument("--hierarchical", action="store_true")
    parser.add_argument("--source-weight", type=float, default=0)
    parser.add_argument("--soft-f1-weight", type=float, default=0)
    parser.add_argument("--reuse-lexical", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 0 <= args.source_weight <= 1 or (args.source_weight and args.hierarchical):
        parser.error("Source weighting must be within [0, 1] and is only available for flat Type")
    if not 0 <= args.soft_f1_weight <= 1 or (args.soft_f1_weight and args.hierarchical):
        parser.error("Soft F1 weight must be within [0, 1] and is only available for flat Type")
    run(args)
