"""Validation-only screening for the advanced Type experiments."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

from scripts.validate_research_dataset import validate
from src.common.contracts import TYPES, prediction_record, write_predictions
from src.common.dataset import file_sha256
from src.common.runtime import (
    log_event,
    new_run,
    save_checkpoint,
    load_checkpoint,
    seed_everything,
    write_json,
)
from src.type_classification.advanced import (
    AdvancedTypeModel,
    EXPERIMENTS,
    IMAGE_MODALITIES,
    conditional_graph,
)
from src.type_classification.features import load_features


def batches(data, order, size, device):
    for indexes in order.split(size):
        yield {k: value[indexes].to(device) for k, value in data.items()}


@torch.inference_mode()
def predict(model, data, size, device):
    model.eval()
    outputs = {}
    for batch in batches(data, torch.arange(len(data["types"])), size, device):
        for field, values in model(batch).items():
            outputs.setdefault(field, []).append(values.cpu())
    return {k: torch.cat(v) for k, v in outputs.items()}


def thresholds(y, p):
    candidates = sorted(np.arange(5, 100, 5) / 100, key=lambda t: (abs(t - 0.5), t))
    return [
        (
            float(max(candidates, key=lambda t: f1_score(col, prob >= t, zero_division=0)))
            if np.unique(col).size == 2
            else 0.5
        )
        for col, prob in zip(y.T, p.T)
    ]


def metrics(output, data, type_t, det_t):
    y = data["types"].numpy()
    p = output["types"].sigmoid().numpy()
    predicted = p >= type_t
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, zero_division=0)
    ap = [float(average_precision_score(yi, pi)) if yi.any() else None for yi, pi in zip(y.T, p.T)]
    result = {
        "macro_f1": float(f1.mean()),
        "micro_f1": float(f1_score(y, predicted, average="micro", zero_division=0)),
        "hamming": float((y != predicted).mean()),
        "exact_match": float((y == predicted).all(axis=1).mean()),
        "macro_auprc": (
            float(np.mean([v for v in ap if v is not None]))
            if any(v is not None for v in ap)
            else None
        ),
        "per_label": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
                "average_precision": ap[i],
            }
            for i, name in enumerate(TYPES)
        },
    }
    if "detection" in output:
        det = output["detection"].sigmoid().numpy()
        det_y = data["detection"].numpy()
        result.update(
            {
                "detection_f1": float(f1_score(det_y, det >= det_t, zero_division=0)),
                "detection_auprc": (
                    float(average_precision_score(det_y, det)) if det_y.any() else None
                ),
                "lvr_binary": float(((det < det_t) & predicted.any(axis=1)).mean()),
                "lvr_probability": float((p > det[:, None]).any(axis=1).mean()),
            }
        )
    return result


def fit(args, experiment, train, valid, ids, graph):
    seed_everything(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    config = {
        "task": "type_classification",
        "run_mode": "advanced-validation-screening",
        "seed": args.seed,
        "split_seed": 20261124,
        "experiment": experiment,
        "model": {"name": experiment.lower().replace(".", "-"), "hidden": 256},
        "training": {
            "epochs": args.epochs,
            "patience": 4,
            "batch_size": args.batch_size,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
        },
        "caches": {
            "text": json.loads((args.text_cache / "settings.json").read_text()),
            "image": (
                json.loads((args.image_cache / "settings.json").read_text())
                if args.image_cache
                else None
            ),
        },
    }
    run_id, folder, meta = new_run(config, args.output)
    resultdir = args.output / "results" / run_id
    checkpoint = args.output / "checkpoints" / run_id / "best.pt"
    meta.update(
        {
            "dataset_version": "1.0",
            "dataset_manifest_sha256": file_sha256(args.dataset_root / "manifest.json"),
            "split_assignments_sha256": file_sha256(args.dataset_root / "split_assignments.csv"),
            "label_schema_sha256": file_sha256(args.dataset_root / "label_schema.json"),
            "label_origin": "pseudo",
            "official_benchmark": False,
            "device": str(args.device),
            "train_rows": len(train["types"]),
            "validation_rows": len(ids),
        }
    )
    write_json(folder / "run.json", meta)
    model = AdvancedTypeModel(
        experiment,
        train["title"].shape[-1],
        train["image"].shape[-1] if "image" in train else 0,
        train["content"].shape[1],
        graph,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    best, best_epoch = -1.0, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for batch in batches(
            train,
            torch.randperm(len(train["types"]), generator=generator),
            args.batch_size,
            args.device,
        ):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(batch, model(batch))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch["types"])
        output = predict(model, valid, args.batch_size, args.device)
        score = f1_score(
            valid["types"], output["types"].sigmoid() >= 0.5, average="macro", zero_division=0
        )
        log_event(
            folder / "events.jsonl",
            event="epoch",
            step=epoch,
            loss=total / len(train["types"]),
            validation_macro_f1=float(score),
        )
        print(f"{experiment} seed={args.seed} epoch={epoch} val_macro_f1={score:.4f}", flush=True)
        if score > best:
            best, best_epoch = score, epoch
            best_output = output
            save_checkpoint(checkpoint, model, optimizer, metadata=meta, step=epoch, config=config)
        if epoch - best_epoch >= 4:
            break
    type_t = thresholds(valid["types"].numpy(), best_output["types"].sigmoid().numpy())
    det_t = (
        thresholds(
            valid["detection"].numpy()[:, None], best_output["detection"].sigmoid().numpy()[:, None]
        )[0]
        if "detection" in best_output
        else 0.5
    )
    elapsed = time.perf_counter() - started
    report = {
        "run_id": run_id,
        "experiment": experiment,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "split": "validation",
        "label_origin": "pseudo",
        "official_benchmark": False,
        "train_rows": len(train["types"]),
        "validation_rows": len(ids),
        "seconds": elapsed,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "fixed_0_5": metrics(best_output, valid, [0.5] * 5, 0.5),
        "tuned_on_validation": metrics(best_output, valid, type_t, det_t),
    }
    if EXPERIMENTS[experiment][0] in IMAGE_MODALITIES:
        load_checkpoint(
            checkpoint,
            model,
            expected_split_sha256=meta["split_assignments_sha256"],
            expected_schema_sha256=meta["label_schema_sha256"],
        )
        ablation = {}
        shuffled = torch.randperm(len(ids), generator=torch.Generator().manual_seed(args.seed))
        for name, changed in {
            "image_removed": {"image_mask": torch.zeros_like(valid["image_mask"])},
            "image_shuffled": {
                "image": valid["image"][shuffled],
                "image_mask": valid["image_mask"][shuffled],
            },
        }.items():
            scores = predict(model, {**valid, **changed}, args.batch_size, args.device)
            ablation[name] = metrics(scores, valid, type_t, det_t)
        report["validation_image_stress_tests"] = ablation
    write_json(resultdir / "metrics.json", report)
    write_json(
        checkpoint.with_name("thresholds.json"),
        {
            "selected_on": "validation",
            "types": dict(zip(TYPES, type_t)),
            "detection": det_t if "detection" in best_output else None,
        },
    )
    predictions = []
    for index, aid in enumerate(ids):
        record = prediction_record(
            aid,
            best_output,
            index,
            run_id=run_id,
            dataset_version="1.0",
            split="validation",
            task="type_classification",
            label_origin="pseudo",
            type_thresholds=type_t,
        )
        if "detection" in best_output:
            det = prediction_record(
                aid,
                best_output,
                index,
                run_id=run_id,
                dataset_version="1.0",
                split="validation",
                task="detection",
                label_origin="pseudo",
                detection_threshold=det_t,
            )
            record["outputs"].update(det["outputs"])
            record["detection_type_conflict"] = bool(
                not det["outputs"]["detection"]["label"]
                and any(t["label"] for t in record["outputs"]["types"].values())
            )
        record["logits"] = {k: v[index].tolist() for k, v in best_output.items()}
        record["targets"] = {k: valid[k][index].tolist() for k in best_output}
        record["seed"] = args.seed
        record["masks"] = {
            k: torch.ones_like(valid[k][index], dtype=torch.int64).tolist() for k in best_output
        }
        predictions.append(record)
    write_predictions(resultdir / "predictions.jsonl", predictions, ids)
    log_event(folder / "events.jsonl", event="complete", step=best_epoch)
    print(
        json.dumps({k: report[k] for k in ("run_id", "experiment", "best_epoch", "seconds")}),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--text-cache", type=Path, required=True)
    parser.add_argument("--image-cache", type=Path)
    parser.add_argument("--output", type=Path, default=Path("."))
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=["T3.1c"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--device",
        type=torch.device,
        default=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    if (
        any(EXPERIMENTS[e][0] in IMAGE_MODALITIES for e in args.experiments)
        and not args.image_cache
    ):
        parser.error("Multimodal experiments require --image-cache")
    validate(args.dataset_root)
    torch.set_num_threads(4)
    _, train = load_features(args.dataset_root, "train", args.text_cache, args.image_cache)
    ids, valid = load_features(args.dataset_root, "validation", args.text_cache, args.image_cache)
    conditional, graph = conditional_graph(train["types"])
    target_matrix = train["types"]
    analysis = args.output / "results" / ("train-label-graph-" + args.text_cache.name + ".json")
    analysis.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        analysis,
        {
            "split": "train",
            "labels": TYPES,
            "n": len(target_matrix),
            "cooccurrence": (target_matrix.T @ target_matrix).int().tolist(),
            "conditional": conditional.tolist(),
            "graph": graph.tolist(),
            "cardinality": torch.bincount(target_matrix.sum(1).long(), minlength=6).tolist(),
        },
    )
    for experiment in args.experiments:
        fit(args, experiment, train, valid, ids, graph)


if __name__ == "__main__":
    main()
