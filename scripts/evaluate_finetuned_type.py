"""Lock a PhoBERT Type candidate and score the official test exactly as frozen."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from transformers import AutoTokenizer

from scripts.finetune_type import (
    TypeEncoder,
    encode,
    encode_passages,
    passage_targets,
    score_passages,
)
from scripts.optimize_type_macro import f1_columns
from src.common.contracts import TYPES
from src.common.dataset import ClickbaitDataset, file_sha256, read_csv, verify_release
from src.type_classification.features import load_features


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)


def freeze(root, output, model_run, blend):
    verify_release(root)
    tracked = {
        Path(__file__).resolve(),
        ROOT / "scripts/finetune_type.py",
        ROOT / "scripts/prepare_type_evidence_pilot.py",
        ROOT / "src/common/dataset.py",
        ROOT / "src/type_classification/features.py",
    }
    if blend:
        metrics_path = blend / "metrics.json"
        metrics = read_json(metrics_path)
        recipe = metrics["shared_weights"]
        weights = np.asarray(recipe["weights"])
        if not np.all(weights == weights[0]) or not np.isclose(weights[0].sum(), 1):
            raise ValueError("Only a shared rank recipe can be frozen")
        rank_reference = (blend / "calibration_scores.npz").resolve()
        tracked.update((metrics_path.resolve(), rank_reference))
        members = []
        for index, weight in enumerate(weights[0]):
            if weight > 0:
                source = metrics["provenance"][index]
                prediction = Path(source["path"])
                if prediction.name != "validation.npz" or source["sha256"] != file_sha256(
                    prediction
                ):
                    raise ValueError("A non-PhoBERT or changed member cannot be frozen here")
                members.append((prediction.parent, index, weight))
    else:
        recipe = read_json(model_run / "metrics.json")
        rank_reference = None
        members = [(model_run, None, 1.0)]
    specs = []
    split_hash = file_sha256(root / "split_assignments.csv")
    partition_hashes = set()
    for directory, rank_index, weight in members:
        directory = directory.resolve()
        config = read_json(directory / "config.json")
        if not config.get("phobert") or config["split_sha256"] != split_hash:
            raise ValueError("Member must be PhoBERT on the official split")
        partition = Path(config["partition"]).resolve()
        if file_sha256(partition) != config["partition_sha256"]:
            raise ValueError("Validation partition has changed")
        partition_hashes.add(config["partition_sha256"])
        tracked.add(partition)
        for name in ("config.json", "metrics.json", "trainable.pt", "validation.npz"):
            tracked.add(directory / name)
        specs.append(
            {"directory": str(directory), "rank_index": rank_index, "weight": float(weight)}
        )
    if len(partition_hashes) != 1:
        raise ValueError("Members use different partitions")
    write_new(
        output,
        {
            "split_sha256": split_hash,
            "dataset_data_sha256": file_sha256(root / "data.csv"),
            "partition_sha256": partition_hashes.pop(),
            "validation_selection_macro_f1": recipe["selection_macro_f1"],
            "thresholds": recipe["thresholds"],
            "members": specs,
            "calibration_scores": str(rank_reference) if rank_reference else None,
            "inputs_sha256": {str(path): file_sha256(path) for path in sorted(tracked)},
        },
    )


def predict(root, rows, member, device, split, tokenizer_cache, return_passages=False):
    run = Path(member["directory"])
    config = read_json(run / "config.json")
    backbone = Path(config["phobert"]).resolve()
    segmenter = Path(config["word_segmenter"]).resolve()
    if (
        config["backbone_weights_sha256"] != file_sha256(backbone / "pytorch_model.bin")
        or (segmenter / "revision.txt").read_text().strip() != config["word_segmenter_revision"]
    ):
        raise ValueError("Base PhoBERT or text segmenter has changed")
    key = (
        str(backbone),
        str(segmenter),
        config["length"],
        config["focus_body"],
        bool(config.get("passage_source")),
        bool(config.get("title_only")),
    )
    if key not in tokenizer_cache:
        import py_vncorenlp

        previous = Path.cwd()
        try:
            pipeline = py_vncorenlp.VnCoreNLP(
                annotators=["wseg"], save_dir=str(segmenter), max_heap_size="-Xmx1g"
            )
        finally:
            os.chdir(previous)
        tokenizer = AutoTokenizer.from_pretrained(backbone, local_files_only=True, use_fast=False)
        if config.get("passage_source"):
            batch = encode_passages(rows, tokenizer, config["length"], pipeline.word_segment)
        else:
            batch = encode(
                rows,
                tokenizer,
                config["length"],
                pipeline.word_segment,
                focus=config["focus_body"],
                title_only=bool(config.get("title_only")),
            )
        tokenizer_cache[key] = (*batch, tokenizer, pipeline)
    ids, mask, tokenizer, pipeline = tokenizer_cache[key]
    images = None
    if config.get("image_cache"):
        cache_ids, data = load_features(
            root, split, Path(config["text_cache"]), Path(config["image_cache"])
        )
        if cache_ids != [r["article_id"] for r in rows]:
            raise ValueError("Image cache does not align with the evaluation split")
        images = data["image"] * data["image_mask"][:, None]
    model = TypeEncoder(
        str(backbone),
        None,
        config["layers"],
        auxiliary=bool(config["aux_tc"]),
        image_dim=images.shape[-1] if images is not None else 0,
        subtype=bool(config.get("aux_subtype")),
    )
    weights = torch.load(run / "trainable.pt", weights_only=True, map_location="cpu")
    expected = {k for k, p in model.named_parameters() if p.requires_grad}
    if (
        not expected <= weights.keys()
        or model.load_state_dict(weights, strict=False).unexpected_keys
    ):
        raise ValueError("Saved weights do not fully specify this model architecture")
    model.to(device).eval()
    parts, passage_parts = [], []
    size = config["batch_size"] * 2
    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"),
    ):
        for offset in range(0, len(rows), size):
            section = slice(offset, offset + size)
            x, m = ids[section].to(device), mask[section].to(device)
            if config.get("passage_source"):
                scores, slots = score_passages(model, x, m)
                if return_passages:
                    passage_parts.append(slots.cpu().numpy())
            else:
                scores = model(x, m, images[section].to(device) if images is not None else None)
            parts.append(scores[:, : len(TYPES)].float().sigmoid().cpu().numpy())
    probabilities = np.concatenate(parts)
    if return_passages:
        return probabilities, np.concatenate(passage_parts), ids, mask, tokenizer, pipeline
    return probabilities


def audit_passages(args):
    root = args.dataset_root
    verify_release(root)
    config = read_json(args.run / "config.json")
    partition_path = Path(config["partition"])
    if (
        not config.get("passage_source")
        or file_sha256(partition_path) != config["partition_sha256"]
        or file_sha256(root / "split_assignments.csv") != config["split_sha256"]
    ):
        raise ValueError("Audit requires a passage model on the original partition")
    dataset = ClickbaitDataset(root, "validation", verify_checksums=False)
    rows = dataset.rows
    ids = [r["article_id"] for r in rows]
    partition = read_csv(partition_path)
    if ids != [r["article_id"] for r in partition]:
        raise ValueError("Validation and partition ID order differ")
    probabilities, slots, tokens, mask, tokenizer, pipeline = predict(
        root,
        rows,
        {"directory": str(args.run)},
        torch.device(args.device),
        "validation",
        {},
        return_passages=True,
    )
    with np.load(args.run / "validation.npz") as archive:
        if ids != archive["ids"].tolist():
            raise ValueError("Saved validation predictions use another ID order")
        np.testing.assert_allclose(probabilities, archive["probabilities"], rtol=0.004, atol=0.0004)
    refs, _ = passage_targets(
        root, Path(config["passage_source"]), rows, tokens, tokenizer, pipeline.word_segment
    )
    refs = refs.numpy()
    top = np.take_along_axis(refs, slots.argmax(1)[:, None, :], axis=1).squeeze(1)
    coverage = refs.any(1)
    chance = refs.sum(1) / mask.any(2).sum(1).numpy()[:, None]
    report = {"partition_sha256": config["partition_sha256"], "by_partition": {}}
    for part in ("calibration", "selection"):
        keep = np.array([r["partition"] == part for r in partition])
        report["by_partition"][part] = {
            label: {
                "with_retrieved_evidence": int(coverage[keep, j].sum()),
                "model_top_passage_matches": int(top[keep, j].sum()),
                "first_passage_matches": int(refs[keep, 0, j].sum()),
                "uniform_passage_expected_matches": float(chance[keep, j].sum()),
            }
            for j, label in enumerate(TYPES)
        }
    write_new(args.output, report)
    print(json.dumps(report), flush=True)


def evaluate(args):
    root = args.dataset_root
    frozen = read_json(args.frozen)
    verify_release(root)
    if (
        file_sha256(root / "data.csv") != frozen["dataset_data_sha256"]
        or file_sha256(root / "split_assignments.csv") != frozen["split_sha256"]
        or any(
            file_sha256(Path(name)) != digest for name, digest in frozen["inputs_sha256"].items()
        )
    ):
        raise ValueError("The model, code, or dataset has changed since freezing")
    split = "validation" if args.verify_validation else "test"
    dataset = ClickbaitDataset(
        root,
        split,
        allow_pseudo_test=args.allow_pseudo_test,
        gold_csv=args.gold_csv,
        verify_checksums=False,
    )
    rows = dataset.rows
    if args.output.exists():
        raise FileExistsError(args.output)
    ranks = None
    if frozen["calibration_scores"]:
        with np.load(frozen["calibration_scores"]) as saved:
            ranks = saved["scores"]
    cache = {}
    final = np.zeros((len(rows), len(TYPES)), dtype=float)
    device = torch.device(args.device)
    for member in frozen["members"]:
        score = predict(root, rows, member, device, split, cache)
        if not np.isfinite(score).all():
            raise ValueError("Nonfinite predictions")
        if args.verify_validation:
            path = Path(member["directory"]) / "validation.npz"
            with np.load(path) as saved:
                if [r["article_id"] for r in rows] != saved["ids"].tolist():
                    raise ValueError("Saved validation predictions use another ID order")
                np.testing.assert_allclose(score, saved["probabilities"], rtol=0.004, atol=0.0004)
        if ranks is not None:
            reference = ranks[member["rank_index"]]
            score = np.column_stack(
                [
                    np.searchsorted(reference[:, j], score[:, j], side="right") / len(reference)
                    for j in range(len(TYPES))
                ]
            )
        final += member["weight"] * score
    y = np.asarray([[int(r[f"type_{t}"]) for t in TYPES] for r in rows], dtype=bool)
    pred = final >= frozen["thresholds"]
    if args.verify_validation:
        config = read_json(Path(frozen["members"][0]["directory"]) / "config.json")
        partition = read_csv(Path(config["partition"]))
        if [r["article_id"] for r in rows] != [r["article_id"] for r in partition]:
            raise ValueError("Validation rows do not match the original partition")
        keep = np.asarray([r["partition"] == "selection" for r in partition])
        f1 = f1_columns(y[keep], pred[keep])
        if not np.isclose(f1.mean(), frozen["validation_selection_macro_f1"], atol=0.001):
            raise ValueError("Frozen predictions did not reproduce the selection score")
    else:
        f1 = f1_columns(y, pred)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez(
        args.output / "predictions.npz",
        ids=[r["article_id"] for r in rows],
        probabilities=final,
        labels=pred,
    )
    report = {
        "split": "validation_selection" if args.verify_validation else split,
        "rows": int(keep.sum()) if args.verify_validation else len(rows),
        "label_origin": dataset.target_origin,
        "macro_f1": float(f1.mean()),
        "per_label_f1": dict(zip(TYPES, f1.tolist())),
        "frozen_sha256": file_sha256(args.frozen),
    }
    write_new(args.output / "metrics.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("freeze")
    run = commands.add_parser("score")
    audit = commands.add_parser("audit-passages")
    for command in (build, run, audit):
        command.add_argument("--dataset-root", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    source = build.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--blend", type=Path)
    run.add_argument("--frozen", type=Path, required=True)
    run.add_argument("--device", default="cuda")
    audit.add_argument("--device", default="cuda")
    audit.add_argument("--run", type=Path, required=True)
    target = run.add_mutually_exclusive_group(required=True)
    target.add_argument("--verify-validation", action="store_true")
    target.add_argument("--gold-csv", type=Path)
    target.add_argument("--allow-pseudo-test", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.dataset_root, args.output, args.run, args.blend)
    elif args.command == "audit-passages":
        audit_passages(args)
    else:
        evaluate(args)
