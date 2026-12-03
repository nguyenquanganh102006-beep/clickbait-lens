from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from scripts.train_consistency_ic import (
    _extract_split_features,
    build_encoder,
    build_model,
    evaluate,
)
from scripts.validate_research_dataset import validate
from src.common.contracts import CONSISTENCY
from src.common.dataset import ClickbaitDataset, file_sha256, read_csv
from src.common.metrics import classification_metrics
from src.common.runtime import load_checkpoint, seed_everything, write_json
from src.consistency.ic_models import IC_RELATION_INDEX, chunk_content


def _confusion_matrix_3x3(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    mat = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < 3 and 0 <= p < 3:
            mat[int(t), int(p)] += 1
    return mat.tolist()


def _group_metrics(
    groups: list[str], y_true: np.ndarray, y_pred: np.ndarray
) -> list[dict]:
    by_group: dict[str, list[int]] = {}
    for idx, g in enumerate(groups):
        key = (g or "unknown").strip() or "unknown"
        by_group.setdefault(key, []).append(idx)

    rows = []
    for g, indices in sorted(by_group.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        idx_arr = np.asarray(indices, dtype=int)
        yt = y_true[idx_arr]
        yp = y_pred[idx_arr]
        m = classification_metrics(yt, yp, [0, 1, 2])
        pc = m["per_class"]
        rows.append(
            {
                "group": g,
                "n": int(len(idx_arr)),
                "support_consistent": int(pc["0"]["support"]),
                "support_inconsistent": int(pc["1"]["support"]),
                "support_insufficient": int(pc["2"]["support"]),
                "accuracy": round(float(m["accuracy"]), 4),
                "macro_f1": round(float(m["macro_f1"]), 4),
                "f1_consistent": round(float(pc["0"]["f1"]), 4),
                "f1_inconsistent": round(float(pc["1"]["f1"]), 4),
                "f1_insufficient": round(float(pc["2"]["f1"]), 4),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def _extract_attention_and_features(
    model: torch.nn.Module, bundle: dict, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute chunk attention weights [N, M], image-chunk sims [N, M], and z [N, 4D+3]."""
    model.eval()
    loader = DataLoader(
        TensorDataset(bundle["image_emb"], bundle["chunk_embs"], bundle["chunk_mask"]),
        batch_size=128,
        shuffle=False,
    )
    attn_list, sim_list, z_list = [], [], []
    for img, chunks, cmask in loader:
        v = F.normalize(img.to(device), dim=-1)
        c = F.normalize(chunks.to(device), dim=-1)
        mask_b = cmask.to(device).bool()
        sims = torch.einsum("bd,bmd->bm", v, c)
        if getattr(model, "aggregation", None) == "attention":
            v_exp = v.unsqueeze(1).expand_as(c)
            attn_in = torch.cat([v_exp, c, v_exp * c, sims.unsqueeze(-1)], dim=-1)
            scores = model.attn_proj(attn_in).squeeze(-1)
            scores = scores.masked_fill(~mask_b, -1e4)
            weights = F.softmax(scores, dim=-1)
            agg = F.normalize((c * weights.unsqueeze(-1)).sum(dim=1), dim=-1)
        else:
            weights = cmask.to(device) / cmask.to(device).sum(dim=1, keepdim=True).clamp_min(1.0)
            agg = F.normalize((c * weights.unsqueeze(-1)).sum(dim=1), dim=-1)
        stats = model._similarity_stats(sims, cmask.to(device))
        z = torch.cat([v, agg, torch.abs(v - agg), v * agg, stats[:, :3]], dim=-1)
        attn_list.append(weights.cpu().numpy())
        sim_list.append(sims.cpu().numpy())
        z_list.append(z.cpu())
    return (
        np.concatenate(attn_list, axis=0),
        np.concatenate(sim_list, axis=0),
        torch.cat(z_list, dim=0),
    )


@torch.no_grad()
def _permutation_importance(
    model: torch.nn.Module,
    z_cpu: torch.Tensor,
    y_true: np.ndarray,
    embed_dim: int,
    device: torch.device,
    n_repeats: int = 5,
    seed: int = 20261124,
) -> list[dict]:
    """Measure drop in IC Macro-F1 & minority F1 when permuting each feature group."""
    base_logits = model.classifier(z_cpu.to(device)).cpu()
    base_preds = base_logits.argmax(dim=-1).numpy()
    base_m = classification_metrics(y_true, base_preds, [0, 1, 2])
    base_macro = float(base_m["macro_f1"])
    base_f1_1 = float(base_m["per_class"]["1"]["f1"])
    base_f1_2 = float(base_m["per_class"]["2"]["f1"])

    groups = [
        ("image_embedding (v)", 0, embed_dim),
        ("attended_text_embedding (agg)", embed_dim, 2 * embed_dim),
        ("abs_diff_interaction (|v-agg|)", 2 * embed_dim, 3 * embed_dim),
        ("elementwise_product (v*agg)", 3 * embed_dim, 4 * embed_dim),
        ("similarity_stats (max,mean,min)", 4 * embed_dim, 4 * embed_dim + 3),
    ]
    rng = np.random.default_rng(seed)
    n = z_cpu.shape[0]
    rows = []
    for name, start, end in groups:
        drop_macro, drop_f1_1, drop_f1_2 = [], [], []
        for _ in range(n_repeats):
            perm = torch.from_numpy(rng.permutation(n))
            z_perm = z_cpu.clone()
            z_perm[:, start:end] = z_cpu[perm, start:end]
            logits = model.classifier(z_perm.to(device)).cpu()
            preds = logits.argmax(dim=-1).numpy()
            m = classification_metrics(y_true, preds, [0, 1, 2])
            drop_macro.append(base_macro - float(m["macro_f1"]))
            drop_f1_1.append(base_f1_1 - float(m["per_class"]["1"]["f1"]))
            drop_f1_2.append(base_f1_2 - float(m["per_class"]["2"]["f1"]))
        rows.append(
            {
                "feature_group": name,
                "dims": int(end - start),
                "baseline_macro_f1": round(base_macro, 4),
                "mean_macro_f1_drop": round(float(np.mean(drop_macro)), 4),
                "std_macro_f1_drop": round(float(np.std(drop_macro)), 4),
                "mean_f1_inconsistent_drop": round(float(np.mean(drop_f1_1)), 4),
                "mean_f1_insufficient_drop": round(float(np.mean(drop_f1_2)), 4),
            }
        )
    return sorted(rows, key=lambda r: r["mean_macro_f1_drop"], reverse=True)


def run_phase6(
    run_id: str,
    dataset_root: str | Path,
    *,
    split: str = "test",
    gold_csv: str | Path | None = None,
    allow_pseudo_test: bool = False,
    skip_checksum: bool = False,
    checkpoint_name: str = "best.pt",
) -> Path:
    """Execute full Phase 6 evaluation, cross-domain, error analysis & explainability."""
    exp_dir = ROOT / "experiments" / run_id
    ckpt_path = ROOT / "checkpoints" / run_id / checkpoint_name
    out_dir = ROOT / "results" / run_id / f"phase6_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text(encoding="utf-8"))
    seed_everything(cfg["seed"])

    dev_pref = cfg["training"].get("device", "auto")
    device_str = (
        ("cuda" if torch.cuda.is_available() else "cpu") if dev_pref == "auto" else dev_pref
    )
    device = torch.device(device_str)
    exp = cfg["experiment"]

    root = Path(dataset_root)
    if not skip_checksum:
        validate(root)

    ds = ClickbaitDataset(
        root,
        split,
        verify_checksums=not skip_checksum,
        image_root=cfg["data"].get("image_root"),
        allow_pseudo_test=allow_pseudo_test,
        gold_csv=gold_csv,
    )
    encoder = None if exp == "c3_6" else build_encoder(cfg, device_str)
    embed_dim = (
        int(cfg["encoder"].get("embed_dim", 64)) if encoder is None else encoder.embed_dim
    )
    bundle = _extract_split_features(ds, encoder, cfg, split)

    split_hash = file_sha256(root / "split_assignments.csv")
    schema_hash = file_sha256(root / "label_schema.json")
    model = build_model(cfg, embed_dim=embed_dim).to(device)
    load_checkpoint(
        ckpt_path,
        model,
        expected_split_sha256=split_hash,
        expected_schema_sha256=schema_hash,
    )

    batch_size = int(cfg["training"]["batch_size"])
    outputs, metrics = evaluate(model, bundle, exp, batch_size, device)
    logits_ic = outputs["consistency"][:, IC_RELATION_INDEX, :]
    probs = F.softmax(logits_ic, dim=-1).numpy()
    y_pred = probs.argmax(axis=1)
    y_true = bundle["targets"][:, IC_RELATION_INDEX].numpy()
    cm = _confusion_matrix_3x3(y_true, y_pred)

    # Load metadata columns (source, category, title, url, content) from data.csv
    raw_by_id = {r["article_id"]: r for r in read_csv(root / "data.csv")}
    sources = [raw_by_id[aid].get("source", "unknown") for aid in bundle["article_id"]]
    categories = [
        raw_by_id[aid].get("category_normalized") or raw_by_id[aid].get("category", "unknown")
        for aid in bundle["article_id"]
    ]

    # 1. Cross-domain tables
    src_rows = _group_metrics(sources, y_true, y_pred)
    cat_rows = _group_metrics(categories, y_true, y_pred)
    group_cols = [
        "group",
        "n",
        "support_consistent",
        "support_inconsistent",
        "support_insufficient",
        "accuracy",
        "macro_f1",
        "f1_consistent",
        "f1_inconsistent",
        "f1_insufficient",
    ]
    _write_csv(out_dir / "cross_domain_sources.csv", src_rows, group_cols)
    _write_csv(out_dir / "cross_domain_categories.csv", cat_rows, group_cols)

    # 2. Explainability (Attention + Permutation Feature Importance)
    is_passage = exp in ("c3_3", "c3_4", "c3_5") and getattr(model, "aggregation", "") != "similarity"
    attn_weights, chunk_sims = None, None
    feat_rows: list[dict] = []
    if is_passage:
        attn_weights, chunk_sims, z_cpu = _extract_attention_and_features(model, bundle, device)
        feat_rows = _permutation_importance(
            model, z_cpu, y_true, embed_dim=embed_dim, device=device, seed=cfg["seed"]
        )
        _write_csv(
            out_dir / "feature_importance.csv",
            feat_rows,
            [
                "feature_group",
                "dims",
                "baseline_macro_f1",
                "mean_macro_f1_drop",
                "std_macro_f1_drop",
                "mean_f1_inconsistent_drop",
                "mean_f1_insufficient_drop",
            ],
        )

    # 3. Error Analysis + Attention Examples
    d_cfg = cfg["data"]
    error_rows: list[dict] = []
    correct_minority: list[dict] = []
    for idx, aid in enumerate(bundle["article_id"]):
        yt, yp = int(y_true[idx]), int(y_pred[idx])
        if yt == -100:
            continue
        raw = raw_by_id[aid]
        top_chunk_idx, top_attn, top_sim, top_preview = -1, 0.0, 0.0, ""
        attn_vec = []
        if attn_weights is not None:
            chunks = chunk_content(
                raw.get("content", ""),
                chunk_words=int(d_cfg["chunk_words"]),
                overlap_words=int(d_cfg["overlap_words"]),
                max_chunks=int(d_cfg["max_chunks"]),
            )
            valid_m = min(len(chunks), attn_weights.shape[1])
            attn_vec = [round(float(x), 4) for x in attn_weights[idx, :valid_m]]
            top_chunk_idx = int(np.argmax(attn_weights[idx, :valid_m])) if valid_m > 0 else -1
            if top_chunk_idx >= 0:
                top_attn = float(attn_weights[idx, top_chunk_idx])
                top_sim = float(chunk_sims[idx, top_chunk_idx])
                top_preview = chunks[top_chunk_idx][:220]

        entry = {
            "article_id": aid,
            "error_type": f"{CONSISTENCY[yt]} -> {CONSISTENCY[yp]}",
            "true_label": CONSISTENCY[yt],
            "pred_label": CONSISTENCY[yp],
            "pred_prob": round(float(probs[idx, yp]), 4),
            "p_consistent": round(float(probs[idx, 0]), 4),
            "p_inconsistent": round(float(probs[idx, 1]), 4),
            "p_insufficient": round(float(probs[idx, 2]), 4),
            "source": raw.get("source", ""),
            "category": raw.get("category_normalized") or raw.get("category", ""),
            "title": raw.get("title", ""),
            "image_path": raw.get("image_path", ""),
            "url": raw.get("url", ""),
            "top_chunk_idx": top_chunk_idx,
            "top_attention_weight": round(top_attn, 4),
            "top_chunk_cosine": round(top_sim, 4),
            "top_chunk_preview": top_preview,
        }
        if yt != yp:
            error_rows.append(entry)
        elif yt in (1, 2) and len(correct_minority) < 15:
            entry["chunk_attentions"] = attn_vec
            correct_minority.append(entry)

    error_rows.sort(key=lambda r: r["pred_prob"], reverse=True)
    error_cols = [
        "article_id",
        "error_type",
        "true_label",
        "pred_label",
        "pred_prob",
        "p_consistent",
        "p_inconsistent",
        "p_insufficient",
        "source",
        "category",
        "title",
        "image_path",
        "url",
        "top_chunk_idx",
        "top_attention_weight",
        "top_chunk_cosine",
        "top_chunk_preview",
    ]
    _write_csv(out_dir / "error_cases.csv", error_rows, error_cols)

    error_counts: dict[str, int] = {}
    for r in error_rows:
        error_counts[r["error_type"]] = error_counts.get(r["error_type"], 0) + 1

    write_json(
        out_dir / "attention_examples.json",
        {
            "correct_minority_samples": correct_minority[:15],
            "top_confident_errors": error_rows[:25],
        },
    )

    ic_m = metrics["consistency"]["ic"]
    summary = {
        "run_id": run_id,
        "dataset_version": str(cfg["data"].get("dataset_version", "2.0")),
        "split": split,
        "label_origin": ds.target_origin,
        "official_benchmark": ds.target_origin == "human_gold",
        "n": int(len(y_true)),
        "ic_accuracy": round(float(ic_m["accuracy"]), 4),
        "ic_macro_f1": round(float(ic_m["macro_f1"]), 4),
        "f1_consistent": round(float(ic_m["per_class"]["0"]["f1"]), 4),
        "f1_inconsistent": round(float(ic_m["per_class"]["1"]["f1"]), 4),
        "f1_insufficient": round(float(ic_m["per_class"]["2"]["f1"]), 4),
        "confusion_matrix_labels": list(CONSISTENCY),
        "confusion_matrix": cm,
        "total_errors": len(error_rows),
        "error_breakdown": error_counts,
        "num_sources": len(src_rows),
        "num_categories": len(cat_rows),
        "feature_importance": feat_rows,
        "output_dir": str(out_dir),
    }
    write_json(out_dir / "phase6_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6 evaluation & analysis for NV3.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--gold-csv", default=None)
    parser.add_argument("--allow-pseudo-test", action="store_true")
    parser.add_argument("--skip-checksum", action="store_true")
    parser.add_argument("--checkpoint", default="best.pt")
    args = parser.parse_args()

    run_phase6(
        args.run_id,
        args.dataset_root,
        split=args.split,
        gold_csv=args.gold_csv,
        allow_pseudo_test=args.allow_pseudo_test,
        skip_checksum=args.skip_checksum,
        checkpoint_name=args.checkpoint,
    )


if __name__ == "__main__":
    main()