"""Training, validation thresholding, compute profiling, and frozen test evaluation."""

from __future__ import annotations

import importlib.metadata
import json
import math
import random
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.common.contracts import (
    TYPES,
    active_tasks,
    compute_loss,
    prediction_record,
    write_predictions,
)
from src.common.dataset import file_sha256
from src.common.metrics import classification_metrics, compute_metrics
from src.common.runtime import (
    canonical_hash,
    load_checkpoint,
    log_event,
    save_checkpoint,
    write_json,
)
from src.detection.text_dl.dataset import (
    BM25Scorer,
    REPO_ROOT,
    TextClickbaitDataset,
    encode_chunks,
    encode_pair,
    encode_single,
    eval_metadata,
    format_e5,
    normalize_text,
    pad_1d,
    pad_chunks,
    select_rpr,
    word_segmenter,
)
from src.detection.text_dl.features import extract_title_embeddings, load_rpr_cache, load_tokenizer
from src.detection.text_dl.models import TextBackbone, build_model

EXPS = (
    "d2_1_frozen_title",
    "d2_2_finetune_title",
    "d2_3_concat",
    "d2_4_dual_encoder",
    "d2_5_hierarchical",
)
STRATS = ("title_only", "head_only", "head_tail", "chunking", "rpr_bm25", "rpr_e5")


def _merge(base: dict[str, Any], ov: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in ov.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(
    path: str | Path, *, preset: str | None = None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Load YAML config (`defaults` + `presets[preset]` + `overrides`) and validate contract fields."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = dict(raw["defaults"]) if "defaults" in raw else dict(raw)
    if preset is not None:
        if preset not in raw["presets"]:
            raise ValueError(f"Unknown preset '{preset}'")
        cfg = _merge(cfg, raw["presets"][preset])
    if overrides:
        cfg = _merge(cfg, overrides)
    active_tasks(cfg["task"])
    if cfg["task"] != "detection" or cfg["seed"] != 20261124:
        raise ValueError("Requires task='detection' and split seed=20261124")
    if cfg["experiment_id"] not in EXPS or cfg["text"]["strategy"] not in STRATS:
        raise ValueError("Invalid experiment_id or text.strategy")
    if not re.fullmatch(r"[a-z0-9-]+", cfg["model"]["name"]):
        raise ValueError("Invalid model.name slug")
    return cfg


def _auc_scores(y: np.ndarray, p: np.ndarray) -> tuple[float | None, float | None]:
    if len(np.unique(y)) < 2:
        return None, None
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        return float(roc_auc_score(y, p)), float(average_precision_score(y, p))
    except ImportError:
        order = np.argsort(-p, kind="mergesort")
        ys = y[order]
        tp, fp = np.cumsum(ys == 1), np.cumsum(ys == 0)
        rec = tp / max(1, int((y == 1).sum()))
        pr = float(
            np.sum((rec - np.concatenate([[0.0], rec[:-1]])) * (tp / np.maximum(1, tp + fp)))
        )
        return None, pr


def eval_metrics(
    logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor, threshold: float = 0.5
) -> dict[str, Any]:
    """Compute contract detection metrics, confusion matrix, ROC-AUC, and PR-AUC."""
    m = compute_metrics(
        {"detection": logits},
        {"detection": targets},
        {"detection": masks},
        task="detection",
        detection_threshold=threshold,
    )["detection"]
    v = masks.cpu().numpy().reshape(-1).astype(bool)
    y = targets.cpu().numpy().reshape(-1)[v].astype(np.int64)
    p = logits.cpu().sigmoid().numpy().reshape(-1)[v]
    pred = (p >= threshold).astype(np.int64)
    roc, pr = _auc_scores(y, p)
    m["confusion_matrix"] = {
        "tn": int(((y == 0) & (pred == 0)).sum()),
        "fp": int(((y == 0) & (pred == 1)).sum()),
        "fn": int(((y == 1) & (pred == 0)).sum()),
        "tp": int(((y == 1) & (pred == 1)).sum()),
    }
    m["roc_auc"], m["pr_auc"], m["threshold"] = roc, pr, float(threshold)
    return m


def tune_threshold(logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor) -> float:
    """Grid-search validation threshold in [0.10, 0.90] maximizing binary Macro-F1."""
    v = masks.cpu().numpy().reshape(-1).astype(bool)
    y, p = targets.cpu().numpy().reshape(-1)[v], logits.cpu().sigmoid().numpy().reshape(-1)[v]
    best_t, best_f1 = 0.5, -1.0
    for i in range(81):
        t = round(0.10 + 0.01 * i, 2)
        f1 = classification_metrics(y, (p >= t).astype(np.int64), [0, 1])["macro_f1"] or -1.0
        if f1 > best_f1 + 1e-12 or (
            abs(f1 - best_f1) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)
        ):
            best_t, best_f1 = t, f1
    return float(best_t)


def error_breakdown(
    wc: list[int],
    y: np.ndarray,
    p: np.ndarray,
    thr: float,
    t_targets: np.ndarray,
    meta: dict[str, list[str]],
) -> dict[str, Any]:
    """Compute Macro-F1 by length buckets (<256, 256-658, 659-1496, >1496), types, and source."""
    wca, pred = np.asarray(wc), (p >= thr).astype(np.int64)
    buckets = [
        ("short_<256", wca < 256),
        ("medium_256_658", (wca >= 256) & (wca <= 658)),
        ("long_659_1496", (wca > 658) & (wca <= 1496)),
        ("very_long_>1496", wca > 1496),
    ]
    by_len = {
        k: (
            {"n": 0, "macro_f1": None}
            if not m.any()
            else {
                "n": int(m.sum()),
                "macro_f1": classification_metrics(y[m], pred[m], [0, 1])["macro_f1"],
            }
        )
        for k, m in buckets
    }
    by_type = {
        t: (
            {"n": 0, "recall": None}
            if not (t_targets[:, i] > 0.5).any()
            else {
                "n": int((t_targets[:, i] > 0.5).sum()),
                "recall": float((pred[t_targets[:, i] > 0.5] == 1).mean()),
            }
        )
        for i, t in enumerate(TYPES)
    }
    src = np.asarray(meta["source"], dtype=object)
    by_src = {
        s: {
            "n": int((src == s).sum()),
            "macro_f1": classification_metrics(y[src == s], pred[src == s], [0, 1])["macro_f1"],
        }
        for s in sorted(set(meta["source"]))
    }
    return {"by_length": by_len, "by_type": by_type, "by_source": by_src}


class _ListDS(Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.items[i]


def _encode_split(
    ds: TextClickbaitDataset,
    cfg: dict[str, Any],
    tok: Any,
    bm25: BM25Scorer | None,
    rpr: dict[str, Any],
) -> tuple[_ListDS, dict[str, float]]:
    exp, tc = cfg["experiment_id"], cfg["text"]
    strat, max_len, max_t = tc["strategy"], int(tc["max_length"]), int(tc["max_title_tokens"])
    seg, use_e5, hr = (
        word_segmenter(bool(tc["word_segment"])),
        bool(tc["use_e5_prefix"]),
        float(tc["head_ratio"]),
    )
    t0, items, effs, truncs = time.perf_counter(), [], [], []

    for i in range(len(ds)):
        s = ds[i]
        rt, rc = normalize_text(s["title"]), normalize_text(s["content"])
        t_ids = tok.encode(format_e5(seg(rt), "query", use_e5), add_special_tokens=False)
        if exp == "d2_2_finetune_title":
            seq, eff, tr = encode_single(t_ids, tok, max_len)
            enc: dict[str, Any] = {"input_ids": seq}
        elif exp == "d2_3_concat":
            body = rc
            if strat in ("rpr_bm25", "rpr_e5"):
                c = rpr.get(s["article_id"])
                if strat == "rpr_e5" and c is None:
                    raise ValueError(f"Missing RPR E5 cache for {s['article_id']}")
                body = select_rpr(
                    rt,
                    rc,
                    budget=max(16, max_len - min(len(t_ids), max_t) - 3),
                    tok=tok,
                    scores=c["scores"] if c else None,
                    bm25=bm25,
                    passages=c["passages"] if c else None,
                )
            c_ids = tok.encode(seg(body), add_special_tokens=False)
            seq, eff, tr = encode_pair(
                t_ids,
                c_ids,
                tok,
                max_len,
                max_t,
                "head_tail" if strat == "head_tail" else "head_only",
                hr,
            )
            enc = {"input_ids": seq}
        elif exp == "d2_4_dual_encoder":
            t_seq, teff, _ = encode_single(t_ids, tok, max_t + 2)
            c_ids = tok.encode(format_e5(seg(rc), "passage", use_e5), add_special_tokens=False)
            c_seq, ceff, tr = encode_single(
                c_ids, tok, max_len, "head_tail" if strat == "head_tail" else "head_only", hr
            )
            enc, eff = {"title_input_ids": t_seq, "content_input_ids": c_seq}, teff + ceff
        else:
            t_seq, _, _ = encode_single(t_ids, tok, max_t + 2)
            c_ids = tok.encode(seg(rc), add_special_tokens=False)
            chunks, eff, tr = encode_chunks(
                t_ids,
                c_ids,
                tok,
                int(tc["chunk_length"]),
                int(tc["max_chunks"]),
                int(tc["chunk_stride"]),
                max_t,
            )
            enc = {"title_input_ids": t_seq, "chunk_input_ids": chunks}

        effs.append(eff)
        truncs.append(float(tr))
        items.append(
            {
                "article_id": s["article_id"],
                "wc": len(rc.split()),
                "enc": enc,
                "targets": s["targets"],
                "masks": s["masks"],
            }
        )

    ms = (time.perf_counter() - t0) * 1000.0
    return _ListDS(items), {
        "effective_tokens_mean": float(np.mean(effs)) if effs else 0.0,
        "effective_tokens_p95": float(np.percentile(effs, 95)) if effs else 0.0,
        "truncation_rate": float(np.mean(truncs)) if truncs else 0.0,
        "preprocessing_ms_per_article": float(ms / max(1, len(items))),
    }


def _collate_fn(
    exp: str, pad_id: int, max_chunks: int
) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    def _fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "article_id": [b["article_id"] for b in batch],
            "wc": [b["wc"] for b in batch],
            "targets": {
                k: torch.from_numpy(np.stack([b["targets"][k] for b in batch]))
                for k in batch[0]["targets"]
            },
            "masks": {
                k: torch.from_numpy(np.stack([b["masks"][k] for b in batch]))
                for k in batch[0]["masks"]
            },
        }
        if exp == "d2_1_frozen_title":
            out["embeddings"] = torch.stack([b["enc"]["embeddings"] for b in batch])
        elif exp in ("d2_2_finetune_title", "d2_3_concat"):
            x, m = pad_1d([b["enc"]["input_ids"] for b in batch], pad_id)
            out["input_ids"], out["attention_mask"] = torch.from_numpy(x), torch.from_numpy(m)
        elif exp == "d2_4_dual_encoder":
            ti, tm = pad_1d([b["enc"]["title_input_ids"] for b in batch], pad_id)
            ci, cm = pad_1d([b["enc"]["content_input_ids"] for b in batch], pad_id)
            out.update(
                title_input_ids=torch.from_numpy(ti),
                title_attention_mask=torch.from_numpy(tm),
                content_input_ids=torch.from_numpy(ci),
                content_attention_mask=torch.from_numpy(cm),
            )
        else:
            ti, tm = pad_1d([b["enc"]["title_input_ids"] for b in batch], pad_id)
            ci, cm, chm = pad_chunks(
                [b["enc"]["chunk_input_ids"] for b in batch], pad_id, max_chunks
            )
            out.update(
                title_input_ids=torch.from_numpy(ti),
                title_attention_mask=torch.from_numpy(tm),
                chunk_input_ids=torch.from_numpy(ci),
                chunk_attention_mask=torch.from_numpy(cm),
                chunk_mask=torch.from_numpy(chm),
            )
        return out

    return _fn


def _to_dev(b: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    nb = dev.type == "cuda"
    return {
        k: (
            v.to(dev, non_blocking=nb)
            if isinstance(v, torch.Tensor)
            else (
                {dk: dv.to(dev, non_blocking=nb) for dk, dv in v.items()}
                if isinstance(v, dict)
                else v
            )
        )
        for k, v in b.items()
    }


@torch.inference_mode()
def _predict(model: nn.Module, loader: DataLoader, dev: torch.device, fp16: bool) -> dict[str, Any]:
    model.eval()
    logits, targets, masks, types, ids, wcs = [], [], [], [], [], []
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=fp16):
            logits.append(model(_to_dev(batch, dev))["detection"].float().cpu())
        targets.append(batch["targets"]["detection"])
        masks.append(batch["masks"]["detection"])
        types.append(batch["targets"]["types"])
        ids.extend(batch["article_id"])
        wcs.extend(batch["wc"])
    if dev.type == "cuda":
        torch.cuda.synchronize()
    sec = max(1e-6, time.perf_counter() - t0)
    return {
        "ids": ids,
        "wc": wcs,
        "logits": torch.cat(logits),
        "targets": torch.cat(targets),
        "masks": torch.cat(masks),
        "types": torch.cat(types),
        "sec": sec,
        "throughput": len(ids) / sec,
    }


def _prep_d21(ds: TextClickbaitDataset, emb: torch.Tensor) -> _ListDS:
    return _ListDS(
        [
            {
                "article_id": ds[i]["article_id"],
                "wc": len(normalize_text(ds[i]["content"]).split()),
                "enc": {"embeddings": emb[i]},
                "targets": ds[i]["targets"],
                "masks": ds[i]["masks"],
            }
            for i in range(len(ds))
        ]
    )


def _resolve_mdir(val: str | Path | None) -> Path | None:
    if not val:
        return None
    p = Path(val)
    return p if p.is_absolute() else REPO_ROOT / p


def _init_run(
    cfg: dict[str, Any], output_root: str | Path, dataset_version: str
) -> tuple[str, Path, dict[str, Any]]:
    """Create run directories and metadata using the actual dataset version slug (`v1-0`, `v2-0`)."""
    root = Path(output_root)
    ver_slug = str(dataset_version).replace(".", "-")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = (
        f"{cfg['task']}__{cfg['model']['name']}__v{ver_slug}"
        f"__s{cfg['seed']}__{stamp}__{canonical_hash(cfg)[:8]}"
    )
    path = root / "experiments" / run_id
    path.mkdir(parents=True, exist_ok=False)
    for folder in ("checkpoints", "results"):
        (root / folder / run_id).mkdir(parents=True, exist_ok=False)
    (path / "config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
                text=True,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    versions = {}
    for name in ("torch", "numpy", "Pillow", "PyYAML"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    meta = {
        "run_id": run_id,
        "format_version": "1.0",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "config_sha256": canonical_hash(cfg),
        "versions": versions,
        "seed": cfg["seed"],
        "run_mode": cfg["run_mode"],
    }
    return run_id, path, meta


def find_completed_run(
    cfg: dict[str, Any], output_root: str | Path, dataset_version: str
) -> dict[str, Any] | None:
    """Return existing `metrics.json` summary if this preset+seed+version already completed."""
    root = Path(output_root)
    ver_slug = str(dataset_version).replace(".", "-")
    seed = int(cfg.get("train_seed", 42))
    pattern = f"{cfg['task']}__{cfg['model']['name']}__v{ver_slug}__*/metrics.json"
    for mp in sorted((root / "results").glob(pattern), reverse=True):
        d = json.loads(mp.read_text(encoding="utf-8"))
        if (
            d.get("experiment_id") == cfg["experiment_id"]
            and d.get("backbone_id") == cfg["model"]["backbone_id"]
            and d.get("long_text_strategy") == cfg["text"]["strategy"]
            and int(d.get("train_seed", -1)) == seed
            and bool(d.get("official_benchmark")) == bool(cfg["evaluation"]["official_benchmark"])
            and (root / "checkpoints" / d["run_id"] / "best.pt").is_file()
        ):
            return {
                "skipped": True,
                "run_id": d["run_id"],
                "best_checkpoint": str(root / "checkpoints" / d["run_id"] / "best.pt"),
                "metrics_path": str(mp),
                "val_macro_f1": d["metrics"]["detection"]["macro_f1"],
                "best_threshold": d["detection_threshold"],
            }
    return None


def run_experiment(
    cfg: dict[str, Any],
    *,
    dataset_root: str | Path,
    output_root: str | Path = REPO_ROOT,
    tokenizer: Any | None = None,
    backbone: TextBackbone | None = None,
) -> dict[str, Any]:
    """Train one D2.1-D2.5 experiment on train/validation and export contract artifacts."""
    seed = int(cfg.get("train_seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(
        "cuda"
        if torch.cuda.is_available() and cfg["training"]["device"] == "auto"
        else (cfg["training"]["device"] if cfg["training"]["device"] != "auto" else "cpu")
    )
    fp16 = dev.type == "cuda" and cfg["training"]["precision"] == "fp16"
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["training"]
    mdir = _resolve_mdir(dcfg.get("manifest_dir"))
    exp = cfg["experiment_id"]

    tr_ds = TextClickbaitDataset(
        dataset_root,
        "train",
        manifest_dir=mdir,
        allow_source_csv=bool(dcfg["allow_source_csv"]),
        max_samples=dcfg.get("max_train_samples"),
    )
    va_ds = TextClickbaitDataset(
        dataset_root,
        "validation",
        manifest_dir=mdir,
        allow_source_csv=bool(dcfg["allow_source_csv"]),
        verify_checksums=False,
        max_samples=dcfg.get("max_val_samples"),
    )
    tok = tokenizer or load_tokenizer(mcfg["backbone_id"], mcfg.get("revision"))
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 1

    feat_sec = 0.0
    if exp == "d2_1_frozen_title":
        t_fe = time.perf_counter()
        enc = backbone or TextBackbone.from_pretrained(
            mcfg["backbone_id"],
            revision=mcfg.get("revision"),
            pooling=mcfg["pooling"],
            l2_norm=bool(cfg["text"]["use_e5_prefix"]),
        )
        tr_emb = extract_title_embeddings(
            tr_ds,
            enc,
            tok,
            max_len=int(cfg["text"]["max_length"]),
            word_segment=bool(cfg["text"]["word_segment"]),
            use_e5_prefix=bool(cfg["text"]["use_e5_prefix"]),
            batch_size=int(tcfg["eval_batch_size"]),
            device=dev,
        )
        va_emb = extract_title_embeddings(
            va_ds,
            enc,
            tok,
            max_len=int(cfg["text"]["max_length"]),
            word_segment=bool(cfg["text"]["word_segment"]),
            use_e5_prefix=bool(cfg["text"]["use_e5_prefix"]),
            batch_size=int(tcfg["eval_batch_size"]),
            device=dev,
        )
        feat_sec = time.perf_counter() - t_fe
        tr_prep, va_prep = _prep_d21(tr_ds, tr_emb), _prep_d21(va_ds, va_emb)
        tr_st = va_st = {
            "effective_tokens_mean": 0.0,
            "effective_tokens_p95": 0.0,
            "truncation_rate": 0.0,
            "preprocessing_ms_per_article": 0.0,
        }
        model = build_model(cfg, emb_dim=int(enc.hidden_size)).to(dev)
        del enc
    else:
        bm25 = (
            BM25Scorer().fit([tr_ds[i]["content"] for i in range(len(tr_ds))])
            if cfg["text"]["strategy"] == "rpr_bm25"
            else None
        )
        rpr = load_rpr_cache(cfg["text"].get("rpr_cache_path"))
        tr_prep, tr_st = _encode_split(tr_ds, cfg, tok, bm25, rpr)
        va_prep, va_st = _encode_split(va_ds, cfg, tok, bm25, rpr)
        model = build_model(cfg, backbone=backbone).to(dev)

    prov = tr_ds.provenance
    cfg = _merge(cfg, {"data": {"dataset_version": prov["dataset_version"]}})
    run_id, run_path, meta = _init_run(cfg, output_root, prov["dataset_version"])
    meta.update(
        experiment_id=exp,
        train_seed=seed,
        long_text_strategy=cfg["text"]["strategy"],
        backbone_id=mcfg["backbone_id"],
        dataset_version=prov["dataset_version"],
        dataset_csv_mode=prov["csv_mode"],
        data_csv_sha256=prov["data_csv_sha256"],
        dataset_manifest_sha256=prov["dataset_manifest_sha256"],
        split_assignments_sha256=prov["split_assignments_sha256"],
        label_schema_sha256=prov["label_schema_sha256"],
        label_origin=va_ds.target_origin,
        device=str(dev),
        gpu_name=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
    )
    write_json(run_path / "run.json", meta)
    events = run_path / "events.jsonl"

    collate = _collate_fn(exp, pad_id, int(cfg["text"]["max_chunks"]))
    pin = dev.type == "cuda"
    tr_loader = DataLoader(
        tr_prep,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=collate,
        pin_memory=pin,
    )
    va_loader = DataLoader(
        va_prep,
        batch_size=int(tcfg["eval_batch_size"]),
        shuffle=False,
        collate_fn=collate,
        pin_memory=pin,
    )
    print(
        f"[{mcfg['name']}] Ready ({prov['dataset_version']}): train={len(tr_prep)}, "
        f"val={len(va_prep)}, device={dev}",
        flush=True,
    )

    epochs, accum = int(tcfg["epochs"]), int(tcfg["grad_accum_steps"])
    total_steps = max(1, math.ceil(len(tr_loader) / accum)) * epochs
    head_p = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and n.startswith(("head.", "q_proj.", "k_proj."))
    ]
    enc_p = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith(("head.", "q_proj.", "k_proj."))
    ]
    opt = torch.optim.AdamW(
        [
            g
            for g in (
                {"params": enc_p, "lr": float(tcfg["encoder_lr"])},
                {"params": head_p, "lr": float(tcfg["head_lr"])},
            )
            if g["params"]
        ],
        weight_decay=float(tcfg["weight_decay"]),
    )
    warmup = max(1, int(total_steps * float(tcfg["warmup_ratio"]))) if total_steps > 1 else 0
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (
            (st + 1) / warmup
            if warmup and st < warmup
            else max(
                0.0,
                0.5
                * (
                    1.0 + math.cos(math.pi * min(1.0, (st - warmup) / max(1, total_steps - warmup)))
                ),
            )
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)

    ckpt_dir, res_dir = (
        Path(output_root) / "checkpoints" / run_id,
        Path(output_root) / "results" / run_id,
    )
    best_ckpt = ckpt_dir / "best.pt"
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_f1, best_ep, bad, step = -1.0, 0, 0, 0
    t_tr = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="cb_ckpt_") as tmp_dir:
        local_best = Path(tmp_dir) / "best.pt"
        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for bi, batch in enumerate(tr_loader, 1):
                b = _to_dev(batch, dev)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=fp16):
                    loss, _ = compute_loss(model(b), b["targets"], b["masks"], task="detection")
                scaler.scale(loss / accum).backward()
                loss_sum += float(loss.detach().cpu())
                if bi % accum == 0 or bi == len(tr_loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    prev_scale = scaler.get_scale() if fp16 else None
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    if not fp16 or scaler.get_scale() >= prev_scale:
                        sched.step()
                    step += 1

            va_out = _predict(model, va_loader, dev, fp16)
            f1_05 = float(
                eval_metrics(va_out["logits"], va_out["targets"], va_out["masks"], 0.5)["macro_f1"]
                or 0.0
            )
            ep_loss = loss_sum / max(1, len(tr_loader))
            log_event(
                events,
                event="epoch",
                step=step,
                epoch=ep,
                train_loss=ep_loss,
                val_macro_f1_05=f1_05,
            )
            if f1_05 > best_f1:
                best_f1, best_ep, bad = f1_05, ep, 0
                save_checkpoint(local_best, model, None, metadata=meta, step=step, config=cfg)
            else:
                bad += 1
            print(
                f"[{mcfg['name']}] Epoch {ep}/{epochs} | loss={ep_loss:.4f} | "
                f"val_f1@0.5={f1_05:.4f} | best={best_f1:.4f} | "
                f"elapsed={(time.perf_counter() - t_tr) / 60:.1f}m",
                flush=True,
            )
            if bad >= int(tcfg["early_stopping_patience"]):
                break

        train_sec = time.perf_counter() - t_tr + feat_sec
        vram_mb = (
            float(torch.cuda.max_memory_allocated() / (1024**2)) if dev.type == "cuda" else 0.0
        )
        load_checkpoint(
            local_best,
            model,
            expected_split_sha256=prov["split_assignments_sha256"],
            expected_schema_sha256=prov["label_schema_sha256"],
        )
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp_dst = best_ckpt.with_suffix(".pt.tmp")
        shutil.copy2(local_best, tmp_dst)
        tmp_dst.replace(best_ckpt)
    final = _predict(model, va_loader, dev, fp16)
    thr = tune_threshold(final["logits"], final["targets"], final["masks"])
    write_json(
        best_ckpt.with_name("thresholds.json"),
        {
            "run_id": run_id,
            "selected_on": "validation",
            "detection": thr,
            "split_assignments_sha256": prov["split_assignments_sha256"],
            "label_schema_sha256": prov["label_schema_sha256"],
        },
    )

    m05 = eval_metrics(final["logits"], final["targets"], final["masks"], 0.5)
    mt = eval_metrics(final["logits"], final["targets"], final["masks"], thr)
    recs = [
        prediction_record(
            aid,
            {"detection": final["logits"]},
            i,
            run_id=run_id,
            dataset_version=prov["dataset_version"],
            split="validation",
            task="detection",
            label_origin=va_ds.target_origin,
            detection_threshold=thr,
        )
        for i, aid in enumerate(final["ids"])
    ]
    write_predictions(res_dir / "predictions.jsonl", recs, final["ids"])

    payload = {
        "format_version": "1.0",
        "run_id": run_id,
        "dataset_version": prov["dataset_version"],
        "experiment_id": exp,
        "train_seed": seed,
        "backbone_id": mcfg["backbone_id"],
        "long_text_strategy": cfg["text"]["strategy"],
        "split": "validation",
        "label_origin": va_ds.target_origin,
        "official_benchmark": bool(cfg["evaluation"]["official_benchmark"]),
        "n": len(recs),
        "detection_threshold": thr,
        "fixed_0_5": m05,
        "tuned_on_validation": mt,
        "metrics": {"detection": mt},
        "error_analysis": error_breakdown(
            final["wc"],
            final["targets"].numpy(),
            final["logits"].sigmoid().numpy(),
            thr,
            final["types"].numpy(),
            eval_metadata(va_ds),
        ),
        "compute_profile": {
            "gpu_name": meta["gpu_name"],
            "train_time_total_sec": float(train_sec),
            "best_epoch": best_ep,
            "peak_vram_mb": vram_mb,
            "eval_ms_per_article": float(final["sec"] * 1000.0 / max(1, len(recs))),
            "eval_throughput": float(final["throughput"]),
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "train_tokens": tr_st,
            "val_tokens": va_st,
        },
    }
    write_json(res_dir / "metrics.json", payload)
    return {
        "run_id": run_id,
        "best_checkpoint": str(best_ckpt),
        "metrics_path": str(res_dir / "metrics.json"),
        "val_macro_f1_05": m05["macro_f1"],
        "val_macro_f1": mt["macro_f1"],
        "best_threshold": thr,
    }


def evaluate_frozen(
    ckpt_path: str | Path,
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    split: str = "test",
    gold_csv: str | Path | None = None,
    allow_pseudo_test: bool = False,
    rpr_cache: str | Path | None = None,
    manifest_dir: str | Path | None = None,
    tokenizer: Any | None = None,
    backbone: TextBackbone | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen checkpoint and its `thresholds.json` on gold or pseudo-test."""
    ckpt = Path(ckpt_path)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg, meta = state["config"], state["metadata"]
    thr_doc = json.loads(ckpt.with_name("thresholds.json").read_text(encoding="utf-8"))
    thr = float(thr_doc["detection"])
    mdir = (
        _resolve_mdir(manifest_dir)
        if manifest_dir
        else _resolve_mdir(cfg["data"].get("manifest_dir"))
    )

    ds = TextClickbaitDataset(
        dataset_root,
        split,
        manifest_dir=mdir,
        allow_source_csv=bool(cfg["data"]["allow_source_csv"]),
        allow_pseudo_test=allow_pseudo_test,
        gold_csv=gold_csv,
    )
    prov = ds.provenance
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = dev.type == "cuda" and cfg["training"]["precision"] == "fp16"
    tok = tokenizer or load_tokenizer(cfg["model"]["backbone_id"], cfg["model"].get("revision"))
    pad_id, exp = (int(tok.pad_token_id) if tok.pad_token_id is not None else 1), cfg[
        "experiment_id"
    ]

    if exp == "d2_1_frozen_title":
        enc = backbone or TextBackbone.from_pretrained(
            cfg["model"]["backbone_id"],
            revision=cfg["model"].get("revision"),
            pooling=cfg["model"]["pooling"],
            l2_norm=bool(cfg["text"]["use_e5_prefix"]),
        )
        emb = extract_title_embeddings(
            ds,
            enc,
            tok,
            max_len=int(cfg["text"]["max_length"]),
            word_segment=bool(cfg["text"]["word_segment"]),
            use_e5_prefix=bool(cfg["text"]["use_e5_prefix"]),
            batch_size=int(cfg["training"]["eval_batch_size"]),
            device=dev,
        )
        prep = _prep_d21(ds, emb)
        model = build_model(cfg, emb_dim=int(enc.hidden_size))
    else:
        bm25 = (
            BM25Scorer().fit(
                [
                    r["content"]
                    for r in TextClickbaitDataset(
                        dataset_root,
                        "train",
                        manifest_dir=mdir,
                        verify_checksums=False,
                        allow_source_csv=bool(cfg["data"]["allow_source_csv"]),
                    ).rows
                ]
            )
            if cfg["text"]["strategy"] == "rpr_bm25"
            else None
        )
        prep, _ = _encode_split(
            ds, cfg, tok, bm25, load_rpr_cache(rpr_cache or cfg["text"].get("rpr_cache_path"))
        )
        model = build_model(cfg, backbone=backbone)

    load_checkpoint(
        ckpt,
        model,
        expected_split_sha256=prov["split_assignments_sha256"],
        expected_schema_sha256=prov["label_schema_sha256"],
    )
    pred = _predict(
        model.to(dev),
        DataLoader(
            prep,
            batch_size=int(cfg["training"]["eval_batch_size"]),
            shuffle=False,
            collate_fn=_collate_fn(exp, pad_id, int(cfg["text"]["max_chunks"])),
        ),
        dev,
        fp16,
    )
    mt = eval_metrics(pred["logits"], pred["targets"], pred["masks"], thr)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = [
        prediction_record(
            aid,
            {"detection": pred["logits"]},
            i,
            run_id=meta["run_id"],
            dataset_version=prov["dataset_version"],
            split=split,
            task="detection",
            label_origin=ds.target_origin,
            detection_threshold=thr,
        )
        for i, aid in enumerate(pred["ids"])
    ]
    write_predictions(out_dir / "predictions.jsonl", recs, pred["ids"])
    res = {
        "run_id": meta["run_id"],
        "dataset_version": prov["dataset_version"],
        "split": split,
        "label_origin": ds.target_origin,
        "n": len(recs),
        "checkpoint_sha256": file_sha256(ckpt),
        "detection_threshold": thr,
        "metrics": {"detection": mt},
    }
    write_json(out_dir / "metrics.json", res)
    return res
