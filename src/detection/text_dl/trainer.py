"""Training, validation thresholding, compute profiling, source-fold CV, and frozen evaluation."""

from __future__ import annotations

import copy
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence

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
    load_checkpoint,
    log_event,
    new_run,
    save_checkpoint,
    seed_everything,
    write_json,
)
from src.detection.text_dl.dataset import (
    REPO_ROOT,
    TextClickbaitDataset,
    TrainFittedBM25,
    encode_chunks,
    encode_pair,
    encode_single,
    format_e5,
    load_eval_metadata,
    make_word_segmenter,
    normalize_text,
    pad_1d,
    pad_chunks,
    select_lead_plus_rpr,
    select_relevant_passages,
)
from src.detection.text_dl.features import (
    load_cached_title_embeddings,
    load_hf_tokenizer,
    load_rpr_cache,
)
from src.detection.text_dl.models import TextBackbone, build_model

VALID_EXPERIMENTS = (
    "d2_1_frozen_title",
    "d2_2_finetune_title",
    "d2_3_concat",
    "d2_4_dual_encoder",
    "d2_5_hierarchical",
)
VALID_STRATEGIES = (
    "title_only",
    "head_only",
    "head_tail",
    "chunking",
    "rpr_bm25",
    "rpr_e5",
    "lead_plus_rpr",
)


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if k == "source_folds":
            out[k] = v
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(
    path: str | Path,
    *,
    preset: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load YAML config (`defaults` + optional `presets[preset]` + `overrides`) and validate."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if "defaults" in raw and "presets" in raw:
        cfg = dict(raw["defaults"])
        if "source_folds" in raw:
            cfg["source_folds"] = raw["source_folds"]
        if preset is not None:
            if preset not in raw["presets"]:
                raise ValueError(f"Unknown preset '{preset}'. Choices: {sorted(raw['presets'])}")
            cfg = _merge(cfg, raw["presets"][preset])
    else:
        cfg = dict(raw)
    if overrides:
        cfg = _merge(cfg, overrides)

    active_tasks(cfg["task"])
    if cfg["task"] != "detection" or cfg["seed"] != 20261124:
        raise ValueError("Config requires task='detection' and split seed=20261124")
    if cfg["experiment_id"] not in VALID_EXPERIMENTS:
        raise ValueError(f"Unknown experiment_id: {cfg['experiment_id']}")
    if cfg["text"]["strategy"] not in VALID_STRATEGIES:
        raise ValueError(f"Unknown text strategy: {cfg['text']['strategy']}")
    if not re.fullmatch(r"[a-z0-9-]+", cfg["model"]["name"]):
        raise ValueError("model.name must match [a-z0-9-]+")
    if cfg["experiment_id"] == "d2_1_frozen_title":
        cfg["model"]["freeze_encoder"] = True
    return cfg


def roc_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute exact rank-based ROC-AUC for binary labels `y_true[N]` and scores `y_score[N]`."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ss, sy = s[order], y[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(ss):
        j = i + 1
        while j < len(ss) and ss[j] == ss[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[sy == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_np(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute average precision (PR-AUC) for positive class from binary labels and scores."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return None
    y_sorted = y[np.argsort(-s, kind="mergesort")]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * (tp / np.maximum(1, tp + fp))))


def evaluate_predictions(
    logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor, *, threshold: float = 0.5
) -> dict[str, Any]:
    """Compute contract detection metrics, confusion matrix, ROC-AUC, and PR-AUC."""
    res = compute_metrics(
        {"detection": logits},
        {"detection": targets},
        {"detection": masks},
        task="detection",
        detection_threshold=threshold,
    )["detection"]
    valid = masks.detach().cpu().numpy().reshape(-1).astype(bool)
    y = targets.detach().cpu().numpy().reshape(-1)[valid].astype(np.int64)
    p = logits.detach().cpu().sigmoid().numpy().reshape(-1)[valid]
    pred = (p >= threshold).astype(np.int64)
    res["confusion_matrix"] = {
        "tn": int(((y == 0) & (pred == 0)).sum()),
        "fp": int(((y == 0) & (pred == 1)).sum()),
        "fn": int(((y == 1) & (pred == 0)).sum()),
        "tp": int(((y == 1) & (pred == 1)).sum()),
    }
    res["roc_auc"] = roc_auc_np(y, p)
    res["pr_auc"] = pr_auc_np(y, p)
    res["threshold"] = float(threshold)
    return res


def tune_threshold(
    logits: torch.Tensor,
    targets: torch.Tensor,
    masks: torch.Tensor,
    *,
    t_min: float = 0.1,
    t_max: float = 0.9,
    t_step: float = 0.01,
) -> float:
    """Grid-search validation threshold maximizing binary Macro-F1; ties prefer closer to 0.5."""
    valid = masks.detach().cpu().numpy().reshape(-1).astype(bool)
    y = targets.detach().cpu().numpy().reshape(-1)[valid]
    p = logits.detach().cpu().sigmoid().numpy().reshape(-1)[valid]
    steps = int(round((t_max - t_min) / t_step)) + 1
    best_t, best_f1 = 0.5, -1.0
    for i in range(max(1, steps)):
        t = round(t_min + i * t_step, 4)
        f1 = classification_metrics(y, (p >= t).astype(np.int64), [0, 1])["macro_f1"] or -1.0
        if f1 > best_f1 + 1e-12 or (
            abs(f1 - best_f1) <= 1e-12 and abs(t - 0.5) < abs(best_t - 0.5)
        ):
            best_t, best_f1 = t, f1
    return float(best_t)


def _group_metrics(groups: Sequence[str], y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(groups, dtype=object)
    out: dict[str, Any] = {}
    for g in sorted(set(groups)):
        idx = np.where(arr == g)[0]
        m = classification_metrics(y[idx], pred[idx], [0, 1])
        out[str(g)] = {
            "n": m["n"],
            "macro_f1": m["macro_f1"],
            "clickbait_f1": m["per_class"]["1"]["f1"],
            "clickbait_recall": m["per_class"]["1"]["recall"],
        }
    return out


def stratified_error_analysis(
    *,
    word_counts: Sequence[int],
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    type_targets: np.ndarray,
    eval_meta: dict[str, list[str]],
) -> dict[str, Any]:
    """Break down detection metrics by word-length buckets, clickbait types, source, and TC."""
    wc = np.asarray(word_counts, dtype=np.int64)
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pred = (np.asarray(probs, dtype=np.float64).reshape(-1) >= threshold).astype(np.int64)

    buckets = [
        ("short_<256", wc < 256),
        ("medium_256_658", (wc >= 256) & (wc <= 658)),
        ("long_659_1496", (wc > 658) & (wc <= 1496)),
        ("very_long_>1496", wc > 1496),
    ]
    by_len: dict[str, Any] = {}
    for name, mask in buckets:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            by_len[name] = {"n": 0, "macro_f1": None}
        else:
            m = classification_metrics(y[idx], pred[idx], [0, 1])
            by_len[name] = {
                "n": m["n"],
                "macro_f1": m["macro_f1"],
                "clickbait_f1": m["per_class"]["1"]["f1"],
            }

    by_type = {}
    for i, t_name in enumerate(TYPES):
        idx = np.where(type_targets[:, i] > 0.5)[0]
        by_type[t_name] = (
            {"n": 0, "clickbait_recall": None}
            if len(idx) == 0
            else {"n": int(len(idx)), "clickbait_recall": float((pred[idx] == 1).mean())}
        )

    return {
        "by_content_word_length": by_len,
        "by_clickbait_type": by_type,
        "by_source": _group_metrics(eval_meta["source"], y, pred),
        "by_consistency_tc": _group_metrics(eval_meta["consistency_tc"], y, pred),
    }


class _ListDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


def _resolve_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return torch.amp.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype, enabled=True)


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = {
                dk: dv.to(device, non_blocking=True) if isinstance(dv, torch.Tensor) else dv
                for dk, dv in v.items()
            }
        else:
            out[k] = v
    return out


def _seed_train(seed: int, deterministic: bool) -> None:
    if deterministic:
        seed_everything(seed)
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _encode_sample_text(
    title: str,
    content: str,
    *,
    aid: str,
    cfg: dict[str, Any],
    tokenizer: Any,
    seg_fn: Callable[[str], str],
    bm25: TrainFittedBM25 | None = None,
    rpr_cache: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    exp_id = cfg["experiment_id"]
    tcfg = cfg["text"]
    strat = tcfg["strategy"]
    max_len = int(tcfg["max_length"])
    max_title = int(tcfg["max_title_tokens"])
    head_ratio = float(tcfg["head_ratio"])
    use_e5 = bool(tcfg["use_e5_prefix"])

    raw_t, raw_c = normalize_text(title), normalize_text(content)
    title_txt = format_e5(seg_fn(raw_t), role="query", use_prefix=use_e5)

    def _select_body(budget_toks: int) -> str:
        if strat == "lead_plus_rpr":
            return select_lead_plus_rpr(
                raw_t,
                raw_c,
                lead_words=int(tcfg.get("lead_words", 40)),
                window_words=int(tcfg["passage_words"]),
            )
        if strat in ("rpr_bm25", "rpr_e5"):
            cached = (rpr_cache or {}).get(aid)
            if strat == "rpr_e5" and cached is None:
                raise ValueError(f"Missing dense RPR cache entry for '{aid}'")
            return select_relevant_passages(
                raw_t,
                raw_c,
                budget_tokens=budget_toks,
                tokenizer=tokenizer,
                scores=cached["scores"] if cached else None,
                bm25=bm25,
                passage_words=int(tcfg["passage_words"]),
                overlap_words=int(tcfg["passage_overlap_words"]),
                passages_override=cached.get("passages") if cached else None,
            )
        return raw_c

    if exp_id in ("d2_1_frozen_title", "d2_2_finetune_title"):
        t_ids = tokenizer.encode(title_txt, add_special_tokens=False)
        seq, st = encode_single(t_ids, tokenizer=tokenizer, max_length=max_len)
        return {"input_ids": seq}, st

    if exp_id == "d2_3_concat":
        t_ids = tokenizer.encode(title_txt, add_special_tokens=False)
        body = _select_body(max(16, max_len - min(len(t_ids), max_title) - 3))
        c_ids = tokenizer.encode(seg_fn(body), add_special_tokens=False)
        seq, st = encode_pair(
            t_ids,
            c_ids,
            tokenizer=tokenizer,
            max_length=max_len,
            max_title_tokens=max_title,
            strategy="head_tail" if strat == "head_tail" else "head_only",
            head_ratio=head_ratio,
        )
        return {"input_ids": seq}, st

    if exp_id == "d2_4_dual_encoder":
        t_ids = tokenizer.encode(title_txt, add_special_tokens=False)
        body = _select_body(max(16, max_len - 2))
        c_ids = tokenizer.encode(
            format_e5(seg_fn(body), role="passage", use_prefix=use_e5), add_special_tokens=False
        )
        t_seq, t_st = encode_single(t_ids, tokenizer=tokenizer, max_length=max_title + 2)
        c_seq, c_st = encode_single(
            c_ids,
            tokenizer=tokenizer,
            max_length=max_len,
            strategy="head_tail" if strat == "head_tail" else "head_only",
            head_ratio=head_ratio,
        )
        st = {
            "effective_tokens": t_st["effective_tokens"] + c_st["effective_tokens"],
            "truncated": c_st["truncated"],
        }
        return {"title_input_ids": t_seq, "content_input_ids": c_seq}, st

    t_ids = tokenizer.encode(title_txt, add_special_tokens=False)
    c_ids = tokenizer.encode(seg_fn(raw_c), add_special_tokens=False)
    t_seq, _ = encode_single(t_ids, tokenizer=tokenizer, max_length=max_title + 2)
    chunks, st = encode_chunks(
        t_ids,
        c_ids,
        tokenizer=tokenizer,
        chunk_length=int(tcfg["chunk_length"]),
        max_chunks=int(tcfg["max_chunks"]),
        chunk_stride=int(tcfg["chunk_stride"]),
        max_title_tokens=max_title,
        title_aware=bool(tcfg["title_aware_chunks"]),
    )
    return {"title_input_ids": t_seq, "chunk_input_ids": chunks}, st


def _prepare_split(
    dataset: TextClickbaitDataset,
    *,
    cfg: dict[str, Any],
    tokenizer: Any,
    seg_fn: Callable[[str], str],
    bm25: TrainFittedBM25 | None = None,
    rpr_cache: dict[str, dict[str, Any]] | None = None,
) -> tuple[_ListDataset, dict[str, float]]:
    t0 = time.perf_counter()
    items, stats = [], []
    for i in range(len(dataset)):
        s = dataset[i]
        enc, st = _encode_sample_text(
            s["title"],
            s["content"],
            aid=s["article_id"],
            cfg=cfg,
            tokenizer=tokenizer,
            seg_fn=seg_fn,
            bm25=bm25,
            rpr_cache=rpr_cache,
        )
        stats.append(st)
        items.append(
            {
                "article_id": s["article_id"],
                "word_count": len(normalize_text(s["content"]).split()),
                "encoded": enc,
                "targets": s["targets"],
                "masks": s["masks"],
            }
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    eff = np.asarray([x["effective_tokens"] for x in stats], dtype=np.float64)
    trunc = np.asarray([1.0 if x["truncated"] else 0.0 for x in stats], dtype=np.float64)
    summary = {
        "effective_tokens_mean": float(eff.mean()) if len(eff) else 0.0,
        "effective_tokens_p95": float(np.percentile(eff, 95)) if len(eff) else 0.0,
        "truncation_rate": float(trunc.mean()) if len(trunc) else 0.0,
        "preprocessing_ms_per_article": float(elapsed_ms / max(1, len(items))),
    }
    return _ListDataset(items), summary


def _make_embedding_dataset(ds: TextClickbaitDataset, emb: torch.Tensor) -> _ListDataset:
    items = []
    for i in range(len(ds)):
        s = ds[i]
        items.append(
            {
                "article_id": s["article_id"],
                "word_count": len(normalize_text(s["content"]).split()),
                "encoded": {"embeddings": emb[i]},
                "targets": s["targets"],
                "masks": s["masks"],
            }
        )
    return _ListDataset(items)


def _make_collate(exp_id: str, pad_id: int, max_chunks: int):
    def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "article_id": [b["article_id"] for b in batch],
            "word_count": [b["word_count"] for b in batch],
            "targets": {
                k: torch.from_numpy(np.stack([b["targets"][k] for b in batch]))
                for k in batch[0]["targets"]
            },
            "masks": {
                k: torch.from_numpy(np.stack([b["masks"][k] for b in batch]))
                for k in batch[0]["masks"]
            },
        }
        if exp_id in ("d2_1_frozen_title", "d2_2_finetune_title", "d2_3_concat"):
            if "embeddings" in batch[0]["encoded"]:
                out["embeddings"] = torch.stack([b["encoded"]["embeddings"] for b in batch])
            else:
                ids, mask = pad_1d([b["encoded"]["input_ids"] for b in batch], pad_id)
                out["input_ids"] = torch.from_numpy(ids)
                out["attention_mask"] = torch.from_numpy(mask)
        elif exp_id == "d2_4_dual_encoder":
            ti, tm = pad_1d([b["encoded"]["title_input_ids"] for b in batch], pad_id)
            ci, cm = pad_1d([b["encoded"]["content_input_ids"] for b in batch], pad_id)
            out["title_input_ids"] = torch.from_numpy(ti)
            out["title_attention_mask"] = torch.from_numpy(tm)
            out["content_input_ids"] = torch.from_numpy(ci)
            out["content_attention_mask"] = torch.from_numpy(cm)
        else:
            ti, tm = pad_1d([b["encoded"]["title_input_ids"] for b in batch], pad_id)
            ci, cm, chm = pad_chunks(
                [b["encoded"]["chunk_input_ids"] for b in batch], pad_id, max_chunks
            )
            out["title_input_ids"] = torch.from_numpy(ti)
            out["title_attention_mask"] = torch.from_numpy(tm)
            out["chunk_input_ids"] = torch.from_numpy(ci)
            out["chunk_attention_mask"] = torch.from_numpy(cm)
            out["chunk_mask"] = torch.from_numpy(chm)
        return out

    return _collate


@torch.inference_mode()
def _extract_online_embeddings(
    backbone: TextBackbone,
    prep: _ListDataset,
    *,
    pad_id: int,
    batch_size: int,
    device: torch.device,
    precision: str,
) -> _ListDataset:
    backbone.to(device).eval()
    loader = DataLoader(
        prep,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_make_collate("d2_2_finetune_title", pad_id, 1),
    )
    vecs = []
    for batch in loader:
        b = _to_device(batch, device)
        with _autocast(device, precision):
            vecs.append(backbone(b["input_ids"], b["attention_mask"]).float().cpu())
    stacked = torch.cat(vecs, dim=0)
    return _ListDataset(
        [{**item, "encoded": {"embeddings": stacked[i]}} for i, item in enumerate(prep.items)]
    )


@torch.inference_mode()
def _predict_loader(
    model: nn.Module, loader: DataLoader, device: torch.device, precision: str
) -> dict[str, Any]:
    model.eval()
    logits, targets, masks, t_targets, ids, wcs = [], [], [], [], [], []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        b = _to_device(batch, device)
        with _autocast(device, precision):
            logits.append(model(b)["detection"].float().cpu())
        targets.append(batch["targets"]["detection"])
        masks.append(batch["masks"]["detection"])
        t_targets.append(batch["targets"]["types"])
        ids.extend(batch["article_id"])
        wcs.extend(batch["word_count"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec = max(1e-6, time.perf_counter() - t0)
    return {
        "article_id": ids,
        "word_count": wcs,
        "logits": torch.cat(logits),
        "targets": torch.cat(targets),
        "masks": torch.cat(masks),
        "type_targets": torch.cat(t_targets),
        "eval_sec": sec,
        "throughput": float(len(ids) / sec),
    }


@torch.inference_mode()
def _measure_bs1_latency(
    model: nn.Module,
    prep: _ListDataset,
    *,
    exp_id: str,
    pad_id: int,
    max_chunks: int,
    device: torch.device,
    precision: str,
    n: int,
) -> float:
    count = min(n, len(prep))
    if count <= 0:
        return 0.0
    model.eval()
    loader = DataLoader(
        _ListDataset(prep.items[:count]),
        batch_size=1,
        shuffle=False,
        collate_fn=_make_collate(exp_id, pad_id, max_chunks),
    )
    for i, batch in enumerate(loader):
        if i >= 2:
            break
        with _autocast(device, precision):
            model(_to_device(batch, device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        with _autocast(device, precision):
            model(_to_device(batch, device))
    if device.type == "cuda":
        torch.cuda.synchronize()
    return float(((time.perf_counter() - t0) * 1000.0) / count)


def _make_optimizer(model: nn.Module, cfg: dict[str, Any], total_steps: int):
    tcfg = cfg["training"]
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    groups = []
    for is_head in (False, True):
        for decay in (True, False):
            params = [
                p
                for name, p in model.named_parameters()
                if p.requires_grad
                and (name.startswith(("head.", "attn.", "q_proj.", "k_proj.")) == is_head)
                and ((not any(nd in name for nd in no_decay)) == decay)
            ]
            if params:
                groups.append(
                    {
                        "params": params,
                        "lr": float(tcfg["head_lr"] if is_head else tcfg["encoder_lr"]),
                        "weight_decay": float(tcfg["weight_decay"]) if decay else 0.0,
                    }
                )
    opt = torch.optim.AdamW(groups)
    warmup = max(1, int(total_steps * float(tcfg["warmup_ratio"]))) if total_steps > 1 else 0

    def lr_fn(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)


def _train_loop(
    model: nn.Module,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    *,
    cfg: dict[str, Any],
    device: torch.device,
    precision: str,
    on_epoch: Callable[[int, int, float, float, torch.optim.Optimizer, bool], None] | None = None,
) -> dict[str, Any]:
    """Train with AMP, gradient accumulation, cosine warmup, and early stopping on val F1@0.5."""
    tcfg = cfg["training"]
    epochs, accum = int(tcfg["epochs"]), int(tcfg["grad_accum_steps"])
    opt, sched = _make_optimizer(model, cfg, max(1, math.ceil(len(tr_loader) / accum)) * epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and precision == "fp16"))

    best_f1, best_ep, no_imp, step = -1.0, 0, 0, 0
    best_state: dict[str, torch.Tensor] | None = None
    ep_secs: list[float] = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for bi, batch in enumerate(tr_loader, start=1):
            b = _to_device(batch, device)
            with _autocast(device, precision):
                loss, _ = compute_loss(model(b), b["targets"], b["masks"], task="detection")
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss at epoch {ep}, batch {bi}")
            scaler.scale(loss / accum).backward()
            loss_sum += float(loss.detach().cpu())
            if bi % accum == 0 or bi == len(tr_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], float(tcfg["max_grad_norm"])
                )
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1

        ep_secs.append(time.perf_counter() - t_ep)
        va_out = _predict_loader(model, va_loader, device, precision)
        va_m05 = evaluate_predictions(
            va_out["logits"], va_out["targets"], va_out["masks"], threshold=0.5
        )
        f1_05 = float(va_m05["macro_f1"] or 0.0)
        improved = f1_05 > best_f1
        if improved:
            best_f1, best_ep, no_imp = f1_05, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_imp += 1
        if on_epoch is not None:
            on_epoch(ep, step, loss_sum / max(1, len(tr_loader)), f1_05, opt, improved)
        if no_imp >= int(tcfg["early_stopping_patience"]):
            break

    return {
        "best_state": best_state,
        "best_epoch": best_ep,
        "step": step,
        "train_sec": time.perf_counter() - t_start,
        "mean_epoch_sec": float(np.mean(ep_secs)) if ep_secs else 0.0,
    }


def _prepare_train_val(
    cfg: dict[str, Any],
    train_ds: TextClickbaitDataset,
    val_ds: TextClickbaitDataset,
    *,
    device: torch.device,
    precision: str,
    tokenizer: Any | None = None,
    backbone: TextBackbone | None = None,
) -> dict[str, Any]:
    exp_id, mcfg, tcfg = cfg["experiment_id"], cfg["model"], cfg["training"]
    eval_bs = int(tcfg["eval_batch_size"])
    if exp_id == "d2_1_frozen_title" and mcfg.get("feature_cache_dir"):
        tr_emb, cache_settings = load_cached_title_embeddings(mcfg["feature_cache_dir"], train_ds)
        va_emb, _ = load_cached_title_embeddings(mcfg["feature_cache_dir"], val_ds)
        zero_stats = {
            "effective_tokens_mean": 0.0,
            "effective_tokens_p95": 0.0,
            "truncation_rate": 0.0,
            "preprocessing_ms_per_article": 0.0,
        }
        return {
            "train_prep": _make_embedding_dataset(train_ds, tr_emb),
            "val_prep": _make_embedding_dataset(val_ds, va_emb),
            "train_stats": zero_stats,
            "val_stats": zero_stats,
            "pad_id": 1,
            "feat_sec": 0.0,
            "cache_settings": cache_settings,
            "embedding_dim": int(tr_emb.shape[-1]),
        }

    tok = tokenizer or load_hf_tokenizer(mcfg["backbone_id"], mcfg.get("revision"))
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 1
    bm25 = (
        TrainFittedBM25().fit([train_ds[i]["content"] for i in range(len(train_ds))])
        if cfg["text"]["strategy"] == "rpr_bm25"
        else None
    )
    rpr_cache = load_rpr_cache(cfg["text"].get("rpr_cache_path"))
    seg_fn = make_word_segmenter(bool(cfg["text"]["word_segment"]))
    tr_prep, tr_stats = _prepare_split(
        train_ds, cfg=cfg, tokenizer=tok, seg_fn=seg_fn, bm25=bm25, rpr_cache=rpr_cache
    )
    va_prep, va_stats = _prepare_split(
        val_ds, cfg=cfg, tokenizer=tok, seg_fn=seg_fn, bm25=bm25, rpr_cache=rpr_cache
    )

    feat_sec, emb_dim = 0.0, None
    if exp_id == "d2_1_frozen_title":
        t_fe = time.perf_counter()
        enc = backbone or TextBackbone.from_pretrained(
            mcfg["backbone_id"],
            revision=mcfg.get("revision"),
            pooling=mcfg["pooling"],
            l2_normalize=bool(cfg["text"]["use_e5_prefix"]),
        )
        tr_prep = _extract_online_embeddings(
            enc, tr_prep, pad_id=pad_id, batch_size=eval_bs, device=device, precision=precision
        )
        va_prep = _extract_online_embeddings(
            enc, va_prep, pad_id=pad_id, batch_size=eval_bs, device=device, precision=precision
        )
        feat_sec, emb_dim = time.perf_counter() - t_fe, int(enc.hidden_size)
        del enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "train_prep": tr_prep,
        "val_prep": va_prep,
        "train_stats": tr_stats,
        "val_stats": va_stats,
        "pad_id": pad_id,
        "feat_sec": feat_sec,
        "cache_settings": None,
        "embedding_dim": emb_dim,
    }


def run_experiment(
    cfg: dict[str, Any],
    *,
    dataset_root: str | Path,
    output_root: str | Path = REPO_ROOT,
    tokenizer: Any | None = None,
    backbone: TextBackbone | None = None,
) -> dict[str, Any]:
    """Run one detection experiment on official train/validation splits and write all artifacts."""
    train_seed = int(cfg.get("train_seed", 42))
    _seed_train(train_seed, bool(cfg["training"].get("deterministic", False)))

    device = _resolve_device(cfg["training"]["device"])
    precision = cfg["training"]["precision"] if device.type == "cuda" else "fp32"
    dcfg, mcfg, tcfg = cfg["data"], cfg["model"], cfg["training"]
    mdir = Path(dcfg["manifest_dir"])
    if not mdir.is_absolute():
        mdir = REPO_ROOT / mdir

    train_ds = TextClickbaitDataset(
        dataset_root,
        "train",
        manifest_dir=mdir,
        allow_source_csv=bool(dcfg["allow_source_csv"]),
        max_samples=dcfg.get("max_train_samples"),
    )
    val_ds = TextClickbaitDataset(
        dataset_root,
        "validation",
        manifest_dir=mdir,
        allow_source_csv=bool(dcfg["allow_source_csv"]),
        verify_checksums=False,
        max_samples=dcfg.get("max_val_samples"),
    )
    bundle = _prepare_train_val(
        cfg,
        train_ds,
        val_ds,
        device=device,
        precision=precision,
        tokenizer=tokenizer,
        backbone=backbone,
    )
    model = build_model(
        cfg,
        backbone=None if bundle["embedding_dim"] is not None else backbone,
        embedding_dim=bundle["embedding_dim"],
    ).to(device)

    run_id, run_path, meta = new_run(cfg, output_root)
    prov = train_ds.provenance
    meta.update(
        {
            "experiment_id": cfg["experiment_id"],
            "train_seed": train_seed,
            "split_seed": int(cfg["seed"]),
            "long_text_strategy": cfg["text"]["strategy"],
            "backbone_id": mcfg["backbone_id"],
            "backbone_revision": mcfg.get("revision"),
            "thaw_layers": mcfg.get("thaw_layers"),
            "feature_cache_settings": bundle["cache_settings"],
            "dataset_version": prov["dataset_version"],
            "dataset_csv_mode": prov["csv_mode"],
            "data_csv_sha256": prov["data_csv_sha256"],
            "dataset_manifest_sha256": prov["dataset_manifest_sha256"],
            "split_assignments_sha256": prov["split_assignments_sha256"],
            "label_schema_sha256": prov["label_schema_sha256"],
            "label_origin": val_ds.target_origin,
            "official_benchmark": bool(cfg["evaluation"]["official_benchmark"]),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "precision": precision,
        }
    )
    write_json(run_path / "run.json", meta)
    events = run_path / "events.jsonl"
    log_event(
        events,
        event="start",
        run_id=run_id,
        experiment_id=cfg["experiment_id"],
        train_seed=train_seed,
    )

    exp_id, max_chunks = cfg["experiment_id"], int(cfg["text"]["max_chunks"])
    collate = _make_collate(exp_id, bundle["pad_id"], max_chunks)
    workers = int(tcfg["num_workers"]) if device.type == "cuda" else 0
    tr_loader = DataLoader(
        bundle["train_prep"],
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(train_seed),
        collate_fn=collate,
    )
    va_loader = DataLoader(
        bundle["val_prep"],
        batch_size=int(tcfg["eval_batch_size"]),
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )

    ckpt_dir = Path(output_root) / "checkpoints" / run_id
    res_dir = Path(output_root) / "results" / run_id
    best_ckpt, last_ckpt = ckpt_dir / "best.pt", ckpt_dir / "last.pt"

    def _on_epoch(ep, step, tr_loss, val_f1, opt, improved):
        log_event(
            events, event="epoch", step=step, epoch=ep, train_loss=tr_loss, val_macro_f1_05=val_f1
        )
        save_checkpoint(last_ckpt, model, opt, metadata=meta, step=step, config=cfg)
        if improved:
            save_checkpoint(best_ckpt, model, opt, metadata=meta, step=step, config=cfg)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tr_info = _train_loop(
        model, tr_loader, va_loader, cfg=cfg, device=device, precision=precision, on_epoch=_on_epoch
    )
    peak_vram = (
        float(torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else 0.0
    )

    load_checkpoint(
        best_ckpt,
        model,
        expected_split_sha256=prov["split_assignments_sha256"],
        expected_schema_sha256=prov["label_schema_sha256"],
    )
    final_va = _predict_loader(model, va_loader, device, precision)
    ecfg = cfg["evaluation"]
    best_thr = (
        tune_threshold(final_va["logits"], final_va["targets"], final_va["masks"])
        if ecfg["tune_threshold"]
        else 0.5
    )
    thr_path = best_ckpt.with_name("thresholds.json")
    write_json(
        thr_path,
        {
            "run_id": run_id,
            "selected_on": "validation",
            "detection": best_thr,
            "split_assignments_sha256": prov["split_assignments_sha256"],
            "label_schema_sha256": prov["label_schema_sha256"],
        },
    )

    m_05 = evaluate_predictions(
        final_va["logits"], final_va["targets"], final_va["masks"], threshold=0.5
    )
    m_tuned = evaluate_predictions(
        final_va["logits"], final_va["targets"], final_va["masks"], threshold=best_thr
    )
    lat_ms = _measure_bs1_latency(
        model,
        bundle["val_prep"],
        exp_id=exp_id,
        pad_id=bundle["pad_id"],
        max_chunks=max_chunks,
        device=device,
        precision=precision,
        n=int(ecfg["benchmark_latency_samples"]),
    )
    records = [
        prediction_record(
            aid,
            {"detection": final_va["logits"]},
            i,
            run_id=run_id,
            dataset_version=prov["dataset_version"],
            split="validation",
            task="detection",
            label_origin=val_ds.target_origin,
            detection_threshold=best_thr,
        )
        for i, aid in enumerate(final_va["article_id"])
    ]
    write_predictions(res_dir / "predictions.jsonl", records, final_va["article_id"])

    payload = {
        "format_version": "1.0",
        "run_id": run_id,
        "experiment_id": exp_id,
        "train_seed": train_seed,
        "backbone_id": mcfg["backbone_id"],
        "long_text_strategy": cfg["text"]["strategy"],
        "split": "validation",
        "label_origin": val_ds.target_origin,
        "official_benchmark": bool(ecfg["official_benchmark"]),
        "n": len(records),
        "detection_threshold": best_thr,
        "fixed_0_5": m_05,
        "tuned_on_validation": m_tuned,
        "metrics": {"detection": m_tuned},
        "error_analysis": stratified_error_analysis(
            word_counts=final_va["word_count"],
            y_true=final_va["targets"].numpy(),
            probs=final_va["logits"].sigmoid().numpy(),
            threshold=best_thr,
            type_targets=final_va["type_targets"].numpy(),
            eval_meta=load_eval_metadata(val_ds),
        ),
        "compute_profile": {
            "device": str(device),
            "gpu_name": meta["gpu_name"],
            "precision": precision,
            "train_time_total_sec": float(tr_info["train_sec"] + bundle["feat_sec"]),
            "train_time_per_epoch_sec": tr_info["mean_epoch_sec"],
            "best_epoch": tr_info["best_epoch"],
            "peak_vram_mb": peak_vram,
            "eval_throughput_articles_per_sec": final_va["throughput"],
            "eval_latency_ms_per_article_bs1": lat_ms,
            "total_params": int(sum(p.numel() for p in model.parameters())),
            "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "train_tokens": bundle["train_stats"],
            "val_tokens": bundle["val_stats"],
        },
    }
    write_json(res_dir / "metrics.json", payload)
    log_event(
        events,
        event="complete",
        step=tr_info["step"],
        val_macro_f1_05=m_05["macro_f1"],
        val_macro_f1=m_tuned["macro_f1"],
        peak_vram_mb=peak_vram,
    )
    return {
        "run_id": run_id,
        "best_checkpoint": str(best_ckpt),
        "thresholds_path": str(thr_path),
        "metrics_path": str(res_dir / "metrics.json"),
        "predictions_path": str(res_dir / "predictions.jsonl"),
        "val_macro_f1_05": m_05["macro_f1"],
        "val_macro_f1": m_tuned["macro_f1"],
        "val_roc_auc": m_tuned["roc_auc"],
        "best_threshold": best_thr,
    }


def run_source_folds(
    cfg: dict[str, Any],
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    seeds: Sequence[int] = (42,),
    tokenizer: Any | None = None,
    backbone_factory: Callable[[], TextBackbone] | None = None,
) -> dict[str, Any]:
    """Run source-held-out CV strictly on `train + validation` (test split stays untouched)."""
    folds = cfg.get("source_folds")
    if not folds:
        raise ValueError("Config is missing `source_folds` mapping")
    device = _resolve_device(cfg["training"]["device"])
    precision = cfg["training"]["precision"] if device.type == "cuda" else "fp32"
    dcfg, tcfg = cfg["data"], cfg["training"]
    mdir = Path(dcfg["manifest_dir"])
    if not mdir.is_absolute():
        mdir = REPO_ROOT / mdir

    train_ds = TextClickbaitDataset(
        dataset_root,
        "train",
        manifest_dir=mdir,
        allow_source_csv=bool(dcfg["allow_source_csv"]),
        max_samples=dcfg.get("max_train_samples"),
    )
    val_ds = TextClickbaitDataset(
        dataset_root,
        "validation",
        manifest_dir=mdir,
        allow_source_csv=bool(dcfg["allow_source_csv"]),
        verify_checksums=False,
        max_samples=dcfg.get("max_val_samples"),
    )
    pool_sources = np.asarray(
        load_eval_metadata(train_ds)["source"] + load_eval_metadata(val_ds)["source"], dtype=object
    )
    bundle = _prepare_train_val(
        cfg,
        train_ds,
        val_ds,
        device=device,
        precision=precision,
        tokenizer=tokenizer,
        backbone=backbone_factory() if backbone_factory else None,
    )
    pool_items = bundle["train_prep"].items + bundle["val_prep"].items

    fold_names = list(folds)
    exp_id, max_chunks = cfg["experiment_id"], int(cfg["text"]["max_chunks"])
    collate = _make_collate(exp_id, bundle["pad_id"], max_chunks)
    per_fold: dict[str, Any] = {}

    for i, test_fold in enumerate(fold_names):
        val_fold = fold_names[(i + 1) % len(fold_names)]
        te_mask = np.isin(pool_sources, folds[test_fold])
        va_mask = np.isin(pool_sources, folds[val_fold])
        tr_mask = ~(te_mask | va_mask)
        if not (tr_mask.any() and va_mask.any() and te_mask.any()):
            continue

        tr_sub = _ListDataset([pool_items[idx] for idx in np.where(tr_mask)[0]])
        va_sub = _ListDataset([pool_items[idx] for idx in np.where(va_mask)[0]])
        te_sub = _ListDataset([pool_items[idx] for idx in np.where(te_mask)[0]])
        va_loader = DataLoader(
            va_sub, batch_size=int(tcfg["eval_batch_size"]), shuffle=False, collate_fn=collate
        )
        te_loader = DataLoader(
            te_sub, batch_size=int(tcfg["eval_batch_size"]), shuffle=False, collate_fn=collate
        )

        fold_runs = []
        for s in seeds:
            _seed_train(int(s), bool(tcfg.get("deterministic", False)))
            tr_loader = DataLoader(
                tr_sub,
                batch_size=int(tcfg["batch_size"]),
                shuffle=True,
                generator=torch.Generator().manual_seed(int(s)),
                collate_fn=collate,
            )
            bb = (
                backbone_factory()
                if (backbone_factory and bundle["embedding_dim"] is None)
                else None
            )
            model = build_model(cfg, backbone=bb, embedding_dim=bundle["embedding_dim"]).to(device)
            info = _train_loop(
                model, tr_loader, va_loader, cfg=cfg, device=device, precision=precision
            )
            model.load_state_dict(info["best_state"])
            va_out = _predict_loader(model, va_loader, device, precision)
            thr = tune_threshold(va_out["logits"], va_out["targets"], va_out["masks"])
            te_out = _predict_loader(model, te_loader, device, precision)
            m = evaluate_predictions(
                te_out["logits"], te_out["targets"], te_out["masks"], threshold=thr
            )
            fold_runs.append(
                {
                    "seed": int(s),
                    "threshold": thr,
                    "macro_f1": m["macro_f1"],
                    "clickbait_f1": m["per_class"]["1"]["f1"],
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                }
            )
        per_fold[test_fold] = {
            "sources": folds[test_fold],
            "n_held_out": len(te_sub),
            "macro_f1_mean": float(np.mean([r["macro_f1"] for r in fold_runs])),
            "clickbait_f1_mean": float(np.mean([r["clickbait_f1"] for r in fold_runs])),
            "pr_auc_mean": float(
                np.mean([r["pr_auc"] for r in fold_runs if r["pr_auc"] is not None])
            ),
            "per_seed": fold_runs,
        }

    macro_vals = [v["macro_f1_mean"] for v in per_fold.values()]
    cb_vals = [v["clickbait_f1_mean"] for v in per_fold.values()]
    summary = {
        "mode": "source_folds_diagnostic",
        "split_pool": "train+validation",
        "experiment_id": exp_id,
        "backbone_id": cfg["model"]["backbone_id"],
        "long_text_strategy": cfg["text"]["strategy"],
        "official_benchmark": False,
        "mean_over_folds": {
            "macro_f1": float(np.mean(macro_vals)) if macro_vals else None,
            "macro_f1_std": float(np.std(macro_vals)) if macro_vals else None,
            "clickbait_f1": float(np.mean(cb_vals)) if cb_vals else None,
        },
        "per_fold": per_fold,
    }
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    write_json(out_path / "source_folds_metrics.json", summary)
    return summary


def evaluate_frozen(
    checkpoint_path: str | Path,
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    split: str = "test",
    gold_csv: str | Path | None = None,
    allow_pseudo_test: bool = False,
    rpr_cache_path: str | Path | None = None,
    manifest_dir: str | Path | None = None,
    device_pref: str = "auto",
    tokenizer: Any | None = None,
    backbone: TextBackbone | None = None,
) -> dict[str, Any]:
    """Evaluate a frozen checkpoint and its companion `thresholds.json` without re-tuning."""
    ckpt = Path(checkpoint_path)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg, meta = state["config"], state["metadata"]
    thr_path = ckpt.with_name("thresholds.json")
    thr_doc = json.loads(thr_path.read_text(encoding="utf-8"))
    frozen_thr = float(thr_doc["detection"])

    mdir = Path(manifest_dir) if manifest_dir else Path(cfg["data"]["manifest_dir"])
    if not mdir.is_absolute():
        mdir = REPO_ROOT / mdir
    ds = TextClickbaitDataset(
        dataset_root,
        split,
        manifest_dir=mdir,
        allow_source_csv=bool(cfg["data"]["allow_source_csv"]),
        allow_pseudo_test=allow_pseudo_test,
        gold_csv=gold_csv,
    )
    prov = ds.provenance
    if thr_doc["split_assignments_sha256"] != prov["split_assignments_sha256"]:
        raise ValueError("thresholds.json split_assignments_sha256 mismatch")

    device = _resolve_device(device_pref)
    precision = cfg["training"]["precision"] if device.type == "cuda" else "fp32"
    tok = tokenizer or load_hf_tokenizer(cfg["model"]["backbone_id"], cfg["model"].get("revision"))
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 1
    bm25 = None
    if cfg["text"]["strategy"] == "rpr_bm25":
        tr_ds = TextClickbaitDataset(
            dataset_root,
            "train",
            manifest_dir=mdir,
            verify_checksums=False,
            allow_source_csv=bool(cfg["data"]["allow_source_csv"]),
        )
        bm25 = TrainFittedBM25().fit([tr_ds[i]["content"] for i in range(len(tr_ds))])

    prep, tok_stats = _prepare_split(
        ds,
        cfg=cfg,
        tokenizer=tok,
        seg_fn=make_word_segmenter(bool(cfg["text"]["word_segment"])),
        bm25=bm25,
        rpr_cache=load_rpr_cache(rpr_cache_path or cfg["text"].get("rpr_cache_path")),
    )
    exp_id = cfg["experiment_id"]
    if exp_id == "d2_1_frozen_title":
        enc = backbone or TextBackbone.from_pretrained(
            cfg["model"]["backbone_id"],
            revision=cfg["model"].get("revision"),
            pooling=cfg["model"]["pooling"],
            l2_normalize=bool(cfg["text"]["use_e5_prefix"]),
        )
        prep = _extract_online_embeddings(
            enc,
            prep,
            pad_id=pad_id,
            batch_size=int(cfg["training"]["eval_batch_size"]),
            device=device,
            precision=precision,
        )
        model = build_model(cfg, embedding_dim=int(enc.hidden_size))
    else:
        model = build_model(cfg, backbone=backbone)

    load_checkpoint(
        ckpt,
        model,
        expected_split_sha256=prov["split_assignments_sha256"],
        expected_schema_sha256=prov["label_schema_sha256"],
    )
    loader = DataLoader(
        prep,
        batch_size=int(cfg["training"]["eval_batch_size"]),
        shuffle=False,
        collate_fn=_make_collate(exp_id, pad_id, int(cfg["text"]["max_chunks"])),
    )
    pred = _predict_loader(model.to(device), loader, device, precision)

    m_05 = evaluate_predictions(pred["logits"], pred["targets"], pred["masks"], threshold=0.5)
    m_frozen = evaluate_predictions(
        pred["logits"], pred["targets"], pred["masks"], threshold=frozen_thr
    )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [
        prediction_record(
            aid,
            {"detection": pred["logits"]},
            i,
            run_id=meta["run_id"],
            dataset_version=prov["dataset_version"],
            split=split,
            task="detection",
            label_origin=ds.target_origin,
            detection_threshold=frozen_thr,
        )
        for i, aid in enumerate(pred["article_id"])
    ]
    write_predictions(out_dir / "predictions.jsonl", records, pred["article_id"])

    payload = {
        "format_version": "1.0",
        "run_id": meta["run_id"],
        "experiment_id": exp_id,
        "split": split,
        "label_origin": ds.target_origin,
        "official_benchmark": ds.target_origin == "human_gold",
        "n": len(records),
        "checkpoint_sha256": file_sha256(ckpt),
        "thresholds_sha256": file_sha256(thr_path),
        "detection_threshold": frozen_thr,
        "fixed_0_5": m_05,
        "frozen_validation_threshold": m_frozen,
        "error_analysis": stratified_error_analysis(
            word_counts=pred["word_count"],
            y_true=pred["targets"].numpy(),
            probs=pred["logits"].sigmoid().numpy(),
            threshold=frozen_thr,
            type_targets=pred["type_targets"].numpy(),
            eval_meta=load_eval_metadata(ds),
        ),
        "token_stats": tok_stats,
    }
    write_json(out_dir / "metrics.json", payload)
    return payload


@torch.inference_mode()
def predict_article(
    checkpoint_path: str | Path,
    *,
    title: str,
    content: str,
    device_pref: str = "auto",
    tokenizer: Any | None = None,
    backbone: TextBackbone | None = None,
) -> dict[str, Any]:
    """Predict clickbait probability and binary label for a single article from a frozen checkpoint."""
    ckpt = Path(checkpoint_path)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = copy.deepcopy(state["config"])
    thr = float(
        json.loads(ckpt.with_name("thresholds.json").read_text(encoding="utf-8"))["detection"]
    )
    device = _resolve_device(device_pref)
    tok = tokenizer or load_hf_tokenizer(cfg["model"]["backbone_id"], cfg["model"].get("revision"))
    pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else 1

    enc_dict, _ = _encode_sample_text(
        title,
        content,
        aid="single",
        cfg=cfg,
        tokenizer=tok,
        seg_fn=make_word_segmenter(bool(cfg["text"]["word_segment"])),
    )
    collate = _make_collate(cfg["experiment_id"], pad_id, int(cfg["text"]["max_chunks"]))
    batch = collate(
        [
            {
                "article_id": "single",
                "word_count": len(content.split()),
                "encoded": enc_dict,
                "targets": {"detection": np.float32(0), "types": np.zeros(5, np.float32)},
                "masks": {"detection": np.float32(1), "types": np.ones(5, np.float32)},
            }
        ]
    )
    b = _to_device(batch, device)

    if cfg["experiment_id"] == "d2_1_frozen_title":
        enc = (
            (
                backbone
                or TextBackbone.from_pretrained(
                    cfg["model"]["backbone_id"],
                    revision=cfg["model"].get("revision"),
                    pooling=cfg["model"]["pooling"],
                    l2_normalize=bool(cfg["text"]["use_e5_prefix"]),
                )
            )
            .to(device)
            .eval()
        )
        emb = enc(b["input_ids"], b["attention_mask"]).float()
        model = build_model(cfg, embedding_dim=int(enc.hidden_size))
        model.load_state_dict(state["model_state_dict"], strict=True)
        logit = model.to(device).eval()({"embeddings": emb})["detection"][0]
    else:
        model = build_model(cfg, backbone=backbone)
        model.load_state_dict(state["model_state_dict"], strict=True)
        logit = model.to(device).eval()(b)["detection"][0]

    prob = float(logit.sigmoid().cpu().item())
    return {
        "run_id": state["metadata"]["run_id"],
        "experiment_id": cfg["experiment_id"],
        "probability": prob,
        "threshold": thr,
        "label": int(prob >= thr),
        "label_name": "Clickbait" if prob >= thr else "Non-clickbait",
    }
