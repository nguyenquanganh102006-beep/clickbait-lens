from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.common.metrics import classification_metrics
from src.common.runtime import seed_everything
from src.consistency.ic_models import IC_RELATION_INDEX, PassageICModel


def _find_cache_file(cache_dir: Path, prefix: str, expected_len: int | None = None) -> Path:
    """Locate the matching cached passages .pt file inside cache_dir."""
    candidates = sorted(cache_dir.glob(f"{prefix}_passages_*.pt"))
    if not candidates:
        raise FileNotFoundError(f"No {prefix}_passages_*.pt found in {cache_dir}")
    if expected_len is not None:
        for p in candidates:
            bundle = torch.load(p, map_location="cpu", weights_only=False)
            if len(bundle["article_id"]) == expected_len:
                return p
    return candidates[0]


class LogitAdjustedCELoss(nn.Module):
    """Logit Adjustment Loss (Menon et al., ICLR 2021) for long-tail 3-class IC."""

    def __init__(self, class_priors: torch.Tensor, tau: float = 1.0) -> None:
        super().__init__()
        log_prior = torch.log(class_priors.clamp_min(1e-12))
        self.register_buffer("adjustment", float(tau) * log_prior)

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, masks: torch.Tensor
    ) -> torch.Tensor:
        rel_logits = logits[:, IC_RELATION_INDEX, :] + self.adjustment.unsqueeze(0)
        rel_targets = targets[:, IC_RELATION_INDEX].long()
        valid = masks[:, IC_RELATION_INDEX].to(logits.dtype) * (rel_targets != -100).to(
            logits.dtype
        )
        per_item = F.cross_entropy(rel_logits, rel_targets, ignore_index=-100, reduction="none")
        return (per_item * valid).sum() / valid.sum().clamp_min(1.0)


class BinaryPassageModel(nn.Module):
    """Attention-based passage classifier for binary Stage 1 or Stage 2 cascade."""

    def __init__(self, embed_dim: int, hidden_dim: int = 64, dropout: float = 0.5) -> None:
        super().__init__()
        self.backbone = PassageICModel(
            embed_dim=embed_dim,
            aggregation="attention",
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.binary_head = nn.Linear(3, 1)

    def forward(
        self, image_emb: torch.Tensor, chunk_embs: torch.Tensor, chunk_mask: torch.Tensor
    ) -> torch.Tensor:
        logits3 = self.backbone(image_emb, chunk_embs, chunk_mask)["consistency"][
            :, IC_RELATION_INDEX, :
        ]
        return self.binary_head(logits3).squeeze(-1)


def _eval_probs_3class(model: nn.Module, bundle: dict, device: torch.device) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        TensorDataset(bundle["image_emb"], bundle["chunk_embs"], bundle["chunk_mask"]),
        batch_size=128,
        shuffle=False,
    )
    out_probs = []
    with torch.no_grad():
        for img, chunks, cmask in loader:
            logits = model(img.to(device), chunks.to(device), cmask.to(device))["consistency"][
                :, IC_RELATION_INDEX, :
            ]
            out_probs.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out_probs, axis=0)


def _eval_probs_binary(model: nn.Module, bundle: dict, device: torch.device) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        TensorDataset(bundle["image_emb"], bundle["chunk_embs"], bundle["chunk_mask"]),
        batch_size=128,
        shuffle=False,
    )
    out_probs = []
    with torch.no_grad():
        for img, chunks, cmask in loader:
            logits = model(img.to(device), chunks.to(device), cmask.to(device))
            out_probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out_probs, axis=0)


def _tune_multipliers_val(y_val: np.ndarray, p_val: np.ndarray) -> tuple[float, float]:
    grid = np.geomspace(0.3, 15.0, 35)
    best_f1, best_w = -1.0, (1.0, 1.0)
    for w1 in grid:
        for w2 in grid:
            preds = (p_val * np.array([1.0, w1, w2])).argmax(axis=1)
            f1 = classification_metrics(y_val, preds, [0, 1, 2])["macro_f1"]
            if f1 is not None and f1 > best_f1:
                best_f1 = float(f1)
                best_w = (float(w1), float(w2))
    return best_w


def _metrics_dict(y: np.ndarray, preds: np.ndarray) -> dict:
    m = classification_metrics(y, preds, [0, 1, 2])
    return {
        "accuracy": round(float(m["accuracy"]), 4),
        "macro_f1": round(float(m["macro_f1"]), 4),
        "f1_consistent": round(float(m["per_class"]["0"]["f1"]), 4),
        "f1_inconsistent": round(float(m["per_class"]["1"]["f1"]), 4),
        "f1_insufficient": round(float(m["per_class"]["2"]["f1"]), 4),
    }


def run_logit_adjustment(
    train_b: dict,
    val_b: dict,
    test_b: dict | None,
    *,
    tau: float,
    device: torch.device,
    seed: int = 20261124,
) -> dict:
    """Train C3.5 Attention with Logit Adjustment Loss (Menon et al., ICLR 2021)."""
    seed_everything(seed)
    embed_dim = int(train_b["image_emb"].shape[-1])
    y_train = train_b["targets"][:, IC_RELATION_INDEX].numpy()
    y_val = val_b["targets"][:, IC_RELATION_INDEX].numpy()
    counts = np.array([(y_train == c).sum() for c in range(3)], dtype=np.float64)
    priors = torch.tensor(counts / counts.sum(), dtype=torch.float32)

    model = PassageICModel(
        embed_dim=embed_dim, aggregation="attention", hidden_dim=64, dropout=0.5
    ).to(device)
    criterion = LogitAdjustedCELoss(priors, tau=tau).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)

    loader = DataLoader(
        TensorDataset(
            train_b["image_emb"],
            train_b["chunk_embs"],
            train_b["chunk_mask"],
            train_b["targets"],
            train_b["masks"],
        ),
        batch_size=32,
        shuffle=True,
    )

    best_f1 = -1.0
    best_state = None
    for _ in range(1, 21):
        model.train()
        for img, chunks, cmask, y, m in loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(img.to(device), chunks.to(device), cmask.to(device))
            loss = criterion(out["consistency"], y.to(device), m.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        p_val = _eval_probs_3class(model, val_b, device)
        f1 = float(classification_metrics(y_val, p_val.argmax(axis=1), [0, 1, 2])["macro_f1"])
        if f1 >= best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    p_val = _eval_probs_3class(model, val_b, device)
    w1, w2 = _tune_multipliers_val(y_val, p_val)

    res = {
        "method": f"C3.5 Attention + Logit Adjustment (tau={tau})",
        "val_default": _metrics_dict(y_val, p_val.argmax(axis=1)),
        "val_tuned": _metrics_dict(y_val, (p_val * np.array([1.0, w1, w2])).argmax(axis=1)),
        "val_multipliers": [1.0, round(w1, 4), round(w2, 4)],
    }
    if test_b is not None:
        y_test = test_b["targets"][:, IC_RELATION_INDEX].numpy()
        p_test = _eval_probs_3class(model, test_b, device)
        res["test_default"] = _metrics_dict(y_test, p_test.argmax(axis=1))
        res["test_with_val_multipliers"] = _metrics_dict(
            y_test, (p_test * np.array([1.0, w1, w2])).argmax(axis=1)
        )
    return res


def run_two_stage_cascade(
    train_b: dict,
    val_b: dict,
    test_b: dict | None,
    *,
    device: torch.device,
    seed: int = 20261124,
) -> dict:
    """Train Stage 1 (Consistent vs Abnormal) + Stage 2 (Inconsistent vs Insufficient)."""
    seed_everything(seed)
    embed_dim = int(train_b["image_emb"].shape[-1])
    y_train = train_b["targets"][:, IC_RELATION_INDEX].numpy()
    y_val = val_b["targets"][:, IC_RELATION_INDEX].numpy()

    # Stage 1: Binary (0 = Consistent, 1 = Abnormal {1 or 2})
    y_s1_train = torch.tensor((y_train != 0).astype(np.float32))
    pos_count = float((y_train != 0).sum())
    neg_count = float((y_train == 0).sum())
    pos_weight_s1 = torch.tensor([np.sqrt(neg_count / max(pos_count, 1.0))], device=device)

    s1_model = BinaryPassageModel(embed_dim=embed_dim, hidden_dim=64, dropout=0.5).to(device)
    s1_opt = torch.optim.AdamW(s1_model.parameters(), lr=1e-4, weight_decay=0.05)
    s1_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight_s1)
    s1_loader = DataLoader(
        TensorDataset(
            train_b["image_emb"], train_b["chunk_embs"], train_b["chunk_mask"], y_s1_train
        ),
        batch_size=32,
        shuffle=True,
    )
    best_s1_f1, best_s1_state = -1.0, None
    y_s1_val = (y_val != 0).astype(int)
    for _ in range(1, 21):
        s1_model.train()
        for img, chunks, cmask, y in s1_loader:
            s1_opt.zero_grad(set_to_none=True)
            loss = s1_loss_fn(s1_model(img.to(device), chunks.to(device), cmask.to(device)), y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_model.parameters(), 1.0)
            s1_opt.step()
        p_abn = _eval_probs_binary(s1_model, val_b, device)
        f1 = float(classification_metrics(y_s1_val, (p_abn >= 0.5).astype(int), [0, 1])["macro_f1"])
        if f1 >= best_s1_f1:
            best_s1_f1 = f1
            best_s1_state = {k: v.detach().cpu().clone() for k, v in s1_model.state_dict().items()}
    s1_model.load_state_dict(best_s1_state)

    # Stage 2: Binary ONLY on abnormal articles (0 = Inconsistent [cls 1], 1 = Insufficient [cls 2])
    abn_idx = np.where(y_train != 0)[0]
    y_s2_train = torch.tensor((y_train[abn_idx] == 2).astype(np.float32))
    s2_model = BinaryPassageModel(embed_dim=embed_dim, hidden_dim=32, dropout=0.5).to(device)
    s2_opt = torch.optim.AdamW(s2_model.parameters(), lr=2e-4, weight_decay=0.05)
    s2_loss_fn = nn.BCEWithLogitsLoss()
    s2_loader = DataLoader(
        TensorDataset(
            train_b["image_emb"][abn_idx],
            train_b["chunk_embs"][abn_idx],
            train_b["chunk_mask"][abn_idx],
            y_s2_train,
        ),
        batch_size=16,
        shuffle=True,
    )
    val_abn_idx = np.where(y_val != 0)[0]
    y_s2_val = (y_val[val_abn_idx] == 2).astype(int)
    best_s2_f1, best_s2_state = -1.0, None
    for _ in range(1, 31):
        s2_model.train()
        for img, chunks, cmask, y in s2_loader:
            s2_opt.zero_grad(set_to_none=True)
            loss = s2_loss_fn(s2_model(img.to(device), chunks.to(device), cmask.to(device)), y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s2_model.parameters(), 1.0)
            s2_opt.step()
        p_s2_all = _eval_probs_binary(s2_model, val_b, device)
        f1 = float(
            classification_metrics(
                y_s2_val, (p_s2_all[val_abn_idx] >= 0.5).astype(int), [0, 1]
            )["macro_f1"]
        )
        if f1 >= best_s2_f1:
            best_s2_f1 = f1
            best_s2_state = {k: v.detach().cpu().clone() for k, v in s2_model.state_dict().items()}
    s2_model.load_state_dict(best_s2_state)

    def _combine(bundle: dict, t1: float, t2: float) -> np.ndarray:
        p_abn = _eval_probs_binary(s1_model, bundle, device)
        p_insuff = _eval_probs_binary(s2_model, bundle, device)
        preds = np.zeros(len(p_abn), dtype=np.int64)
        is_abn = p_abn >= t1
        preds[is_abn & (p_insuff < t2)] = 1
        preds[is_abn & (p_insuff >= t2)] = 2
        return preds

    # Tune (t1, t2) strictly on validation
    p_abn_val = _eval_probs_binary(s1_model, val_b, device)
    p_insuff_val = _eval_probs_binary(s2_model, val_b, device)
    best_t, best_val_f1 = (0.5, 0.5), -1.0
    for t1 in np.linspace(0.15, 0.85, 29):
        for t2 in np.linspace(0.25, 0.75, 21):
            preds = np.zeros(len(p_abn_val), dtype=np.int64)
            is_abn = p_abn_val >= t1
            preds[is_abn & (p_insuff_val < t2)] = 1
            preds[is_abn & (p_insuff_val >= t2)] = 2
            f1 = float(classification_metrics(y_val, preds, [0, 1, 2])["macro_f1"])
            if f1 > best_val_f1:
                best_val_f1 = f1
                best_t = (float(t1), float(t2))

    res = {
        "method": "C3.5 Two-Stage Cascade (S1: Cons vs Abn, S2: Incons vs Insuff)",
        "val_default_05_05": _metrics_dict(y_val, _combine(val_b, 0.5, 0.5)),
        "val_tuned": _metrics_dict(y_val, _combine(val_b, best_t[0], best_t[1])),
        "val_thresholds_t1_t2": [round(best_t[0], 3), round(best_t[1], 3)],
        "stage2_val_binary_macro_f1": round(best_s2_f1, 4),
    }
    if test_b is not None:
        y_test = test_b["targets"][:, IC_RELATION_INDEX].numpy()
        res["test_default_05_05"] = _metrics_dict(y_test, _combine(test_b, 0.5, 0.5))
        res["test_with_val_thresholds"] = _metrics_dict(
            y_test, _combine(test_b, best_t[0], best_t[1])
        )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast NV3 v2: Logit Adjustment & Two-Stage Cascade.")
    parser.add_argument("--cache-dir", required=True, help="Directory with cached *_passages_*.pt")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_path = _find_cache_file(cache_dir, "train", expected_len=19629)
    val_path = _find_cache_file(cache_dir, "validation", expected_len=4206)
    print(f"[cache] train: {train_path.name} | val: {val_path.name}", flush=True)
    train_b = torch.load(train_path, map_location="cpu", weights_only=False)
    val_b = torch.load(val_path, map_location="cpu", weights_only=False)

    test_b = None
    try:
        test_path = _find_cache_file(cache_dir, "test", expected_len=4207)
        print(f"[cache] test : {test_path.name}", flush=True)
        test_b = torch.load(test_path, map_location="cpu", weights_only=False)
    except FileNotFoundError:
        print("[cache] No test cache found; evaluating validation only.", flush=True)

    results = [
        run_logit_adjustment(train_b, val_b, test_b, tau=0.5, device=device),
        run_logit_adjustment(train_b, val_b, test_b, tau=1.0, device=device),
        run_two_stage_cascade(train_b, val_b, test_b, device=device),
    ]
    out_path = ROOT / "results" / "nv3_c35_v2_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()