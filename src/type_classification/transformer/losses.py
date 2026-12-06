"""Loss đa nhãn có mask (T2.2–T2.4). Nhãn chưa biết (mask = 0) không góp vào loss.

Mọi loss nhận logits (B, K), targets (B, K) với NaN đã thay bằng 0, mask (B, K) 0/1,
và trả về trung bình trên các ô có mask = 1.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def _masked_mean(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(loss.dtype)
    return (loss * mask).sum() / mask.sum().clamp_min(1.0)


class MaskedBCE(nn.Module):
    """BCEWithLogits. pos_weight (K,) -> Weighted BCE (T2.3)."""

    def __init__(self, pos_weight: Sequence[float] | None = None):
        super().__init__()
        pw = torch.as_tensor(pos_weight, dtype=torch.float32) if pos_weight is not None else None
        self.register_buffer("pos_weight", pw, persistent=False)

    def forward(self, logits, targets, mask):
        loss = F.binary_cross_entropy_with_logits(
            logits.float(), targets.float(), pos_weight=self.pos_weight, reduction="none"
        )
        return _masked_mean(loss, mask)


class MaskedFocal(nn.Module):
    """Focal loss (Lin et al., 2017): BCE * (1 - p_t)^gamma, alpha tuỳ chọn."""

    def __init__(self, gamma: float = 2.0, alpha: float | None = None):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, targets, mask):
        logits, targets = logits.float(), targets.float()
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce * (1 - p_t).pow(self.gamma)
        if self.alpha is not None:
            loss = loss * (self.alpha * targets + (1 - self.alpha) * (1 - targets))
        return _masked_mean(loss, mask)


class MaskedASL(nn.Module):
    """Asymmetric Loss (Ridnik et al., 2021): gamma riêng cho dương/âm + probability shifting (clip)."""

    def __init__(
        self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05, eps: float = 1e-8
    ):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, targets, mask):
        logits, targets = logits.float(), targets.float()
        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0) if self.clip else p
        loss_pos = targets * torch.log(p.clamp(min=self.eps)) * (1 - p).pow(self.gamma_pos)
        loss_neg = (
            (1 - targets) * torch.log((1 - p_neg).clamp(min=self.eps)) * p_neg.pow(self.gamma_neg)
        )
        return _masked_mean(-(loss_pos + loss_neg), mask)


def build_loss(cfg: dict, pos_weight_train: Sequence[float] | None = None) -> nn.Module:
    """cfg = {"name": "bce" | "weighted_bce" | "focal" | "asl", ...tham số}."""
    name = cfg.get("name", "bce")
    if name == "bce":
        return MaskedBCE()
    if name == "weighted_bce":
        if pos_weight_train is None:
            raise ValueError("weighted_bce cần pos_weight tính từ tập train")
        cap = float(cfg.get("pos_weight_cap", 10.0))
        return MaskedBCE([min(float(w), cap) for w in pos_weight_train])
    if name == "focal":
        return MaskedFocal(gamma=float(cfg.get("gamma", 2.0)), alpha=cfg.get("alpha"))
    if name == "asl":
        return MaskedASL(
            gamma_neg=float(cfg.get("gamma_neg", 4.0)),
            gamma_pos=float(cfg.get("gamma_pos", 0.0)),
            clip=float(cfg.get("clip", 0.05)),
        )
    raise ValueError(f"Loss không hỗ trợ: {name}")
