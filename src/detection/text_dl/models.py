"""Text-based detection models (D2.1-D2.5) returning `{"detection": logits[B]}`."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.detection.head import DetectionHead


class MLPHead(nn.Module):
    """Two-layer MLP + DetectionHead mapping `FloatTensor[B, D]` to logits `[B]`."""

    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)
        )
        self.head = DetectionHead(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


class TextBackbone(nn.Module):
    """Transformer wrapper mapping `(input_ids[B, L], attention_mask[B, L]) -> FloatTensor[B, D]`."""

    def __init__(
        self, encoder: nn.Module, hidden_size: int, pooling: str = "mean", l2_norm: bool = False
    ) -> None:
        super().__init__()
        self.encoder, self.hidden_size, self.pooling, self.l2_norm = (
            encoder,
            int(hidden_size),
            pooling,
            l2_norm,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        *,
        revision: str | None = None,
        pooling: str = "mean",
        l2_norm: bool = False,
        grad_ckpt: bool = False,
    ) -> "TextBackbone":
        from transformers import AutoModel

        enc = AutoModel.from_pretrained(model_id, **({"revision": revision} if revision else {}))
        if grad_ckpt and hasattr(enc, "gradient_checkpointing_enable"):
            enc.gradient_checkpointing_enable()
        return cls(enc, int(enc.config.hidden_size), pooling=pooling, l2_norm=l2_norm)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        if self.pooling == "cls":
            v = h[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp_min(1e-6)
        return F.normalize(v, p=2, dim=-1) if self.l2_norm else v


class FrozenMLPDetector(nn.Module):
    """D2.1 classifier over cached title embeddings: `embeddings[B, D] -> {"detection": [B]}`."""

    def __init__(self, dim: int, hidden: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.head = MLPHead(dim, hidden, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"detection": self.head(batch["embeddings"])}


class TextClassifier(nn.Module):
    """D2.2 (title) and D2.3 (concatenation) classifier: `[B, L] -> {"detection": [B]}`."""

    def __init__(self, backbone: TextBackbone, dropout: float = 0.1) -> None:
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.head = DetectionHead(backbone.hidden_size)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "detection": self.head(
                self.drop(self.backbone(batch["input_ids"], batch["attention_mask"]))
            )
        }


class DualEncoderDetector(nn.Module):
    """D2.4 shared dual encoder fusing `(title[B, Lt], content[B, Lc])` as `[u, v, |u-v|, u*v, cos]`."""

    def __init__(self, backbone: TextBackbone, hidden: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = MLPHead(4 * backbone.hidden_size + 1, hidden, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        u = self.backbone(batch["title_input_ids"], batch["title_attention_mask"])
        v = self.backbone(batch["content_input_ids"], batch["content_attention_mask"])
        cos = F.cosine_similarity(u, v, dim=-1).unsqueeze(-1)
        return {"detection": self.head(torch.cat([u, v, torch.abs(u - v), u * v, cos], dim=-1))}


class HierarchicalChunkDetector(nn.Module):
    """D2.5 chunk encoder: `(chunks[B, K, L], chunk_mask[B, K]) -> {"detection": [B]}`."""

    def __init__(
        self,
        backbone: TextBackbone,
        aggregation: str = "title_guided_attention",
        hidden: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone, self.agg = backbone, aggregation
        d = backbone.hidden_size
        if aggregation == "title_guided_attention":
            self.q_proj, self.k_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.head = MLPHead(2 * d, hidden, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        c_ids, c_mask, cmask = (
            batch["chunk_input_ids"],
            batch["chunk_attention_mask"],
            batch["chunk_mask"],
        )
        B, K, L = c_ids.shape
        flat_ids, flat_mask = c_ids.reshape(B * K, L), c_mask.reshape(B * K, L)
        # Encode only non-padding chunks to avoid wasted GPU compute and VRAM.
        valid = flat_mask.sum(1) > 0
        enc = self.backbone(flat_ids[valid], flat_mask[valid])
        h = enc.new_zeros((B * K, self.backbone.hidden_size))
        h[valid] = enc
        h = h.reshape(B, K, self.backbone.hidden_size)
        keep = cmask > 0.5

        if self.agg == "mean_max":
            w = cmask.to(h.dtype).unsqueeze(-1)
            mean_v = (h * w).sum(1) / w.sum(1).clamp_min(1.0)
            max_v = h.masked_fill(~keep.unsqueeze(-1), torch.finfo(h.dtype).min).max(1).values
            doc = torch.cat([mean_v, max_v], dim=-1)
        else:
            u = self.backbone(batch["title_input_ids"], batch["title_attention_mask"])
            scores = torch.bmm(self.q_proj(u).unsqueeze(1), self.k_proj(h).transpose(1, 2)).squeeze(
                1
            ) / math.sqrt(h.shape[-1])
            attn = F.softmax(scores.masked_fill(~keep, -1e4), dim=-1)
            doc = torch.cat([u, torch.bmm(attn.unsqueeze(1), h).squeeze(1)], dim=-1)
        return {"detection": self.head(doc)}


def build_model(
    cfg: dict[str, Any], *, backbone: TextBackbone | None = None, emb_dim: int | None = None
) -> nn.Module:
    """Instantiate detector matching `cfg['experiment_id']`."""
    exp, m = cfg["experiment_id"], cfg["model"]
    if exp == "d2_1_frozen_title":
        if emb_dim is None:
            raise ValueError("D2.1 requires extracted embedding dimension `emb_dim`")
        return FrozenMLPDetector(emb_dim, int(m["hidden_dim"]), float(m["dropout"]))

    enc = backbone or TextBackbone.from_pretrained(
        m["backbone_id"],
        revision=m.get("revision"),
        pooling=m["pooling"],
        l2_norm=bool(cfg["text"]["use_e5_prefix"]),
        grad_ckpt=bool(m.get("gradient_checkpointing", False)),
    )
    if exp in ("d2_2_finetune_title", "d2_3_concat"):
        return TextClassifier(enc, float(m["dropout"]))
    if exp == "d2_4_dual_encoder":
        return DualEncoderDetector(enc, int(m["hidden_dim"]), float(m["dropout"]))
    if exp == "d2_5_hierarchical":
        return HierarchicalChunkDetector(
            enc, m["chunk_aggregation"], int(m["hidden_dim"]), float(m["dropout"])
        )
    raise ValueError(f"Unsupported experiment_id: {exp}")
