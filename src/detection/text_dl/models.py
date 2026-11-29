"""Text-based deep learning detectors (D2.1-D2.5) returning contract logits `{"detection": [B]}`."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.detection.head import DetectionHead


class MLPDetectionHead(nn.Module):
    """Two-layer projection MLP + DetectionHead mapping `FloatTensor[B, D]` to logits `[B]`."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = DetectionHead(hidden_dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(self.proj(features))


class TextBackbone(nn.Module):
    """Wrapper over a Transformer encoder mapping `(input_ids[B, L], attention_mask[B, L]) -> [B, D]`."""

    def __init__(
        self,
        encoder: nn.Module,
        *,
        hidden_size: int,
        pooling: str = "mean",
        l2_normalize: bool = False,
        thaw_layers: int | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.hidden_size = int(hidden_size)
        self.pooling = pooling
        self.l2_normalize = l2_normalize
        if thaw_layers is not None:
            self.unfreeze_last_layers(int(thaw_layers))

    def unfreeze_last_layers(self, n_layers: int) -> None:
        """Freeze encoder weights and unfreeze only the top `n_layers` Transformer blocks."""
        for p in self.encoder.parameters():
            p.requires_grad = False
        layers = None
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            layers = self.encoder.encoder.layer
        elif hasattr(self.encoder, "transformer") and hasattr(self.encoder.transformer, "layer"):
            layers = self.encoder.transformer.layer
        if layers is not None:
            for layer in list(layers)[-n_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
        else:
            for p in list(self.encoder.parameters())[-n_layers:]:
                p.requires_grad = True

    @classmethod
    def from_pretrained(
        cls,
        backbone_id: str,
        *,
        revision: str | None = None,
        pooling: str = "mean",
        l2_normalize: bool = False,
        gradient_checkpointing: bool = False,
        thaw_layers: int | None = None,
    ) -> "TextBackbone":
        """Load a HuggingFace AutoModel backbone with optional gradient checkpointing and thawing."""
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError("`transformers` is required to load pretrained backbones") from exc
        kwargs: dict[str, Any] = {"revision": revision} if revision else {}
        model = AutoModel.from_pretrained(backbone_id, **kwargs)
        if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        return cls(
            model,
            hidden_size=int(model.config.hidden_size),
            pooling=pooling,
            l2_normalize=l2_normalize,
            thaw_layers=thaw_layers,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool token hidden states `[B, L, D]` into `[B, D]` via mean or CLS pooling."""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        if self.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
        return F.normalize(pooled, p=2, dim=-1) if self.l2_normalize else pooled


class FrozenMLPDetector(nn.Module):
    """D2.1 head on pre-cached embeddings: `batch["embeddings"][B, D] -> {"detection": [B]}`."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.head = MLPDetectionHead(input_dim, hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"detection": self.head(batch["embeddings"])}


class TextClassifierDetector(nn.Module):
    """Single-sequence classifier (D2.1 online, D2.2, D2.3): `[B, L] -> {"detection": [B]}`."""

    def __init__(
        self,
        backbone: TextBackbone,
        *,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        freeze_encoder: bool = False,
        use_mlp_head: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.dropout = nn.Dropout(dropout)
        self.head: nn.Module = (
            MLPDetectionHead(backbone.hidden_size, hidden_dim=hidden_dim, dropout=dropout)
            if use_mlp_head
            else DetectionHead(backbone.hidden_size)
        )

    def train(self, mode: bool = True) -> "TextClassifierDetector":
        super().train(mode)
        if self.freeze_encoder:
            self.backbone.eval()
        return self

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        with torch.no_grad() if self.freeze_encoder else torch.enable_grad():
            vec = self.backbone(batch["input_ids"], batch["attention_mask"])
        return {"detection": self.head(self.dropout(vec))}


class DualEncoderDetector(nn.Module):
    """D2.4 dual encoder fusing `(title[B, Lt], content[B, Lc])` via `[u, v, |u-v|, u*v, cos]`."""

    def __init__(
        self,
        backbone: TextBackbone,
        *,
        shared: bool = True,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.title_encoder = backbone
        self.content_encoder = backbone if shared else copy.deepcopy(backbone)
        self.head = MLPDetectionHead(
            4 * backbone.hidden_size + 1, hidden_dim=hidden_dim, dropout=dropout
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        u = self.title_encoder(batch["title_input_ids"], batch["title_attention_mask"])
        v = self.content_encoder(batch["content_input_ids"], batch["content_attention_mask"])
        cos = F.cosine_similarity(u, v, dim=-1).unsqueeze(-1)
        return {"detection": self.head(torch.cat([u, v, torch.abs(u - v), u * v, cos], dim=-1))}


class HierarchicalChunkDetector(nn.Module):
    """D2.5 hierarchical chunk encoder: `(chunks[B, K, L], chunk_mask[B, K]) -> {"detection": [B]}`."""

    def __init__(
        self,
        backbone: TextBackbone,
        *,
        aggregation: str = "title_guided_attention",
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.aggregation = aggregation
        dim = backbone.hidden_size

        if aggregation == "mean_max":
            self.head = MLPDetectionHead(2 * dim, hidden_dim=hidden_dim, dropout=dropout)
        elif aggregation == "attention":
            self.attn = nn.Sequential(nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))
            self.head = MLPDetectionHead(dim, hidden_dim=hidden_dim, dropout=dropout)
        elif aggregation == "title_guided_attention":
            self.q_proj = nn.Linear(dim, dim)
            self.k_proj = nn.Linear(dim, dim)
            self.head = MLPDetectionHead(2 * dim, hidden_dim=hidden_dim, dropout=dropout)
        else:
            raise ValueError(f"Unknown chunk aggregation: {aggregation}")

    def _encode_valid_chunks(
        self, chunk_ids: torch.Tensor, chunk_mask: torch.Tensor
    ) -> torch.Tensor:
        """Encode only non-padding chunks `[N_valid, L]` and scatter back to `[B, K, D]`."""
        bsz, k, seq_len = chunk_ids.shape
        flat_ids = chunk_ids.reshape(bsz * k, seq_len)
        flat_mask = chunk_mask.reshape(bsz * k, seq_len)
        valid = flat_mask.sum(dim=1) > 0
        encoded = self.backbone(flat_ids[valid], flat_mask[valid])
        out = encoded.new_zeros((bsz * k, self.backbone.hidden_size))
        out[valid] = encoded
        return out.reshape(bsz, k, self.backbone.hidden_size)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = self._encode_valid_chunks(batch["chunk_input_ids"], batch["chunk_attention_mask"])
        cmask = batch["chunk_mask"].to(h.dtype)
        keep = cmask > 0.5

        if self.aggregation == "mean_max":
            mean_v = (h * cmask.unsqueeze(-1)).sum(1) / cmask.sum(1, keepdim=True).clamp_min(1.0)
            neg_inf = torch.finfo(h.dtype).min
            max_v = h.masked_fill(~keep.unsqueeze(-1), neg_inf).max(dim=1).values
            doc_vec = torch.cat([mean_v, max_v], dim=-1)
        elif self.aggregation == "attention":
            weights = F.softmax(self.attn(h).squeeze(-1).masked_fill(~keep, -1e4), dim=-1)
            doc_vec = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        else:
            u = self.backbone(batch["title_input_ids"], batch["title_attention_mask"])
            q = self.q_proj(u).unsqueeze(1)
            scores = torch.bmm(q, self.k_proj(h).transpose(1, 2)).squeeze(1) / math.sqrt(
                h.shape[-1]
            )
            weights = F.softmax(scores.masked_fill(~keep, -1e4), dim=-1)
            agg = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
            doc_vec = torch.cat([u, agg], dim=-1)

        return {"detection": self.head(doc_vec)}


def build_model(
    cfg: dict[str, Any],
    *,
    backbone: TextBackbone | None = None,
    embedding_dim: int | None = None,
) -> nn.Module:
    """Instantiate the detector module specified by `cfg["experiment_id"]`."""
    exp_id = cfg["experiment_id"]
    mcfg = cfg["model"]
    if exp_id == "d2_1_frozen_title" and embedding_dim is not None:
        return FrozenMLPDetector(
            embedding_dim, hidden_dim=int(mcfg["hidden_dim"]), dropout=float(mcfg["dropout"])
        )

    thaw = mcfg.get("thaw_layers")
    if backbone is None:
        enc = TextBackbone.from_pretrained(
            mcfg["backbone_id"],
            revision=mcfg.get("revision"),
            pooling=mcfg["pooling"],
            l2_normalize=bool(cfg["text"]["use_e5_prefix"]),
            gradient_checkpointing=bool(mcfg.get("gradient_checkpointing", False)),
            thaw_layers=int(thaw) if thaw is not None else None,
        )
    else:
        enc = backbone
        if thaw is not None and not bool(mcfg.get("freeze_encoder", False)):
            enc.unfreeze_last_layers(int(thaw))

    if exp_id in ("d2_1_frozen_title", "d2_2_finetune_title", "d2_3_concat"):
        return TextClassifierDetector(
            enc,
            hidden_dim=int(mcfg["hidden_dim"]),
            dropout=float(mcfg["dropout"]),
            freeze_encoder=(exp_id == "d2_1_frozen_title" or bool(mcfg.get("freeze_encoder"))),
            use_mlp_head=(exp_id == "d2_1_frozen_title"),
        )
    if exp_id == "d2_4_dual_encoder":
        return DualEncoderDetector(
            enc,
            shared=bool(mcfg.get("shared_dual_encoder", True)),
            hidden_dim=int(mcfg["hidden_dim"]),
            dropout=float(mcfg["dropout"]),
        )
    if exp_id == "d2_5_hierarchical":
        return HierarchicalChunkDetector(
            enc,
            aggregation=mcfg["chunk_aggregation"],
            hidden_dim=int(mcfg["hidden_dim"]),
            dropout=float(mcfg["dropout"]),
        )
    raise ValueError(f"Unsupported experiment_id: {exp_id}")
