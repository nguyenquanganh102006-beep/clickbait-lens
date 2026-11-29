"""Fusion heads over cached frozen embeddings (Task 3, multimodal detection).

Every head follows the shared model contract: forward() returns raw logits of
shape (B,). Gate weights are exposed separately for analysis.
"""

import torch
from torch import nn


class ConcatHead(nn.Module):
    """Early fusion: concatenate the embeddings, then a small MLP."""

    def __init__(self, dims, hidden=512, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(sum(dims), hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    def forward(self, xs):
        return self.net(torch.cat(list(xs), -1)).squeeze(-1)


class GatedFusion(nn.Module):
    """Project each modality, mix with a learned softmax gate, then classify."""

    def __init__(self, dims, hidden=512, dropout=0.3):
        super().__init__()
        self.proj = nn.ModuleList([nn.Linear(d, hidden) for d in dims])
        self.gate = nn.Linear(len(dims) * hidden, len(dims))
        self.cls = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def _fuse(self, xs):
        z = [torch.tanh(p(x)) for p, x in zip(self.proj, xs)]
        g = torch.softmax(self.gate(torch.cat(z, -1)), -1)
        fused = sum(g[:, k : k + 1] * z[k] for k in range(len(z)))
        return fused, g

    def forward(self, xs):
        return self.cls(self._fuse(xs)[0]).squeeze(-1)

    @torch.no_grad()
    def gate_weights(self, xs):
        return self._fuse(xs)[1]
