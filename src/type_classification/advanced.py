import torch
from torch import nn
from torch.nn import functional as F

from src.common.contracts import TYPES
from src.detection.head import DetectionHead

# Every joint variant has an architecture-matched Type-only control.
EXPERIMENTS = {
    "T3.1a": ("title", "mlp", 0, 0),
    "T3.1b": ("content", "mlp", 0, 0),
    "T3.1c": ("text", "mlp", 0, 0),
    "T3.2": ("text", "attention", 0, 0),
    "T3.3": ("text", "dependency", 0, 0),
    "T3.4a": ("multimodal", "mlp", 0, 0),
    "T3.4b": ("multimodal", "attention", 0, 0),
    "T3.5": ("multimodal", "attention", 0.5, 0),
    "T3.6": ("multimodal", "attention", 0.5, 0.5),
}


def conditional_graph(labels):
    counts = labels.T @ labels
    conditional = counts / counts.diag().clamp_min(1)[:, None]
    graph = conditional.clone()
    graph.fill_diagonal_(0)
    return conditional, graph / graph.sum(dim=1, keepdim=True).clamp_min(1e-8)


class AdvancedTypeModel(nn.Module):
    def __init__(self, experiment, text_dim, image_dim, chunks, graph, hidden=256):
        super().__init__()
        self.modality, self.architecture, self.lambda_det, self.lambda_logic = EXPERIMENTS[
            experiment
        ]
        self.image_proj = (
            nn.Linear(image_dim, hidden)
            if self.modality == "multimodal" and self.architecture != "mlp"
            else None
        )
        if self.architecture == "mlp":
            dim = text_dim * (1 if self.modality in ("title", "content") else 2)
            if self.modality == "multimodal":
                dim += image_dim
            self.classifier = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden, len(TYPES)),
            )
        else:
            self.text_proj = nn.Linear(text_dim, hidden)
            self.positions = nn.Parameter(torch.randn(1, chunks + 2, hidden) * 0.02)
            self.queries = nn.Parameter(torch.randn(len(TYPES), hidden) * 0.02)
            self.attention = nn.MultiheadAttention(hidden, 4, dropout=0.2, batch_first=True)
            self.norm = nn.LayerNorm(hidden)
            self.weights = nn.Parameter(torch.empty(len(TYPES), hidden))
            self.bias = nn.Parameter(torch.zeros(len(TYPES)))
            nn.init.xavier_uniform_(self.weights)
            if self.architecture == "dependency":
                self.register_buffer("graph", graph)
                self.dependency = nn.Linear(hidden, hidden, bias=False)
        self.detection = DetectionHead(hidden) if self.lambda_det else None

    def forward(self, batch):
        title, body = batch["title"].float(), batch["content"].float()
        keep = batch["content_mask"]
        use_image = self.modality == "multimodal"
        if self.architecture == "mlp":
            pooled = (body * keep.unsqueeze(-1)).sum(1) / keep.sum(1, keepdim=True).clamp_min(1)
            parts = (
                [title]
                if self.modality == "title"
                else [pooled] if self.modality == "content" else [title, pooled]
            )
            if use_image:
                parts.append(batch["image"].float() * batch["image_mask"][:, None])
            return {"types": self.classifier(torch.cat(parts, dim=-1))}
        tokens = self.text_proj(torch.cat([title[:, None], body], dim=1))
        mask = torch.cat([torch.ones_like(keep[:, :1]), keep], dim=1)
        if use_image:
            tokens = torch.cat([tokens, self.image_proj(batch["image"].float())[:, None]], dim=1)
            mask = torch.cat([mask, batch["image_mask"][:, None]], dim=1)
        tokens = tokens + self.positions[:, : tokens.shape[1]]
        queries = self.queries.unsqueeze(0).expand(len(title), -1, -1)
        attended, _ = self.attention(
            queries, tokens, tokens, key_padding_mask=~mask, need_weights=False
        )
        representation = self.norm(attended + queries)
        if self.architecture == "dependency":
            representation = representation + self.graph @ self.dependency(representation)
        output = {"types": (representation * self.weights).sum(-1) + self.bias}
        if self.detection is not None:
            output["detection"] = self.detection(representation.mean(1))
        return output

    def loss(self, batch, output):
        loss = F.binary_cross_entropy_with_logits(output["types"], batch["types"])
        if self.detection is not None:
            detection = F.binary_cross_entropy_with_logits(output["detection"], batch["detection"])
            violation = F.relu(
                output["types"].sigmoid() - output["detection"].sigmoid()[:, None]
            ).mean()
            loss = loss + self.lambda_det * detection + self.lambda_logic * violation
        return loss
