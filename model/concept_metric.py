"""Frozen concept-space decision heads. All statistics come from train_core."""
import torch
from torch import nn
from torch.nn import functional as F


def unit_scores(x):
    return F.normalize(x - x.mean(-1, keepdim=True), dim=-1)


class ConceptMetric(nn.Module):
    """Uniform-prior LDA on concepts with optional paired-view scatter."""

    def __init__(self, weight, bias):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    @classmethod
    @torch.no_grad()
    def fit(cls, clean, labels, classes, views=(), mode="paired"):
        if mode not in ("centroid", "lda", "paired"):
            raise ValueError(mode)
        if mode == "paired" and not views:
            raise ValueError("paired requires aligned training views")
        y = F.one_hot(labels, classes).to(clean)
        counts = y.sum(0)
        if (counts == 0).any():
            raise ValueError("missing class")
        mu = (y.T @ clean) / counts[:, None]
        w = mu
        if mode != "centroid":
            residual = clean - mu[labels]
            scatter = residual.T @ residual
            scale = scatter.trace().clamp_min(1e-10)
            scatter = scatter / scale
            if mode == "paired":
                delta = torch.zeros_like(scatter)
                for view in views:
                    if view.shape != clean.shape:
                        raise ValueError("unaligned views")
                    diff = view - clean
                    delta += diff.T @ diff
                scatter += delta / delta.trace().clamp_min(1e-10)
            eye = torch.eye(clean.size(1), device=clean.device, dtype=clean.dtype)
            w = torch.linalg.solve(scatter + eye / clean.size(1), mu.T).T
        return cls(w, -0.5 * (mu * w).sum(1))

    def forward(self, concepts, base=None):
        scores = F.linear(concepts, self.weight, self.bias)
        return scores if base is None else unit_scores(base) + unit_scores(scores)
