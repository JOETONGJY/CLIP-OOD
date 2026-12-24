"""Read frozen concept evidence and the adapter increment in separate blocks."""
import torch
from torch.nn import functional as F
from model.concept_metric import ConceptMetric


def blocks(raw, adapted, mode):
    if mode == "raw":
        return (raw,)
    if mode == "sum":
        return (adapted,)
    if mode == "split":
        return raw, adapted - raw
    raise ValueError(mode)


class JointReadout:
    """Fit a shared discriminant on centered, independently normalized blocks."""
    @torch.no_grad()
    def __init__(self, raw, adapted, labels, mode, normalize=True):
        self.mode, self.normalize = mode, normalize
        self.means = tuple(x.mean(0) for x in blocks(raw[0], adapted[0], mode))
        clean = self.encode(raw[0], adapted[0])
        y = F.one_hot(labels).to(clean)
        if len(raw) != len(adapted) or len(raw) < 2 or (y.sum(0)==0).any():
            raise ValueError("need aligned views and contiguous observed classes")
        self.mu = y.T @ clean / y.sum(0)[:, None]
        residual = clean - self.mu[labels]
        self.within = residual.T @ residual
        self.change = torch.zeros_like(self.within)
        self.pooled = self.within.clone()
        means = [self.mu]
        for u,v in zip(raw[1:], adapted[1:]):
            z = self.encode(u,v)
            delta = z - clean
            self.change += delta.T @ delta
            means.append(y.T @ z / y.sum(0)[:,None])
            r = z - means[-1][labels]
            self.pooled += r.T @ r
        self.avg = torch.stack(means).mean(0)
        for mu in means:
            d = (mu - self.avg) * y.sum(0).sqrt()[:,None]
            self.pooled += d.T @ d

    def encode(self, raw, adapted):
        out = []
        for x,mu in zip(blocks(raw, adapted, self.mode), self.means):
            z = x - mu
            out.append(F.normalize(z) if self.normalize else z)
        return torch.cat(out, 1)

    def head(self, strength=1., control="paired", angular=False):
        mu = self.avg if control=="pooled" else self.mu
        scatter = self.pooled if control=="pooled" else self.within
        m = scatter / scatter.trace().clamp_min(1e-10)
        if control=="paired":
            m = m + self.change / self.change.trace().clamp_min(1e-10)
        elif control not in ("pooled","clean"):
            raise ValueError(control)
        m.diagonal().add_(strength / len(m))
        w = torch.linalg.solve(m, mu.T).T
        norm2 = (w*mu).sum(1)
        if angular:
            return ConceptMetric(w / norm2.clamp_min(1e-10).sqrt()[:,None], torch.zeros_like(norm2))
        return ConceptMetric(w, -0.5*norm2)
