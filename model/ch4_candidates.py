"""Source-only pilots inspired by DS-AL, ProKeR, LDC and CBM-Suite."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.concept_metric import ConceptMetric, unit_scores

METHODS = ("ridge", "dsal", "proker", "ldc", "cbm", "proto", "metric")


def ridge(x, y):
    # Trace-scaled regularization, same rule for every domain.
    g = x.T @ x
    lam = 0.1 * g.diagonal().mean().clamp_min(1e-6)
    return torch.linalg.solve(g + lam * torch.eye(len(g), device=g.device), x.T @ y)


def analytic(kind, inputs, targets, base, seed, width=512):
    rng = torch.Generator(device=inputs.device).manual_seed(seed)
    dim = inputs.size(1)
    if kind == "ridge":
        w = ridge(inputs, targets)
        return {"ridge": lambda x, b: x @ w}
    p = torch.randn(dim, width, generator=rng, device=inputs.device)
    if kind == "dsal":
        h = inputs @ p
        main = ridge(h.relu(), targets)
        other = ridge(h.tanh(), targets - h.relu() @ main)

        def predict(x, b):
            a = x @ p
            return a.relu() @ main + a.tanh() @ other

        return {"relu": lambda x, b: (x @ p).relu() @ main, "dsal": predict}
    if kind != "proker":
        raise ValueError(kind)
    phase = torch.rand(width, generator=rng, device=inputs.device) * (2 * math.pi)

    def phi(x):
        # Mixture of a linear kernel and RBF with bandwidth 1.
        rff = (x @ p + phase).cos() * math.sqrt(2 / width)
        return torch.cat((x, rff), 1)

    h = phi(inputs)
    # The norm of the prior is comparable to the centered one-hot target.
    w = ridge(h, targets - unit_scores(base))
    plain = ridge(h, targets)
    return {"proker": lambda x, b: unit_scores(b) + phi(x) @ w,
            "kernel": lambda x, b: phi(x) @ plain}


@torch.enable_grad()
def learned(kind, x, b, y, seed, epochs, width, align):
    # x is [clean + views, train_core, concepts]. b contains original logits.
    nv, n, k = x.shape
    classes = b.size(-1)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if kind == "ldc":
            net = nn.Sequential(nn.Linear(classes, width), nn.ReLU(), nn.Linear(width, classes))
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            net.to(x.device)
        elif kind == "cbm":
            net = nn.ModuleList([nn.Sequential(nn.Linear(k, width), nn.ReLU(), nn.Linear(width, k)),
                                 nn.Linear(k, classes)]).to(x.device)
        else:
            raise ValueError(kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(epochs):
        for ix in torch.randperm(n, device=x.device, generator=gen).split(512):
            v = torch.randint(nv, (len(ix),), device=x.device, generator=gen)
            if kind == "ldc":
                logits = b[v, ix]
                delta = net(F.layer_norm(logits, (classes,)))
                loss = F.cross_entropy(logits - delta, y[ix]) + align * 0.1 * delta.abs().mean()
            else:
                c = net[0](x[v, ix] * math.sqrt(k))
                w = net[1].weight
                loss = (F.cross_entropy(net[1](c), y[ix])
                        + align * F.mse_loss(c, x[0, ix] * math.sqrt(k))
                        + 0.01 * (w.abs().mean() + w.square().mean()))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    if kind == "ldc":
        return lambda z, logits: logits - net(F.layer_norm(logits, (classes,)))
    return lambda z, logits: net[1](net[0](z * math.sqrt(k)))


@torch.no_grad()
def fit(kind, clean, views, y, head, seed, epochs=24, width=512, align=1.0):
    if y.numel() != len(clean) or any(v.shape != clean.shape for v in views):
        raise ValueError("inconsistent training shapes")
    mean = clean.mean(0)

    def features(c):
        return F.normalize(c - mean, dim=-1)

    samples = torch.stack([clean, *views])
    if kind == "metric":
        if not views:
            raise ValueError("metric requires paired views")
        classes = head[-1].out_features
        metric = ConceptMetric.fit(clean, y, classes, views)
        lda = ConceptMetric.fit(clean, y, classes, mode="lda")
        pooled = ConceptMetric.fit(samples.flatten(0, 1), y.repeat(len(samples)), classes, mode="lda")
        return lambda c: {"metric": metric(c), "lda": lda(c), "pooled": pooled(c)}
    if kind == "proto":
        return prototype_heads(samples, y)
    x = features(samples)
    b = head(samples.flatten(0, 1)).reshape(*samples.shape[:2], -1)
    if kind in ("cbm", "ldc"):
        pred = learned(kind, x, b, y, seed, epochs, width, align)
        models = {kind: pred}
    else:
        labels = F.one_hot(y, b.size(-1)).float().repeat(len(samples), 1)
        labels -= 1.0 / b.size(-1)
        models = analytic(kind, x.flatten(0, 1), labels, b.flatten(0, 1), seed, width)

    def predict(c):
        z, base = features(c), head(c)
        return {name: fn(z, base) for name, fn in models.items()}

    return predict


def prototype_heads(samples, labels):
    # Class-balanced ZCA, then cosine scoring. No batch statistics at test time.
    nv, n, k = samples.shape
    y = F.one_hot(labels).to(samples)
    if (y.sum(0) == 0).any():
        raise ValueError("missing class")
    weights = y / y.sum(0)
    mu = weights.T @ samples.mean(0)
    center = mu.mean(0)
    flat = samples.flatten(0, 1)
    scale = weights.sum(1).repeat(nv).sqrt()[:, None]
    models = {}
    for mode in ("raw", "total", "within", "paired"):
        if mode == "raw":
            w = torch.eye(k, device=samples.device)
        else:
            origin = center if mode == "total" else mu[labels].repeat(nv, 1)
            d = (flat - origin) * scale
            cov = d.T @ d
            if mode == "paired":
                # Combine clean within-class scatter and matched view displacements.
                a = (samples[0] - weights.T.matmul(samples[0])[labels]) * scale[:n]
                d = (samples - samples[0]).flatten(0, 1) * scale
                cov = a.T @ a / a.square().sum().clamp_min(1e-10)
                cov += d.T @ d / d.square().sum().clamp_min(1e-10)
                cov *= 0.5
            values, vectors = torch.linalg.eigh(cov)
            reg = values.mean().clamp_min(1e-8)
            w = (vectors * (values.clamp_min(0) + reg).rsqrt()) @ vectors.T

        def transform(c, w=w):
            return F.normalize((c - center) @ w, dim=-1)

        f = transform(samples)
        clean = F.normalize(weights.T @ f[0])
        aug = F.normalize(weights.T @ (f[1:].mean(0) if nv > 1 else f[0]))
        attention = (10 * (aug @ clean.T)).softmax(1)
        for key, proto in [("mean", clean + aug), ("bimc", attention @ clean + aug)]:
            bank = F.normalize(proto)
            models[mode + "_" + key] = lambda c, fn=transform, bank=bank: fn(c) @ bank.T
    return lambda c: {key: fn(c) for key, fn in models.items()}
