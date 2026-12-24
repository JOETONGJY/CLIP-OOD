"""Independent checks for the formulas in doc/GPT/X3_数学公式推导.md."""
import json
import torch
from model.reference_head import ReferenceHead
from model.concept_metric import unit_scores


def normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def geometry(views, labels, strength):
    # Construct the metric explicitly, then whiten by eigendecomposition.
    x = views[0]
    mu = torch.stack([x[labels == k].mean(0) for k in labels.unique(sorted=True)])
    e = x-mu[labels]
    delta = torch.cat([v-x for v in views[1:]])
    m = (e.T @ e / e.square().sum() + delta.T @ delta / delta.square().sum()
         + strength * torch.eye(x.size(1), dtype=x.dtype) / x.size(1))
    vals, vec = torch.linalg.eigh(m)
    assert (vals > 0).all()
    return mu, vec @ torch.diag(vals.rsqrt()) @ vec.T


def check(n, k, classes):
    raw = [torch.randn(n,k,dtype=torch.double) for _ in range(8)]
    ad = [r + torch.randn_like(r)*0.3 for r in raw]
    y = torch.arange(n) % classes
    h = ReferenceHead.fit(raw, ad, y)
    q,t = [torch.randn(31,k,dtype=torch.double) for _ in range(2)]
    center = raw[0].mean(0)
    ma, wa = geometry([normalize(x-center) for x in raw],y,.01)
    md, wd = geometry(ad,y,1.)
    a = normalize((q-center)@wa) @ normalize(ma@wa).T
    d = -0.5*((t[:,None]-md)@wd).square().sum(-1)
    def standard(x):
        return (x-x.mean(1,keepdim=True))/x.std(1,correction=0,keepdim=True)
    explicit = (standard(a)+standard(d))/(classes**.5)
    actual = h(q,t)
    aa = h.angular(normalize(q-center))
    dd = h.discriminant(t)
    errors = dict(angle=(unit_scores(aa)-unit_scores(a)).abs().max().item(),
                  distance=(unit_scores(dd)-unit_scores(d)).abs().max().item(),
                  fusion=(actual-explicit).abs().max().item())
    assert max(errors.values()) < 1e-9
    assert torch.equal(actual.argmax(1),explicit.argmax(1))
    return errors


if __name__ == "__main__":
    torch.manual_seed(20261217)
    for shape in [(47,12,7),(19,35,5),(43,8,3)]:
        print(shape,json.dumps(check(*shape)))
