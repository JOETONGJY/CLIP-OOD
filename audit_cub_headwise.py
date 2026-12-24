"""Exploratory CUB source-only audit. Rank each head by its own margin gradients."""
from pathlib import Path
import json
from statistics import mean
import torch
from model.concept_metric import ConceptMetric
from model.ch4_candidates import prototype_heads
from run_ch4_candidates import projectors
from probe_concept_metric import embeddings, load, DEVICE


@torch.no_grad()
def main():
    E = embeddings(["CUB"])["CUB"]
    d = load("cache/CUB_train_aug.pt")
    tr, val = [torch.as_tensor(d["split"][k]) for k in ["train_core", "heldout_val"]]
    assert not set(tr.tolist()).intersection(val.tolist())
    labels = d["labels"].to(DEVICE)
    rng = torch.Generator().manual_seed(42)
    perms = torch.stack([torch.randperm(len(E), generator=rng) for _ in range(100)]).to(DEVICE)
    rows = []
    for seed in range(1, 6):
        base, project = projectors("CUB", "I7ddo", seed, E)
        c = project(d["clean_feats"])
        views = [project(v[tr]) for v in d["aug_feats"].values()]
        train, test = c[tr], c[val]
        mu = train.mean(0)
        metric = ConceptMetric.fit(train, labels[tr], 200, views)
        proto = prototype_heads(torch.stack([train, *views]), labels[tr])
        for name, head in [("base", base), ("metric", metric), ("within_mean", lambda x: proto(x)["within_mean"])]:
            with torch.enable_grad():
                z = train.detach().requires_grad_(True)
                scores = head(z)
                top = scores.topk(2, dim=1).values
                grad, = torch.autograd.grad((top[:, 0]-top[:, 1]).sum(), z)
            order = ((train-mu)*grad).abs().mean(0).argsort(descending=True)
            ref = head(test)
            acc = 100*(ref.argmax(1)==labels[val]).double().mean().item()
            for k in (16,32,64):
                idx = torch.cat((order[None], perms))[:, :k]
                mask = torch.zeros(len(idx),len(E),device=DEVICE,dtype=torch.bool).scatter_(1,idx,True)
                values = []
                for block in mask.split(8):
                    x = torch.where(block[:,None,:], mu, test)
                    pred = head(x.flatten(0,1)).argmax(1).view(len(block),-1)
                    values.extend((100*(pred==labels[val]).double().mean(1)).tolist())
                rows.append(dict(seed=seed,head=name,k=k,baseline=acc,selected=values[0],
                                 random=values[1:],excess=values[0]-mean(values[1:])))
    for h in ("base","metric","within_mean"):
        for k in (16,32,64):
            v = [r["excess"] for r in rows if r["k"]==k and r["head"]==h]
            print(h,k,round(mean(v),3),[round(x,2) for x in v])
    Path("experiment_results/codex_cub_headwise.json").write_text(json.dumps(rows,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
