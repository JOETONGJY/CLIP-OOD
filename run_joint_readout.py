"""Screen on source only by default. All configurations shared across datasets."""
import argparse
import json
from pathlib import Path
from statistics import mean
import torch
from torch.nn import functional as F
from probe_concept_metric import DEVICE, CONCEPTS, embeddings, load
from run_ch4_candidates import projectors, EXTRA
from model.joint_readout import JointReadout
from model.concept_metric import ConceptMetric, unit_scores
from model.reference_head import ReferenceHead


def evaluate(data, ds, seed, E, targets, full, reference):
    head, project = projectors(ds, "I7ddo", seed, E)
    tr, va = (torch.as_tensor(data["split"][s]).long() for s in ("train_core","heldout_val"))
    labels = data["labels"].to(DEVICE)
    assert torch.equal(torch.cat((tr,va)).sort().values, torch.arange(len(labels)))
    def pair(x):
        return F.normalize(x.float().to(DEVICE)) @ E.T, project(x)
    train = []
    checks = {}
    for i,x in enumerate([data["clean_feats"], *data["aug_feats"].values()]):
        train.append(pair(x[tr]))
        checks["clean" if not i else f"view{i}"] = (*pair(x[va]),labels[va])
    for key,t in targets.items():
        checks[key] = (*pair(F.normalize(t["feats"].float())),t["labels"].to(DEVICE))
    raw, adapted = zip(*train)
    y = labels[tr]
    scores = {k:{} for k in checks}
    def record(key, method, logits):
        if not torch.isfinite(logits).all():
            raise ValueError(method)
        scores[key][method] = float((logits.argmax(1)==checks[key][2]).double().mean()*100)
    x1 = ConceptMetric.fit(adapted[0],y,head[-1].out_features,adapted[1:])
    for key,(_,c,_) in checks.items():
        record(key,"free",head(c))
        record(key,"x1",x1(c))
    if reference:
        for ctrl in ("paired","clean","pooled"):
            frozen = ReferenceHead.fit(raw, raw, y, ctrl)
            joint = ReferenceHead.fit(raw, adapted, y, ctrl)
            same = ReferenceHead.fit(adapted, adapted, y, ctrl)
            for key,(r,c,_) in checks.items():
                a = unit_scores(joint.angular(F.normalize(r-joint.center,dim=-1)))
                b = unit_scores(same.angular(F.normalize(c-same.center,dim=-1)))
                record(key,ctrl+"_angular_pair",a+b)
                record(key,ctrl+"_reverse",b+unit_scores(frozen.discriminant(r)))
                record(key,ctrl+"_angle",a)
                record(key,ctrl+"_alone",frozen(r,r))
                record(key,ctrl+"_free",joint(r,c))
                record(key,ctrl+"_same",same(c,c))
                record(key,ctrl+"_disc",joint.discriminant(c))
                record(key,ctrl+"_linear_pair",unit_scores(frozen.discriminant(r))+unit_scores(joint.discriminant(c)))
        return dict(ds=ds, seed=seed, scores=scores)
    for mode in ("raw","sum","split"):
        fit = JointReadout(raw, adapted, y, mode)
        heads = {}
        chosen = .1 if mode=="sum" else .01
        for strength in ([.01,.1,1.,10.] if full else [chosen]):
            for angular in (False,True):
                name = f"{mode}_{strength:g}_{'cos' if angular else 'lda'}"
                heads[name] = fit.head(strength, angular=angular)
        for ctrl in ("pooled","clean"):
            heads[f"{mode}_{ctrl}"] = fit.head(control=ctrl)
            heads[f"{mode}_{ctrl}_cos"] = fit.head(chosen, control=ctrl, angular=True)
        for key,(r,c,_) in checks.items():
            x = fit.encode(r,c)
            for name,h in heads.items():
                record(key,name,h(x))
    return dict(ds=ds, seed=seed, scores=scores)


def avg(row, method, target):
    s = row["scores"]
    if target:
        return mean(s[k][method] for k in ["original",*EXTRA.get(row["ds"],())])
    return .5*(s["clean"][method]+mean(v[method] for k,v in s.items() if k.startswith("view")))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",required=True)
    p.add_argument("--target",action="store_true")
    p.add_argument("--grid",action="store_true")
    p.add_argument("--reference",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+",default=[1,2,3,4,5])
    args = p.parse_args()
    if Path(args.out).exists():
        raise FileExistsError(args.out)
    rows = []
    for ds,E in embeddings(CONCEPTS).items():
        targets = {}
        if args.target:
            targets["original"] = load(f"cache/{ds}_target_test.pt")
            for d in EXTRA.get(ds,()):
                targets[d] = load(f"cache/{ds}_metric_{d}_v1.pt")
        data = load(f"cache/{ds}_train_aug.pt")
        rows.extend(evaluate(data,ds,i,E,targets,args.grid,args.reference) for i in args.seeds)
    with open(args.out,"x") as f:
        json.dump(rows,f,indent=2)
    print(*CONCEPTS)
    for name in rows[0]["scores"]["clean"]:
        vs = [mean(avg(r,name,args.target) for r in rows if r["ds"]==d) for d in CONCEPTS]
        print(name,round(mean(vs),4),*[round(v,2) for v in vs])


if __name__=="__main__":
    main()
