"""Locked DomainNet Real -> Painting confirmation for the two-branch classifier."""
import argparse
import json
from pathlib import Path
import torch
import clip
from torch.nn import functional as F
from run_ch4_candidates import projectors, accuracy
from probe_concept_metric import DEVICE, load
from model.reference_head import ReferenceHead

DS = "DomainNet"


def validate(data):
    y = data["labels"]
    ann = Path("data/domainnet/dn_real_train.txt").read_text(encoding="utf8").splitlines()
    if y.tolist() != [int(line.rsplit(",",1)[1]) for line in ann]:
        raise ValueError("annotation mismatch")
    tr,va = [torch.as_tensor(data["split"][k]).long() for k in ("train_core","heldout_val")]
    if not torch.equal(torch.cat((tr,va)).sort().values,torch.arange(len(y))):
        raise ValueError("split mismatch")
    if len(data["aug_feats"])!=7 or y[tr].unique().numel()!=345:
        raise ValueError("incomplete class or view coverage")
    for v in [data["clean_feats"],*data["aug_feats"].values()]:
        if v.shape!=(len(y),768):
            raise ValueError("feature shape")
        for chunk in v.split(2048):
            if not torch.isfinite(chunk).all() or (chunk.float().norm(dim=1)<1e-6).any():
                raise ValueError("invalid or unreadable image")
    return tr,va


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--branches",action="store_true",help="also report the frozen angular branch")
    p.add_argument("--out")
    p.add_argument("--seeds",type=int,nargs="+",default=[1,2,3])
    args=p.parse_args()
    data=load("cache/DomainNet_train_aug.pt")
    tr,va=validate(data)
    print("Verified split",len(tr),len(va),flush=True)
    if args.check:
        return
    if not args.out or Path(args.out).exists():
        p.error("choose an unused --out file")
    names=list(dict.fromkeys(s.strip() for s in Path("data/domainnet/dn_concepts.txt").read_text(encoding="utf8").splitlines()))
    cm,_=clip.load("ViT-L/14",device=DEVICE)
    E=F.normalize(cm.encode_text(clip.tokenize(names).to(DEVICE)).float())
    del cm
    target=load("cache/DomainNet_target_test.pt")
    y=data["labels"][tr].long()
    def encode(fn,x,idx):
        return torch.cat([fn(x[i]).cpu() for i in idx.split(2048)])
    def frozen(x):
        return F.normalize(x.to(DEVICE).float()) @ E.T
    views=[data["clean_feats"],*data["aug_feats"].values()]
    raw=[encode(frozen,x,tr) for x in views]
    alone=ReferenceHead.fit(raw,raw,y)
    out=[]
    for seed in args.seeds:
        base,_=projectors(DS,"I0",seed,E)
        free,project=projectors(DS,"I7ddo",seed,E)
        changed=[encode(project,x,tr) for x in views]
        full=ReferenceHead.fit(raw,changed,y)
        rows={}
        for key,x,labels in [("source_clean",views[0][va],data["labels"][va]),
                             ("painting",target["feats"],target["labels"])]:
            idx=torch.arange(len(labels))
            r,c=encode(frozen,x,idx),encode(project,x,idx)
            scores={"base":base(r.to(DEVICE)).cpu(),"free":free(c.to(DEVICE)).cpu(),
                    "x3":alone(r,r),"x1_free":full.discriminant(c),"x3_free":full(r,c)}
            if args.branches:
                scores["angle"]=full.angular(F.normalize(r-full.center,dim=-1))
            rows[key]={k:accuracy(s,labels) for k,s in scores.items()}
        out.append(dict(seed=seed,scores=rows))
        print(seed,rows,flush=True)
        del changed
    with open(args.out,"x") as f:
        json.dump(out,f,indent=2)


if __name__=="__main__":
    main()
