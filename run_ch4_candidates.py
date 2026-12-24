"""Fixed source-only fit. Each run writes to its own new file."""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import monotonic

import torch
from torch.nn import functional as F

from model.adapter import ProtectedLowRankAdapter
from model.ch4_candidates import METHODS, fit
from probe_concept_metric import CONCEPTS, DEVICE, embeddings, load

EXTRA = {"PACS": ("cartoon", "sketch"), "OfficeHome": ("Clipart", "Product")}


def projectors(ds, arm, seed, E):
    sd = load(f"checkpoints/{ds}_{arm}_r2_seed{seed}_final.pth")
    classes = len(sd["classifier.2.bias"])
    head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LayerNorm(len(E)),
                               torch.nn.Linear(len(E), classes))

    def restore(m, prefix):
        m.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
        return m.eval().to(DEVICE)

    restore(head, "classifier.")
    ad = restore(ProtectedLowRankAdapter(E.size(1)), "adapter.") if arm == "I7ddo" else None

    def project(x):
        x = F.normalize(x.float().to(DEVICE))
        return (ad(x)[0] if ad else x) @ E.T
    return head, project


def accuracy(scores, y):
    if not torch.isfinite(scores).all() or len(scores) != len(y):
        raise ValueError("invalid prediction")
    return 100 * (scores.argmax(1) == y).sum().item() / len(y)


@torch.no_grad()
def run(args, ds, seed, arm, E, data, targets):
    head, project = projectors(ds, arm, seed, E)
    train, val = [torch.as_tensor(data["split"][k], dtype=torch.long) for k in ("train_core", "heldout_val")]
    labels = data["labels"].long().to(DEVICE)
    if not torch.equal(torch.cat((train, val)).sort().values, torch.arange(len(labels))):
        raise ValueError("invalid split")
    x = project(data["clean_feats"])
    views = [project(v) for v in data["aug_feats"].values()]
    checks = {"clean": (x[val], labels[val]),
              "aug": (torch.cat([v[val] for v in views]), labels[val].repeat(len(views)))}
    for name, t in targets.items():
        checks[name] = project(F.normalize(t["feats"].float())), t["labels"].to(DEVICE)
    results = {k: {"base": accuracy(head(c), y)} for k, (c, y) in checks.items()}
    for kind in args.methods:
        model = fit(kind, x[train], [v[train] for v in views] if not args.clean_only else [],
                    labels[train], head, seed, args.epochs, args.width, args.align)
        for split, (c, y) in checks.items():
            for name, scores in model(c).items():
                results[split][name] = accuracy(scores, y)
        del model
    return dict(dataset=ds, seed=seed, arm=arm, scores=results)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", choices=METHODS, default=[m for m in METHODS if m != "metric"])
    p.add_argument("--datasets", nargs="+", choices=CONCEPTS, default=list(CONCEPTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--align", type=float, default=1.)
    p.add_argument("--clean-only", action="store_true")
    p.add_argument("--target", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if Path(args.out).exists():
        p.error("choose a new output file")
    start = monotonic()
    rows = []
    for ds, E in embeddings(args.datasets).items():
        data = load(f"cache/{ds}_train_aug.pt")
        targets = {}
        if args.target:
            targets["original"] = load(f"cache/{ds}_target_test.pt")
            for d in EXTRA.get(ds, ()):
                targets[d] = load(f"cache/{ds}_metric_{d}_v1.pt")
        for arm in ("I0", "I7ddo"):
            group = [run(args, ds, seed, arm, E, data, targets) for seed in args.seeds]
            rows.extend(group)
            splits = list(targets) or ["clean", "aug"]
            print(round(monotonic()-start, 1), ds, arm,
                  {k: round(mean(r["scores"][s][k] for r in group for s in splits), 2)
                   for k in group[0]["scores"]["clean"]}, flush=True)
    with open(args.out, "x", encoding="utf8") as f:
        json.dump(dict(config=vars(args), rows=rows), f, indent=2)


if __name__ == "__main__":
    main()
