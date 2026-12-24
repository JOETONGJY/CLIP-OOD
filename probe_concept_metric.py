"""Evaluate existing r2 checkpoints without training or modifying the backbone."""
import argparse
import json
from pathlib import Path

import clip
import torch
from torch.nn import functional as F

from model.adapter import ProtectedLowRankAdapter
from model.concept_metric import ConceptMetric

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


CONCEPTS = {
    "CUB": "CUB/cub_concepts.txt",
    "PACS": "pacs/pacs_concepts.txt",
    "AWA2": "awa2/awa2_conceptNet_concepts.txt",
    "LADA": "LAD_animal/LAD_animal_conceptNet_concepts.txt",
    "LADV": "LAD_vehicle/LAD_vehicle_conceptNet_concepts.txt",
    "OfficeHome": "pacs/officehome_concepts.txt",
}


def embeddings(datasets):
    model, _ = clip.load("ViT-L/14", device=DEVICE)
    result = {}
    for ds in datasets:
        path = Path("data") / CONCEPTS[ds]
        # Match historical Windows training (AWA2 has one non-ASCII name).
        encoding = "cp936" if ds == "AWA2" else "utf8"
        names = list(dict.fromkeys(s.rstrip() for s in path.read_text(encoding=encoding).splitlines()))
        result[ds] = F.normalize(model.encode_text(clip.tokenize(names).to(DEVICE)).float())
    return result


def run(ds, E, arm, seed, data, target):
    sd = load(f"checkpoints/{ds}_{arm}_r2_seed{seed}_final.pth")
    head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LayerNorm(len(E)),
                               torch.nn.Linear(len(E), sd["classifier.2.bias"].numel())).to(DEVICE)
    def restore(module, prefix):
        module.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
        return module.eval()
    restore(head, "classifier.")
    adapter = None
    if arm == "I7ddo":
        adapter = restore(ProtectedLowRankAdapter(E.size(1)).to(DEVICE), "adapter.")

    def project(x):
        z = F.normalize(x.to(DEVICE).float())
        return (adapter(z)[0] if adapter else z) @ E.T

    tr, val = [torch.as_tensor(data["split"][key], dtype=torch.long)
               for key in ("train_core", "heldout_val")]
    labels = data["labels"].long()
    if not torch.equal(torch.cat([tr, val]).sort().values, torch.arange(len(labels))):
        raise ValueError("invalid train/validation partition")
    x = project(data["clean_feats"])
    views = [project(v) for v in data["aug_feats"].values()]
    models = {m: ConceptMetric.fit(x[tr], labels[tr].to(DEVICE), head[2].out_features,
                                  [v[tr] for v in views], m)
              for m in ("centroid", "lda", "paired")}

    # Same class and view distribution, but no matching instance.
    shifted = tr.clone()
    for cls in labels[tr].unique():
        mask = labels[tr] == cls
        shifted[mask] = tr[mask].roll(1)
    models["unpaired"] = ConceptMetric.fit(x[tr], labels[tr].to(DEVICE), head[2].out_features,
                                           [v[shifted] for v in views])

    # Ordinary LDA with exactly the same samples and augmentations.
    pooled = torch.cat([x[tr]] + [v[tr] for v in views])
    models["pooled"] = ConceptMetric.fit(pooled, labels[tr].to(DEVICE).repeat(1 + len(views)),
                                          head[2].out_features, mode="lda")
    del pooled

    def evaluate(c, y):
        base = head(c)
        scores = {"base": base}
        for key, model in models.items():
            scores[key] = model(c, base)
            scores[key + "_alone"] = model(c)
        return {k: round(100 * (s.argmax(1).cpu() == y).double().mean().item(), 5)
                for k, s in scores.items()}

    row = dict(dataset=ds, arm=arm, seed=seed,
               clean=evaluate(x[val], labels[val]),
               aug=evaluate(torch.cat([v[val] for v in views]), labels[val].repeat(len(views))))
    if target:
        row["target"] = evaluate(project(F.normalize(target["feats"].float())), target["labels"])
    return row


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--datasets", nargs="+", choices=CONCEPTS, default=list(CONCEPTS))
    args = p.parse_args()
    rows = []
    for ds, E in embeddings(args.datasets).items():
        data = load(f"cache/{ds}_train_aug.pt")
        for v in [data["clean_feats"], *data["aug_feats"].values()]:
            if not torch.isfinite(v).all() or (v.float().norm(dim=1) == 0).any():
                raise ValueError(f"{ds}: invalid or incomplete view cache")
        target = load(f"cache/{ds}_target_test.pt") if args.target else None
        for arm in ["I0", "I7ddo"]:
            group = []
            for seed in args.seeds:
                row = run(ds, E, arm, seed, data, target)
                rows.append(row)
                group.append(row)
            for split in ("clean", "aug", "target") if target else ("clean", "aug"):
                print(ds, arm, split, {k: round(sum(r[split][k] for r in group)/len(group), 3)
                                       for k in row[split]}, flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
