"""Additional PACS and OfficeHome domains. No optimization or reuse of target statistics."""
import argparse
import json
from pathlib import Path
from statistics import mean

import clip
import torch
from PIL import Image

from probe_concept_metric import DEVICE, embeddings, load, run


@torch.no_grad()
def encode(ds, domains, class_file):
    root = Path("data/pacs") / ds
    classes = {name: int(i) for i, name in (line.split() for line in
               (Path("data/pacs") / class_file).read_text().splitlines())}
    model, preprocess = clip.load("ViT-L/14", device=DEVICE)
    model.eval()
    for domain, count in domains:
        folder = root / domain
        paths = sorted(p for p in folder.glob("*/*") if p.suffix.lower() in {".jpg", ".png"})
        if len(paths) != count or {p.parent.name for p in paths} != set(classes):
            raise ValueError(domain)
        names = [p.relative_to(root).as_posix() for p in paths]
        labels = torch.tensor([classes[p.parent.name] for p in paths])
        cache = Path(f"cache/{ds}_metric_{domain}_v1.pt")
        if cache.exists():
            d = load(cache)
            if names != d["paths"] or not torch.equal(labels, d["labels"]):
                raise ValueError(f"cache mismatch: {domain}")
            continue
        features = []
        for start in range(0, count, 64):
            batch = []
            for p in paths[start:start+64]:
                with Image.open(p) as image:
                    batch.append(preprocess(image.convert("RGB")))
            features.append(model.encode_image(torch.stack(batch).to(DEVICE)).cpu())
        feats = torch.cat(features)
        if not torch.isfinite(feats).all() or (feats.norm(dim=1) == 0).any():
            raise ValueError(domain)
        with cache.open("xb") as f:
            torch.save(dict(feats=feats, labels=labels, paths=names), f)
        print(domain, feats.shape, flush=True)


@torch.no_grad()
def evaluate(ds, domains, class_file, seeds):
    encode(ds, domains, class_file)
    data = load(f"cache/{ds}_train_aug.pt")
    E = embeddings([ds])[ds]
    rows = []
    for domain, _ in domains:
        target = load(f"cache/{ds}_metric_{domain}_v1.pt")
        for arm in ["I0", "I7ddo"]:
            for seed in seeds:
                r = run(ds, E, arm, seed, data, target)
                rows.append(dict(domain=domain, n=len(target["labels"]), **r))
            print(domain, arm, {k: round(mean(t["target"][k] for t in rows[-len(seeds):]), 3)
                                for k in r["target"]}, flush=True)
    tag = "" if seeds == [1, 2, 3] else "_seeds_" + "_".join(map(str, seeds))
    Path(f"experiment_results/concept_metric_{ds.lower()}_extra{tag}.json").write_text(
        json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()
    evaluate("OfficeHome", [("Clipart", 4365), ("Product", 4439)], "officehome_classes.txt", args.seeds)
    evaluate("PACS", [("cartoon", 2344), ("sketch", 3929)], "classes.txt", args.seeds)
