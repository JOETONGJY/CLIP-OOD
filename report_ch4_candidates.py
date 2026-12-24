"""Cross-check each target baseline and aggregate by seed, domain and dataset."""
from statistics import mean
from pathlib import Path
import argparse
import json

DOMAINS = {"CUB": [], "AWA2": [], "LADA": [], "LADV": [],
           "PACS": ["cartoon", "sketch"], "OfficeHome": ["Clipart", "Product"]}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def report(path):
    obj = read(path)
    cfg = obj["config"]
    datasets = [d for d in DOMAINS if d in cfg["datasets"]]
    runs = {(r["dataset"], r["arm"], r["seed"]): r["scores"] for r in obj["rows"]}
    if len(runs) != len(obj["rows"]) or len(runs) != len(datasets)*2*len(cfg["seeds"]):
        raise ValueError("missing or duplicate run")
    keys = next(iter(runs.values()))["clean"].keys()
    if cfg["target"] and set(cfg["seeds"]) <= {1, 2, 3}:
        ref = {}
        for suffix in ["v1", "pacs_extra", "officehome_extra"]:
            for row in read(f"experiment_results/concept_metric_{suffix}.json"):
                ref[row["dataset"], row["arm"], row["seed"], row.get("domain", "original")] = row["target"]["base"]
        n = 0
        for i, scores in runs.items():
            for domain in ["original", *DOMAINS[i[0]]]:
                if abs(scores[domain]["base"]-ref[(*i, domain)]) > 0.00001:
                    raise ValueError((i, domain))
                n += 1
        print(n, "target baselines verified")
    for arm in ("I0", "I7ddo"):
        print(arm, *datasets, "macro delta wins")
        def row(key):
            return [mean(runs[d, arm, seed][s][key] for seed in cfg["seeds"]
                         for s in (["original", *DOMAINS[d]] if cfg["target"] else ["clean", "aug"]))
                    for d in datasets]
        base = row("base")
        for k in keys:
            values = row(k)
            print(k, *(f"{v:.2f}" for v in values), f"{mean(values):.4f}",
                  f"{mean(values)-mean(base):+.3f}", sum(x > b for x, b in zip(values, base)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+")
    for path in parser.parse_args().results:
        report(path)
