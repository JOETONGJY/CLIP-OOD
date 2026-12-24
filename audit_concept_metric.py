"""Audit the r2 inputs and report paired changes. Run from the repository root."""
from pathlib import Path
import hashlib
import json
import sys
from statistics import mean, stdev


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check(ok, name):
    if not ok:
        raise ValueError(name)


def main(path):
    rows = read(path)
    history = read("logs/results/srdaP_6ds_target_eval.json")
    refs = {r["run"]: r for r in history["runs"]}
    datasets = ["CUB", "PACS", "AWA2", "LADA", "LADV", "OfficeHome"]
    paper = {"CUB": 59.60, "AWA2": 87.66, "LADA": 80.00, "LADV": 68.01}
    keyed = {(r["dataset"], r["arm"], r["seed"]): r for r in rows}
    check(len(keyed) == len(rows) == 36, "expected 36 unique evaluations")
    for ds in datasets:
        source = sha(f"cache/{ds}_train_aug.pt")
        check(sha(f"cache/{ds}_target_test.pt") == history["target_cache_sha256"][ds], ds)
        for seed in [1, 2, 3]:
            rng = []
            for arm in ["I0", "I7ddo"]:
                r = keyed[ds, arm, seed]
                name = f"{ds}_{arm}_r2_seed{seed}"
                meta = read(f"logs/results/{name}.json")
                rng.append(meta["rng_audit"])
                split = meta["train_subset"]
                check(split["split_name"] == "train_core" and split["split_cache_sha256"] == source, name)
                check(sha(f"checkpoints/{name}_final.pth") == refs[name]["ckpt_sha256"], name)
                check(abs(r["target"]["base"] - refs[name]["target_acc"]) <= .00501, name)
            check(rng[0] == rng[1], f"RNG mismatch {ds} {seed}")
    print("36/36 r2 inputs and baselines verified")
    for arm in ["I0", "I7ddo"]:
        group = [r for r in rows if r["arm"] == arm]
        print(arm, "target macro")
        for key in group[0]["target"]:
            print(key, round(mean(r["target"][key] for r in group), 4))
        for ds in datasets:
            sample = [r["target"] for r in group if r["dataset"] == ds]
            x = [r["paired"] for r in sample]
            d = [r["paired"] - r["base"] for r in sample]
            print(f"{ds} {mean(x):.3f} +/- {stdev(x):.3f} delta {mean(d):+.3f} min {min(d):+.3f}")
        for key in ["base", "paired", "paired_alone"]:
            avg = mean(r["target"][key] for r in group if r["dataset"] in paper)
            print("4 datasets", key, round(avg, 4), "vs LanCE", round(avg - mean(paper.values()), 4))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiment_results/concept_metric_v1.json")
