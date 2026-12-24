"""Evaluate all crossed checkpoints and compare same-seed reruns to r2."""
from itertools import product
from statistics import mean
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from probe_concept_metric import embeddings, load, DEVICE
from pacs_seed_cross import name


@torch.no_grad()
def main():
    e = embeddings(["PACS"])["PACS"]
    targets = {}
    for d, suffix in [("art", "target_test"), ("cartoon", "metric_cartoon_v1"), ("sketch", "metric_sketch_v1")]:
        t = load(f"cache/PACS_{suffix}.pt")
        targets[d] = F.normalize(F.normalize(t["feats"].float()).to(DEVICE)) @ e.T, t["labels"]
    rows = []
    for i,s,v in [*product((1,4), repeat=3), (1,5,5), (5,5,5)]:
        key = name(i,s,v)
        if s == 5:
            key = "PACS_I0_swap16_seed5" if i==1 else "PACS_I0_r2_seed5"
        meta = json.loads(Path(f"logs/results/{key}.json").read_text(encoding="utf8"))
        assert meta["completed_epochs"] == 100 and meta["seed"] == (5 if s == 5 else i)
        assert meta["rng_audit"]["shuffle_seed"] == s*1000003+7
        assert meta["rng_audit"]["view_seed"] == v*1000003+11
        state = load(f"checkpoints/{key}_final.pth")
        if i == s == v and i != 5:
            ref = load(f"checkpoints/PACS_I0_r2_seed{i}_final.pth")
            assert state.keys()==ref.keys() and all(torch.equal(state[k],ref[k]) for k in state)
        head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LayerNorm(len(e)), torch.nn.Linear(len(e),7))
        head.load_state_dict({k.split(".",1)[1]:w for k,w in state.items() if k.startswith("classifier.")})
        head.to(DEVICE).eval()
        scores = {d:100*(head(c).argmax(1).cpu()==y).double().mean().item() for d,(c,y) in targets.items()}
        row = dict(init=i, shuffle=s, view=v, clean=meta["source_val"]["clean"]["acc"],
                   **scores, macro=mean(scores.values()))
        print(*(round(x,3) for x in row.values()))
        rows.append(row)
    for factor in ("init","shuffle","view"):
        delta = [mean(r["macro"] for r in rows[:8] if r[factor]==s) for s in (1,4)]
        print(factor,delta,delta[1]-delta[0])
    Path("experiment_results/codex_pacs_cross.json").write_text(json.dumps(rows,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
