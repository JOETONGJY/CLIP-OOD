"""Check all saved target rows against both historical baselines and both runs."""
from pathlib import Path
import json
from statistics import mean, stdev

def read(name):
    return json.loads(Path("experiment_results",name+".json").read_text(encoding="utf8"))


def index(rows):
    result = {(r["ds"],r["seed"]):r["scores"] for r in rows}
    assert len(result)==len(rows)==30
    return result


def main():
    ref = read("codex_ch4_five")
    old = index(read("reference_eval_all"))
    new = index(read("reference_controls"))
    domains = {"PACS":["cartoon","sketch"],"OfficeHome":["Clipart","Product"]}
    dslist = list(ref["I7ddo_metric"]["per_dataset"])
    methods = new["CUB",1]["clean"].keys()
    table = {k:{} for k in methods}
    for ds in dslist:
        splits = ["original",*domains.get(ds,[])]
        for seed in range(1,6):
            row = new[ds,seed]
            for split,values in old[ds,seed].items():
                assert all(row[split][k]==v for k,v in values.items())
            for k in methods:
                table[k].setdefault(ds,[]).append(mean(row[s][k] for s in splits))
            for k,other in [("free","base"), ("x1","metric"), ("pooled_disc","pooled")]:
                assert abs(table[k][ds][-1]-ref["I7ddo_"+other]["per_dataset"][ds][seed-1])<1e-6
        assert len(set(table["paired_alone"][ds]))==1
    for key in ("paired_free","paired_alone","x1","free","paired_same","paired_linear_pair",
                "paired_angular_pair","paired_reverse","pooled_free","clean_free"):
        vals = table[key]
        macro = list(map(mean,zip(*vals.values())))
        pairs = [(a-b) for d in dslist for a,b in zip(table["paired_free"][d],vals[d])]
        print(key,round(mean(macro),4),round(stdev(macro),4),"wins",sum(p>0 for p in pairs),
              "delta excluding PACS",round(mean(mean(table["paired_free"][d])-mean(vals[d])
                                                 for d in dslist if d!="PACS"),4))
    for ds,vs in table["paired_free"].items():
        print(ds,round(mean(vs),4),round(stdev(vs),4),round(mean(vs)-mean(table["paired_alone"][ds]),4))
    Path("experiment_results/reference_summary.json").write_text(json.dumps(table,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
