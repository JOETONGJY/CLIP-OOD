"""Recompute five-seed comparisons from raw per-domain predictions."""
import json
from pathlib import Path
from statistics import mean, stdev
from report_ch4_candidates import DOMAINS, read

def aggregate():
    rows = {}
    for f in ("ch4_compare_v1", "glm_a_s45"):
        for r in read("experiment_results/" + f + ".json")["rows"]:
            ds, a, s = r["dataset"], r["arm"], r["seed"]
            key = (ds, a, s)
            assert key not in rows
            domains = ["original", *DOMAINS[ds]]
            assert set(r["scores"]) == set(domains + ["clean", "aug"])
            rows[key] = {m:mean(r["scores"][t][m] for t in domains)
                         for m in ("base","metric","within_mean","pooled","lda")}
    assert len(rows) == 60
    data = {}
    for arm in ["I0","I7ddo"]:
        for m in ("base","metric","within_mean","pooled","lda"):
            scores = {d:[rows[d,arm,i][m] for i in range(1,6)] for d in DOMAINS}
            macro = list(map(mean,zip(*scores.values())))
            data[arm+"_"+m] = dict(per_dataset=scores, macro=macro, avg=mean(macro), sd=stdev(macro))
            print(arm,m,*(round(mean(v),3) for v in scores.values()),"mean/sd",round(mean(macro),4),round(stdev(macro),4),"seeds",*[round(v,3) for v in macro])
    for other in ("within_mean","pooled","base"):
        delta = {d:[x-y for x,y in zip(data["I7ddo_metric"]["per_dataset"][d],
                                       data["I7ddo_"+other]["per_dataset"][d])] for d in DOMAINS}
        print("X1 vs",other,"without PACS",mean(mean(v) for d,v in delta.items() if d!="PACS"),"wins",sum(x>0 for v in delta.values() for x in v))
    print("PACS I0", data["I0_base"]["per_dataset"]["PACS"])
    Path("experiment_results/codex_ch4_five.json").write_text(json.dumps(data,indent=2),encoding="utf8")

if __name__=="__main__":
    aggregate()
