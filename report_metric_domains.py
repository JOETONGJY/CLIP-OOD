"""Equal weights across seeds, then target domains, then datasets."""
from statistics import mean
from audit_concept_metric import read, check


def main():
    prefix = "experiment_results/concept_metric_"
    rows = read(prefix + "v1.json")
    paper = dict(CUB=59.60, AWA2=87.66, LADA=80.00, LADV=68.01, PACS=89.75, OfficeHome=83.64)
    extra = {"PACS": ["cartoon", "sketch"], "OfficeHome": ["Clipart", "Product"]}
    for ds in extra:
        rows.extend(read(prefix + ds.lower() + "_extra.json"))
    summary = []
    for ds in paper:
        domains = ["original"] + extra.get(ds, [])
        result = {"paper": paper[ds]}
        for arm in ("I0", "I7ddo"):
            scores = []
            for domain in domains:
                group = [r for r in rows if r["dataset"] == ds and r["arm"] == arm
                         and r.get("domain", "original") == domain]
                check(sorted(r["seed"] for r in group) == [1, 2, 3], (ds, arm, domain))
                scores.append({k: mean(r["target"][k] for r in group) for k in group[0]["target"]})
            for key in scores[0]:
                result[arm + "_" + key] = mean(s[key] for s in scores)
        summary.append(result)
    summary.append({k: mean(d[k] for d in summary) for k in summary[0]})
    print("method", *paper, "macro")
    for key in summary[0]:
        print(key, *(f"{d[key]:.4f}" for d in summary))


if __name__ == "__main__":
    main()
