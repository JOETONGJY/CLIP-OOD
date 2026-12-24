"""Offline DRAT replay. Run from the CLIP-OOD root, no model training."""
import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np
from nossdav_drat import fit_cost, predict_cost, choose

ROOT = Path("experiment_results/NOSSDAV2027")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load_grid(folder, ds, split, names, runs):
    sizes, hits = [], []
    for c in names:
        with np.load(folder / f"{ds}_{split}_{c}.npz", allow_pickle=False) as z:
            identity = np.column_stack((z["labels"], z["orig_bytes"], z["wh"][:, :2]))
            if not sizes:
                ref = identity
            if not np.array_equal(ref, identity):
                raise ValueError(f"unaligned samples {ds}/{split}/{c}")
            ids = list(z["runs"].astype(str))
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate run")
            hits.append(z["correct"][[ids.index(r) for r in runs]])
            sizes.append(z["bytes"].astype(float))
    b = np.column_stack(sizes)
    if not np.isfinite(b).all() or np.any(b <= 0) or not np.array_equal(b[:, 0], ref[:, 1]):
        raise ValueError("invalid encoded sizes")
    return b, ref[:, 2:].astype(float).prod(axis=1), np.stack(hits, axis=-1)


def replay(ds, out, check):
    base = ROOT / "conditions"
    folder = base / "predictions"
    e3 = read(ROOT / "E3_efficiency/e3_efficiency.json")["datasets"][ds]
    times = {"clean": 0., **e3["jpeg_encode_ms_per_image"],
             **e3.get("jpegres_encode_ms_per_image", {})}
    names = ["clean", "q50", "q75"] + sorted(
        c for c in times if re.fullmatch(r"q\d+(_r\d+)?", c) and c not in ("q50","q75"))
    enc = np.array([times[c] for c in names], float)
    server = e3["decode_preprocess_ms_per_image"] + e3["inference_ms_per_image_b1"]
    src = read(base / f"{ds}_eval.json")["results"]["heldout_val"]["clean"]
    runs = sorted(r for r, v in src.items() if v["method"] in ("DDO","DuPo"))
    if any(sum(src[r]["method"] == m for r in runs) != 3 for m in ("DDO","DuPo")):
        raise ValueError("expected three heads per method")
    val, px, correct = load_grid(folder, ds, "heldout_val", names, runs)
    if check:
        load_grid(folder, ds, "target_test", names, runs)
        print(ds, len(names), "timed configurations aligned", len(runs), "heads")
        return
    model = fit_cost(val[:,1], px, val, clean_idx=0, probe_idx=1)
    acc = correct.mean(axis=1)
    lock = dict(names=names, runs=runs, accuracy=acc.tolist(), model=model,
                encode_ms=enc.tolist(), server_ms=server)
    (out / f"{ds}_source.json").write_text(json.dumps(lock), encoding="utf8")
    b, px, truth = load_grid(folder, ds, "target_test", names, runs)
    pred = predict_cost(model, b[:,1], px, clean_bytes=b[:,0])
    # Reuse the q50 probe if selected. Otherwise pay both encodes.
    extra = enc.copy()
    extra[1] = 0
    idx = np.arange(len(px))
    with (out / f"{ds}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("method run strategy mbps net_ms deadline_ms acc_pct eff_pct miss_pct mean_bytes latency_ms p95_ms".split())
        for bw in (.5, 1, 2, 5, 10, 20):
            for net in (20, 50):
                fixed = server + net + extra + enc[1]
                estimated = fixed + pred * .008 / bw
                for dl in (100, 200, 500, 1000):
                    feasible = estimated <= dl
                    # Largest predicted payload within budget, no accuracy lookup.
                    budget = np.where(feasible.any(1), np.where(feasible,pred,-1).argmax(1),
                                      estimated.argmin(1))
                    for j, r in enumerate(runs):
                        policy = choose(model, pred, acc[j], fixed, bw, dl)
                        for tag, sel, cost in [
                            ("original", np.zeros(len(px),int), server+net+enc),
                            ("q75", np.full(len(px),2), server+net+enc),
                            ("budget", budget, fixed), ("DRAT", policy, fixed)]:
                            size = b[idx,sel]
                            latency = cost[sel] + size * .008 / bw
                            hit = truth[j,idx,sel].astype(bool)
                            ok = latency <= dl
                            w.writerow([src[r]["method"],r,tag,bw,net,dl,100*hit.mean(),
                                        100*(hit & ok).mean(),100*(~ok).mean(),size.mean(),
                                        latency.mean(),np.percentile(latency,95)])
    np.savetxt(out / f"{ds}_mape.csv", (100*abs(pred-b)/b).mean(0)[None],
               delimiter=",",header=",".join(names),comments="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["CUB","PACS","LADV","LADA"])
    p.add_argument("--check", action="store_true", help="validate inputs only")
    p.add_argument("--out", type=Path, default=ROOT/"E7_DRAT")
    args = p.parse_args()
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=False)
    for dataset in args.datasets:
        replay(dataset, args.out, args.check)
