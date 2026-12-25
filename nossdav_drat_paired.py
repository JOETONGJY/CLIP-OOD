"""P0-3: DRAT vs 固定q75 / budget 的有效识别率逐图配对 bootstrap (GPT 外审要求)。

对每个 (数据集, 方法): 在 48 网络条件上汇集逐图有效识别实例 (correct ∧ on-time),
配对重采样 B 次得策略间差值的分布与 95% CI。两个口径: ALL (48 条件) 与
CONSTRAINED (bw∈{0.5,1,2}, 24 条件)。复用 nossdav_drat_replay 的 prepare/policy_cells
(同一实现, 无重复逻辑)。

输出: experiment_results/NOSSDAV2027/E7_DRAT/drat_paired_{ds}.csv
用法: python nossdav_drat_paired.py [--boot 2000] [--datasets CUB PACS LADV LADA]
"""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from nossdav_drat_replay import prepare, policy_cells  # noqa: E402

ROOT = Path("experiment_results/NOSSDAV2027") / "E7_DRAT"
CONST_BW = {0.5, 1.0, 2.0}
BWS = (.5, 1, 2, 5, 10, 20)
NETS = (20, 50)
DLS = (100, 200, 500, 1000)


def eff_vector(prep, j, tag, bw, net, dl):
    cells = policy_cells(prep, j, bw, net, dl)
    sel, cost_base, _ = cells[tag]
    n = prep["n"]
    size = prep["b"][np.arange(n), sel]
    base_sel = cost_base[sel] if np.ndim(cost_base) else cost_base
    latency = base_sel + size * .008 / bw
    hit = prep["truth"][j, np.arange(n), sel].astype(bool)
    return (hit & (latency <= dl)).astype(np.float64) * 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--datasets", nargs="*", default=["CUB", "PACS", "LADV", "LADA"])
    ap.add_argument("--boot_seed", type=int, default=20261225)
    a = ap.parse_args()
    rows = ["dataset,method,scope,pair,diff_mean_pct,ci_lo,ci_hi,n_images"]

    for ds in a.datasets:
        prep = prepare(ds, None)
        for method in ("DuPo", "DDO"):
            jruns = [j for j, r in enumerate(prep["runs"])
                     if prep["src"][r]["method"] == method]
            for scope, bwset in (("ALL", None), ("CONSTRAINED", CONST_BW)):
                pooled = {tag: [] for tag in ("DRAT", "q75", "budget")}
                for bw in BWS:
                    if bwset is not None and bw not in bwset:
                        continue
                    for net in NETS:
                        for dl in DLS:
                            for j in jruns:
                                for tag in pooled:
                                    pooled[tag].append(eff_vector(prep, j, tag, bw, net, dl))
                pooled = {t: np.concatenate(v) for t, v in pooled.items()}
                n_img = len(pooled["DRAT"])
                rng = np.random.default_rng(a.boot_seed + hash((ds, method, scope)) % 1000)
                for base_tag in ("q75", "budget"):
                    diff = pooled["DRAT"] - pooled[base_tag]
                    idx = rng.integers(0, n_img, size=(a.boot, n_img))
                    boot = diff[idx].mean(axis=1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    rows.append(f"{ds},{method},{scope},DRAT-vs-{base_tag},"
                                f"{diff.mean():.2f},{lo:.2f},{hi:.2f},{n_img}")
                    print(f"[paired] {ds}/{method}/{scope} DRAT-{base_tag}: "
                          f"{diff.mean():+.2f} [{lo:+.2f},{hi:+.2f}] (n={n_img})", flush=True)
        del prep
    with open(ROOT / "drat_paired_bootstrap.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print("[saved]", ROOT / "drat_paired_bootstrap.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
