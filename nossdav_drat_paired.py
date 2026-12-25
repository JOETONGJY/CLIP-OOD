"""P0-3: DRAT vs 固定q75 / budget 配对 cluster bootstrap (GPT 外审修订)。

cluster = 原始图片。每图的 eff 实例 (48 条件 × 3 seeds) 先取均值, 再按 image 索引
配对重采样。固定 rng 种子。复用 nossdav_drat_replay 的 prepare + policy_cells。

输出: E7_DRAT/drat_paired_{ds}.csv
用法: python nossdav_drat_paired.py [--boot 2000]
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--datasets", nargs="*", default=["CUB", "PACS", "LADV", "LADA"])
    ap.add_argument("--boot_seed", type=int, default=20261225)
    a = ap.parse_args()
    rng = np.random.default_rng(a.boot_seed)
    rows = ["dataset,method,scope,pair,diff_mean_pct,ci_lo,ci_hi"]

    for ds in a.datasets:
        prep = prepare(ds, None)
        n = prep["n"]
        truth, src, runs, b = prep["truth"], prep["src"], prep["runs"], prep["b"]
        arange_n = np.arange(n)

        for method in ("DuPo", "DDO"):
            jruns = [j for j, r in enumerate(runs) if src[r]["method"] == method]
            cells_all = [(bw, net, dl) for bw in BWS for net in NETS for dl in DLS]
            con_mask = np.array([c[0] in CONST_BW for c in cells_all])

            # 策略集合
            tags = ["DRAT", "q75", "budget"]
            # 逐策略逐 run 逐 cell 的 eff (100*correct∧ontime), 形状 (n_runs, n_cells, n)
            eff = np.empty((len(tags), len(jruns), len(cells_all), n))
            for ci, (bw, net, dl) in enumerate(cells_all):
                cells = policy_cells(prep, jruns[0], bw, net, dl)
                sels = {t: cells[t][0] for t in tags}
                for ti, tag in enumerate(tags):
                    sel = sels[tag]
                    base = cells[tag][1]
                    size = b[arange_n, sel]
                    bs = base[sel] if np.ndim(base) else base
                    lat = bs + size * .008 / bw
                    hit = truth[jruns[0], arange_n, sel].astype(bool)
                    # 选择可能因 run 不同 (DRAT 用 acc[j]), 但 sel/base 对固定 cell 是确定性的;
                    # 这里每个 tag 用 jruns[0] 的 sel (策略确定性), run 差异在 truth 逐 run 取
                    for ji, j in enumerate(jruns):
                        hit_j = truth[j, arange_n, sel].astype(bool)
                        eff[ti, ji, ci] = (hit_j & (lat <= dl)).astype(np.float64) * 100.0

            for scope, mask in (("ALL", np.ones(len(cells_all), dtype=bool)),
                                ("CONSTRAINED", con_mask)):
                c_idx = np.nonzero(mask)[0]
                pooled = {ti: eff[ti][:, c_idx, :].mean(axis=(0, 1)) for ti in range(len(tags))}
                img_q75 = pooled[1]
                img_budget = pooled[2]
                img_dr = pooled[0]
                for label, diff_img in (("DRAT-vs-q75", img_dr - img_q75),
                                         ("DRAT-vs-budget", img_dr - img_budget)):
                    idx = rng.integers(0, n, size=(a.boot, n))
                    boot = diff_img[idx].mean(axis=1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    rows.append(f"{ds},{method},{scope},{label},"
                                f"{diff_img.mean():.2f},{lo:.2f},{hi:.2f}")
                    print(f"[paired] {ds}/{method}/{scope} {label}: "
                          f"{diff_img.mean():+.2f} [{lo:+.2f},{hi:+.2f}]", flush=True)
    with open(ROOT / "drat_paired_bootstrap.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print("[saved]", ROOT / "drat_paired_bootstrap.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
