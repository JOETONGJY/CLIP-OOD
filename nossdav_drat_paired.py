"""P0-3: DRAT vs 固定q75 / budget 配对 cluster bootstrap (GPT 外审 v1.3)。

v1.3: (a) 四集等权汇总用 (ds, method, scope, pair) 键保存逐图差值, 每数据集独立生成
        B 个 bootstrap mean 再按轮次等权平均 (修复 key 覆盖与样本数不等 stack 问题);
      (b) 固定随机种子 (不依赖 Python hash)。

用法: python nossdav_drat_paired.py [--boot 2000] [--datasets ...]
输出: E7_DRAT/drat_paired_{ds}.csv + drat_paired_macroavg.csv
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
    per_ds_rows = ["dataset,method,scope,pair,diff_mean_pct,ci_lo,ci_hi"]
    # 逐数据集逐策略逐 run 逐 cell 的逐图差值: {key: (n_images,) array}
    macro_diffs = {}                                  # key = (method, scope, pair) → {ds: (n,)}
    macro_ds_order = {}                               # key → [ds 列表]

    for ds in a.datasets:
        prep = prepare(ds, None)
        n = prep["n"]
        truth, src, runs, b = prep["truth"], prep["src"], prep["runs"], prep["b"]
        arange_n = np.arange(n)
        cells_all = [(bw, net, dl) for bw in BWS for net in NETS for dl in DLS]
        con_mask = np.array([c[0] in CONST_BW for c in cells_all])

        for method in ("DuPo", "DDO"):
            jruns = [j for j, r in enumerate(runs) if src[r]["method"] == method]
            tags = ["DRAT", "q75", "budget"]
            eff = np.empty((len(tags), len(jruns), len(cells_all), n))
            for ji, j in enumerate(jruns):
                for ci, (bw, net, dl) in enumerate(cells_all):
                    cells = policy_cells(prep, j, bw, net, dl)
                    for ti, tag in enumerate(tags):
                        sel, cost_base, _ = cells[tag]
                        size = b[arange_n, sel]
                        base_sel = cost_base[sel] if np.ndim(cost_base) else cost_base
                        latency = base_sel + size * .008 / bw
                        hit = truth[j, arange_n, sel].astype(bool)
                        eff[ti, ji, ci] = (hit & (latency <= dl)).astype(np.float64) * 100.0

            for scope, mask in (("ALL", np.ones(len(cells_all), dtype=bool)),
                                ("CONSTRAINED", con_mask)):
                c_idx = np.nonzero(mask)[0]
                pooled = {ti: eff[ti][:, c_idx, :].mean(axis=(0, 1)) for ti in range(len(tags))}
                for pair_label, diff_img in (
                    ("DRAT-vs-q75", pooled[0] - pooled[1]),
                    ("DRAT-vs-budget", pooled[0] - pooled[2]),
                ):
                    idx = rng.integers(0, n, size=(a.boot, n))
                    boot = diff_img[idx].mean(axis=1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    per_ds_rows.append(f"{ds},{method},{scope},{pair_label},"
                                       f"{diff_img.mean():.2f},{lo:.2f},{hi:.2f}")
                    key = (method, scope, pair_label)
                    macro_diffs.setdefault(key, {})[ds] = diff_img
                    macro_ds_order.setdefault(key, []).append(ds)
                    print(f"[paired] {ds}/{method}/{scope} {pair_label}: "
                          f"{diff_img.mean():+.2f} [{lo:+.2f},{hi:+.2f}]", flush=True)
        del prep

    # ---- 四数据集等权 MacroAvg (GPT 外审 v1.3): 每数据集独立 bootstrap B 次 → 按轮次等权平均 ----
    macro_rows = ["method,scope,pair,diff_mean_pct,ci_lo,ci_hi,n_datasets"]
    for key in sorted(macro_diffs.keys()):
        method, scope, pair_label = key
        ds_list = macro_ds_order[key]
        n_ds = len(ds_list)
        # 每数据集独立 bootstrap: 对逐图差值重采样 B 次
        boots = []
        for ds in ds_list:
            arr = macro_diffs[key][ds]                                   # (n_images_ds,)
            idx = rng.integers(0, len(arr), size=(a.boot, len(arr)))
            boots.append(arr[idx].mean(axis=1))                          # (B,)
        # 按轮次等权平均 → (B,)
        macro_mean = np.stack(boots).mean(axis=0)
        mean_pct = macro_mean.mean()
        lo, hi = np.percentile(macro_mean, [2.5, 97.5])
        macro_rows.append(f"{method},{scope},{pair_label},"
                          f"{mean_pct:.2f},{lo:.2f},{hi:.2f},{n_ds}")
        print(f"[macro] {method}/{scope} {pair_label}: "
              f"{mean_pct:+.2f} [{lo:+.2f},{hi:+.2f}] ({n_ds} 数据集)", flush=True)

    with open(ROOT / "drat_paired_bootstrap.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(per_ds_rows) + "\n")
    with open(ROOT / "drat_paired_macroavg.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(macro_rows) + "\n")
    print("[saved]", ROOT / "drat_paired_bootstrap.csv")
    print("[saved]", ROOT / "drat_paired_macroavg.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
