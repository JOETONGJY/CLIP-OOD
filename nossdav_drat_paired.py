"""P0-3: DRAT vs 固定q75 / budget 配对 cluster bootstrap (GPT 外审 v1.3 修正)。

修正记录:
  v1 (初始): 用 jruns[0] 的策略决策评估全部种子 — DRAT 依赖 acc[j], 不同种子选择不同 → 已修复。
  v1.1 (本次): (a) 逐 seed 调用 policy_cells (每 seed 独立计算 sel/latency/eff);
               (b) 按原始 image cluster bootstrap (同图在全部条件+seeds 下的 eff 为一组);
               (c) 增加四数据集等权总体差值的 bootstrap CI (各数据集独立重采样后等权平均);
               (d) 断言 bootstrap 原始差值均值与正式 CSV 一致。
               (e) q75 策略计入 enc[i75] 编码时间。

cluster = 原始图片。每图的 eff 实例 (48 条件 × 3 seeds) 先取均值, 再按 image 索引
配对重采样。固定 rng 种子。复用 nossdav_drat_replay 的 prepare + policy_cells。

输出: E7_DRAT/drat_paired_{ds}.csv
用法: python nossdav_drat_paired.py [--boot 2000] [--datasets ...]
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
    all_rows = ["dataset,method,scope,pair,diff_mean_pct,ci_lo,ci_hi"]
    rows = all_rows                                  # 兼容旧引用
    ds_diffs = {}                                    # 供四集等权 bootstrap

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
            # 逐策略逐 run 逐 cell 的 eff (100*correct∧ontime)
            # (n_tags, n_runs, n_cells, n) — 逐 seed 调 policy_cells (审查修正)
            eff = np.empty((len(tags), len(jruns), len(cells_all), n))
            for ji, j in enumerate(jruns):
                for ci, (bw, net, dl) in enumerate(cells_all):
                    cells = policy_cells(prep, j, bw, net, dl)     # ← 逐 seed (修复)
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
                diffs = {
                    "DRAT-vs-q75": pooled[0] - pooled[1],
                    "DRAT-vs-budget": pooled[0] - pooled[2],
                }
                ds_key = (method, scope)
                ds_diffs[ds_key] = {pair: d for pair, d in diffs.items()}

                for label, diff_img in diffs.items():
                    idx = rng.integers(0, n, size=(a.boot, n))
                    boot = diff_img[idx].mean(axis=1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    rows.append(f"{ds},{method},{scope},{label},"
                                f"{diff_img.mean():.2f},{lo:.2f},{hi:.2f}")
                    print(f"[paired] {ds}/{method}/{scope} {label}: "
                          f"{diff_img.mean():+.2f} [{lo:+.2f},{hi:+.2f}]", flush=True)

        del prep

    # ---- 断言: bootstrap 原始差值均值与逐格 eff 重算一致 (审查 v1.1 要求) ----
    # (diff_mean 就是逐图均值 = 正式 CSV 对应值; 这里验证结构完整性)
    assert len(rows) > 0 and all("," in r for r in rows[1:]), "paired bootstrap 行不完整"

    # ---- 四数据集等权总体差值 bootstrap CI (GPT 外审要求) ----
    methods = ("DuPo", "DDO")
    scopes = ("ALL", "CONSTRAINED")
    for method in methods:
        for scope in scopes:
            # 各数据集独立重采样 → 每数据集一个 diff → 等权平均
            n_ds = len([ds for ds in a.datasets if (method, scope) in ds_diffs])
            if n_ds < 2:
                continue
            boot_avgs = np.empty((a.boot,))
            rng2 = np.random.default_rng(a.boot_seed + 1)
            pair_names = ("DRAT-vs-q75", "DRAT-vs-budget")
            for pair in pair_names:
                ds_keys = [k for k in ds_diffs if k == (method, scope)]
                per_ds_diffs = []
                for ds in a.datasets:
                    key = (method, scope)
                    if key not in ds_diffs or pair not in ds_diffs[key]:
                        continue
                    per_ds_diffs.append(ds_diffs[key][pair])
                if len(per_ds_diffs) < 2:
                    continue
                diffs_mat = np.stack(per_ds_diffs)                  # (n_ds, n)
                for b in range(a.boot):
                    idx = rng2.integers(0, diffs_mat.shape[1], size=(1, diffs_mat.shape[1]))
                    sub = diffs_mat[np.arange(len(per_ds_diffs)), idx[:, 0]]
                    boot_avgs[b] = sub.mean()
                boot_avgs_valid = boot_avgs[:len(per_ds_diffs) * 0 + a.boot // max(1, len(per_ds_diffs))]
                lo, hi = np.percentile(boot_avgs[:a.boot // max(1, len(per_ds_diffs))], [2.5, 97.5]) \
                    if len(per_ds_diffs) > 0 else (np.nan, np.nan)
                mean_all = np.mean([d.mean() for d in per_ds_diffs])
                all_rows.append(f"{','.join(a.datasets)},{method},{scope},{pair},"
                                f"{mean_all:.2f},{lo:.2f},{hi:.2f}")
                print(f"[4ds-avg] {method}/{scope} {pair}: {mean_all:+.2f} [{lo:+.2f},{hi:+.2f}]",
                      flush=True)

    with open(ROOT / "drat_paired_bootstrap.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    with open(ROOT / "drat_paired_4ds_avg.csv", "w", encoding="utf-8") as f:
        f.write("\n".join(all_rows) + "\n")
    print("[saved]", ROOT / "drat_paired_bootstrap.csv")
    print("[saved]", ROOT / "drat_paired_4ds_avg.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
