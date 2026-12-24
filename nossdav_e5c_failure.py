"""P2-E: S2 失效分析 (GPT 外审 §四; protocol.md v1.2)。

系统分解 S2 (源域验证集均值字节选配置) 在目标域的失效来源:
  A 体积估计偏差: 每配置 val(heldout) mean bytes vs target mean bytes (比率与延迟差)
  B 跨域精度偏差: val acc − target acc (逐配置, 方法平均)
  C 平均延迟 vs P95 尾部: S2 选中配置的 miss rate 与 p95 (来自 e5_results.csv)
  D 候选集稀疏: S2 选中配置与其更低成本邻点的字节间隔 (密集轴 Phase 2 后可复算)
  E 优化目标错位: S2 (优化 val acc) vs S4 (优化源域估计 eff) 的逐格 eff 差
另: S2 vs S1 逐格胜平负; S2 判不可行但实际存在有效配置 (Oracle eff>0) 的清单;
每格 gap-to-Oracle。

输入: E5_bandwidth_system/e5_results.csv + e5_s2_locks.json,
      conditions/{ds}_eval.json (val acc), conditions/predictions/*.npz (bytes)。
输出: E5_bandwidth_system/e5c_failure_analysis.md + e5c_cells.csv + e5c_bytebias_{ds}.csv

用法: python nossdav_e5c_failure.py
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from nossdav_common import DATASETS, METHOD_ORDER, JPEG_QUALITIES, OUT_DIR  # noqa: E402

E5 = os.path.join(OUT_DIR, "E5_bandwidth_system")
COND = os.path.join(OUT_DIR, "conditions")
PRED = os.path.join(COND, "predictions")
BYTE_CONDS = ["clean"] + [f"q{q}" for q in sorted(JPEG_QUALITIES)]


def main():
    if not os.path.exists(os.path.join(E5, "e5_results.csv")):
        print("[拒绝] 缺 e5_results.csv — 先运行 nossdav_e5_bandwidth.py")
        return 2
    rows = list(csv.DictReader(open(os.path.join(E5, "e5_results.csv"), encoding="utf-8")))
    locks = json.load(open(os.path.join(E5, "e5_s2_locks.json"), encoding="utf-8"))

    def get(ds, m, strat, bw, net, dl):
        for r in rows:
            if (r["dataset"] == ds and r["method"] == m and r["strategy"] == strat
                    and float(r["bw_mbps"]) == bw and float(r["net_ms"]) == net
                    and float(r["deadline_ms"]) == dl):
                return r
        return None

    val_acc, tgt_acc, val_kb, tgt_kb = {}, {}, {}, {}
    for ds in DATASETS:
        p = os.path.join(COND, f"{ds}_eval.json")
        if not os.path.exists(p):
            continue
        ej = json.load(open(p, encoding="utf-8"))
        hv, tt = ej["results"]["heldout_val"], ej["results"]["target_test"]
        for c in BYTE_CONDS:
            if c not in hv:
                continue
            z = np.load(os.path.join(PRED, f"{ds}_heldout_val_{c}.npz"))["bytes"]
            zt = np.load(os.path.join(PRED, f"{ds}_target_test_{c}.npz"))["bytes"]
            val_kb[(ds, c)] = float(z.mean())
            tgt_kb[(ds, c)] = float(zt.mean())
            for m in METHOD_ORDER:
                va = [hv[c][r]["acc"] for r in hv[c] if hv[c][r]["method"] == m]
                ta = [tt[c][r]["acc"] for r in tt[c] if tt[c][r]["method"] == m]
                val_acc[(ds, m, c)] = float(np.mean(va))
                tgt_acc[(ds, m, c)] = float(np.mean(ta))

    # ---- 逐格表: S2 vs S1 vs S4 vs Oracle + gap + 胜平负 ----
    cells = ["dataset,method,bw,net,deadline,s2_cond,s1_cond,s4_cond,oracle_cond,"
             "s2_eff,s1_eff,s4_eff,oracle_eff,gap_to_oracle,s2_vs_s1,p95_gt_deadline"]
    wtl = {"win": 0, "tie": 0, "loss": 0}
    infeasible_but_valid = []
    per_ds_wtl = {}
    for r in rows:
        if r["strategy"] != "S2":
            continue
        ds, m = r["dataset"], r["method"]
        bw, net, dl = float(r["bw_mbps"]), float(r["net_ms"]), float(r["deadline_ms"])
        s2 = r
        s1 = get(ds, m, "S1", bw, net, dl)
        s4 = get(ds, m, "S4", bw, net, dl)
        orc = get(ds, m, "Oracle", bw, net, dl)
        key = f"S2/{ds}/{m}/{bw:g}mbps/{net:g}ms/{dl:g}ms".replace(".0mbps", "mbps")
        s2_cond = locks.get(key.replace(f"/{bw:g}mbps", f"/{bw:g}mbps"), s2["cond"])
        s2_eff = float(s2["eff_acc"]) if s2["eff_acc"] != "NA" else np.nan
        s1_eff = float(s1["eff_acc"]) if s1 and s1["eff_acc"] != "NA" else np.nan
        s4_eff = float(s4["eff_acc"]) if s4 and s4["eff_acc"] != "NA" else np.nan
        o_eff = float(orc["eff_acc"]) if orc and orc["eff_acc"] != "NA" else np.nan
        gap = o_eff - s2_eff if not (np.isnan(s2_eff) or np.isnan(o_eff)) else np.nan
        vs1 = "NA"
        if not (np.isnan(s2_eff) or np.isnan(s1_eff)):
            vs1 = "win" if s2_eff > s1_eff + 1e-9 else ("loss" if s2_eff < s1_eff - 1e-9 else "tie")
            if np.isfinite(s2_eff) and np.isfinite(s1_eff):
                k = "win" if s2_eff > s1_eff + 1e-9 else ("loss" if s2_eff < s1_eff - 1e-9 else "tie")
                wtl[k] += 1
                per_ds_wtl.setdefault(ds, {"win": 0, "tie": 0, "loss": 0})
                per_ds_wtl[ds][k] += 1
        s2_infeas = s2["cond"] == "infeasible"
        if s2_infeas and np.isfinite(o_eff) and o_eff > 0:
            infeasible_but_valid.append(f"{ds}/{m}/{bw:g}Mbps/net{net:g}ms/{dl:g}ms: S2不可行, "
                                        f"但 Oracle({orc['cond']}) 有效成功率 {o_eff:.2f}%")
        p95 = float(s2["lat_p95_ms"]) if s2["lat_p95_ms"] != "NA" else np.nan
        lat_mean = float(s2["lat_mean_ms"]) if s2["lat_mean_ms"] != "NA" else np.nan
        tail = 1 if (np.isfinite(p95) and p95 > dl and np.isfinite(lat_mean) and lat_mean <= dl) else 0
        cells.append(f"{ds},{m},{bw:g},{net:g},{dl:g},{s2['cond']},{s1['cond'] if s1 else 'NA'},"
                     f"{s4['cond'] if s4 else 'NA'},{orc['cond'] if orc else 'NA'},"
                     f"{s2_eff:.2f},{s1_eff:.2f},{s4_eff:.2f},{o_eff:.2f},{gap:.2f},{vs1},{tail}")
    with open(os.path.join(E5, "e5c_cells.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(cells) + "\n")

    # ---- A/B 分解表 ----
    md = ["# P2-E S2 失效分析 (protocol.md v1.2)", "",
          "## S2 算法复述", "",
          "对每个 (带宽, deadline): 在候选配置 (clean + q*) 上, 用源域 heldout_val 的",
          "**平均字节**估时 (enc + 8·KB_val/bw + net + 固定计算), 估时 ≤ deadline 的配置里",
          "取源域验证 acc 最高者, 锁定后用于目标域。优化的是 val acc, 约束用的是 val 平均",
          "字节 —— 与最终指标 (目标域有效成功率) 之间隔着 A-E 五类偏差。", ""]
    md += ["## S2 vs S1 逐格胜负 (有效成功率)", "",
           "计数口径: 每个单元格 = 方法 × (带宽, 网络时延, deadline); 平局 = 有效成功率舍入到 "
           "0.01pp 后相等 (逐 seed 未舍入配对比较见 predictions npz)。", ""]
    for ds, w in per_ds_wtl.items():
        md.append(f"- {ds}: 胜 {w['win']} / 平 {w['tie']} / 负 {w['loss']}")
    md.append(f"- 合计: 胜 {wtl['win']} / 平 {wtl['tie']} / 负 {wtl['loss']}")
    md += ["", "## A 体积估计偏差 (val mean bytes ÷ target mean bytes)", "",
           "| 数据集 | 配置 | val KB | target KB | 比率 | 1Mbps 下估时偏差 ms |", "|---|---|---|---|---|---|"]
    for ds in DATASETS:
        for c in BYTE_CONDS:
            if (ds, c) not in val_kb:
                continue
            ratio = val_kb[(ds, c)] / tgt_kb[(ds, c)]
            # val_kb/tgt_kb 存的是字节均值; 1Mbps 延迟偏差 = 8·Δbytes/1e6·1000 ms (审查 critical: 不再 ×1024)
            lat_bias = 8.0 * (val_kb[(ds, c)] - tgt_kb[(ds, c)]) / 1e6 * 1000
            md.append(f"| {ds} | {c} | {val_kb[(ds, c)]/1024:.2f} | {tgt_kb[(ds, c)]/1024:.2f} "
                      f"| {ratio:.2f}× | {lat_bias:+.1f} |")
    md += ["", "## B 跨域精度偏差 (val acc − target acc, 方法平均, pp)", "",
           "| 数据集 | 配置 | 平均偏差 |", "|---|---|---|"]
    for ds in DATASETS:
        for c in BYTE_CONDS:
            ds_ = [val_acc[(ds, m, c)] - tgt_acc[(ds, m, c)] for m in METHOD_ORDER
                   if (ds, m, c) in val_acc]
            if ds_:
                md.append(f"| {ds} | {c} | {np.mean(ds_):+.2f} |")
    md += ["", "## C 平均延迟 vs P95 尾部", "",
           f"S2 选中配置上 mean latency ≤ deadline 但 P95 > deadline 的格数: "
           f"{sum(1 for x in cells[1:] if x.split(',')[-1] == '1')} "
           "(明细见 e5c_cells.csv 末列 p95_gt_deadline)。", ""]
    md += ["## E 优化目标错位 (S4 − S2 的逐格 eff 差, S4 对齐目标仍只用品源域信息)", "",
           "见 e5c_cells.csv 的 s4_eff − s2_eff; 正值 = 对齐目标后可挽回的损失。", ""]
    if infeasible_but_valid:
        md += ["## S2 判不可行但实际存在有效配置", ""] + [f"- {x}" for x in infeasible_but_valid] + [""]
    md += ["## D 候选集稀疏", "",
           "Phase 1 候选集 = clean + 9 质量档, 相邻档字节间隔见 e4_rate_accuracy 表;",
           "P2-B 密集轴 (q∈5..95 全网格) 与联合配置完成后, 将其纳入 nossdav_e5_bandwidth.py",
           "的候选集重跑本分析, 可量化稀疏性对 S2 的影响。", ""]
    with open(os.path.join(E5, "e5c_failure_analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[e5c] 完成: S2 胜/平/负 = {wtl['win']}/{wtl['tie']}/{wtl['loss']}, "
          f"S2 不可行但实际有效 {len(infeasible_but_valid)} 格")
    return 0


if __name__ == "__main__":
    sys.exit(main())
