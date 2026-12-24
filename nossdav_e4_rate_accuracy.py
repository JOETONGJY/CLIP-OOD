"""E4: 传输成本-准确率权衡 (Phase 1: E1 的 quality 轴, 含 clean 共 10 个实测配置)。

分析一 Rate-Accuracy: 横轴 = 平均传输 KB (方法无关, 同一编码), 纵轴 = 各方法 3-seed 均值 acc。
分析二 带宽节省: 目标 acc = CE-Only clean − {1,2,3,5,10}pp, 所有方法同一绝对目标;
       Saving = (B_base − B_m)/B_base; 未达标 = N/A; 实测离散点优先, 插值单独标注。
分析三 Pareto 前沿 (事后上限参考)。

输出: experiment_results/NOSSDAV2027/E4_rate_accuracy/
      e4_rate_accuracy_{ds}.md  e4_savings_{ds}.csv  e4_pareto_{ds}.csv

用法: python nossdav_e4_rate_accuracy.py [--datasets PACS CUB]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from nossdav_common import DATASETS, METHOD_ORDER, JPEG_QUALITIES, OUT_DIR  # noqa: E402

TAB = os.path.join(OUT_DIR, "tables")
OUT = os.path.join(OUT_DIR, "E4_rate_accuracy")
DELTAS = [1, 2, 3, 5, 10]


def min_kb_solutions(kbs, accs, target):
    """kbs/accs 按 KB 升序 (q10 → clean)。返回 (measured_kb, interp_kb, feasible)。
    measured = 最低实测达标配置; interp = 实测解与其更低成本邻点间的线性穿越 (更便宜的下界估计,
    单独标注); 无实测达标点则 feasible=False。"""
    order = np.argsort(kbs)
    kbs, accs = np.asarray(kbs, dtype=float)[order], np.asarray(accs, dtype=float)[order]
    hit = np.nonzero(accs >= target)[0]
    if hit.size == 0:
        return None, None, False
    i = int(hit[0])
    interp = None
    if i > 0 and accs[i] > accs[i - 1]:
        t = (target - accs[i - 1]) / (accs[i] - accs[i - 1])
        interp = float(kbs[i - 1] + t * (kbs[i] - kbs[i - 1]))
    return float(kbs[i]), interp, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    conds = ["clean"] + [f"q{q}" for q in JPEG_QUALITIES]

    for ds in a.datasets:
        p = os.path.join(TAB, f"{ds}_e1_summary.json")
        if not os.path.exists(p):
            print(f"[skip] {p} 不存在")
            continue
        s = json.load(open(p, encoding="utf-8"))
        kb = {c: s["bytes"][c]["mean_kb"] for c in conds}
        acc = s["acc"]

        # ---- 分析一: Rate-Accuracy 主表 ----
        L = [f"# E4 Rate-Accuracy — {ds} (目标域, 3 seeds 均值; 平均传输 KB 为方法无关量)", "",
             "| cond | mean KB | " + " | ".join(METHOD_ORDER) + " |",
             "|---|---|" + "---|" * len(METHOD_ORDER)]
        for c in conds:
            L.append(f"| {c} | {kb[c]:.2f} | " + " | ".join(f"{acc[m][c]:.2f}" for m in METHOD_ORDER) + " |")
        L += ["", "注: 每图字节数逐图记录 (median/p95 见 tables json); 各方法共享同一编码与特征,", "",
              "准确率差异只来自分类头。曲线图见 figures/。"]
        with open(os.path.join(OUT, f"e4_rate_accuracy_{ds}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")

        # ---- 分析二: 相同目标准确率下的最低传输成本与带宽节省 ----
        base_ce = acc["CE-Only"]["clean"]
        rows = ["target_pp,method,target_acc,B_min_kb,B_interp_kb,saving_vs_ce_pct,saving_vs_ddo_pct"]
        md = [f"# E4 带宽节省 — {ds} (目标准确率 = CE-Only clean − Δ; 全方法同一绝对目标)", "",
              "B_min = 达到目标准确率的最低平均传输量 (实测离散配置); B_interp = 实测解与其更低成本",
              "邻点间的线性穿越估计 (下界参考, 单独标注, 不进 Saving 计算);",
              "Saving = (B_base − B_m)/B_base (基于实测 B_min); N/A = 无法达到该目标。", "",
              "| Δ(pp) | 目标acc | Method | B_min KB | B_interp | Saving vs CE | Saving vs DDO |",
              "|---|---|---|---|---|---|---|"]
        for d in DELTAS:
            target = base_ce - d
            sols = {}
            for m in METHOD_ORDER:
                sols[m] = min_kb_solutions([kb[c] for c in conds], [acc[m][c] for c in conds], target)
            b_ce = sols["CE-Only"][0]
            b_ddo = sols["DDO"][0]
            for m in METHOD_ORDER:
                b, b_int, feas = sols[m]
                if not feas:
                    rows.append(f"{d},{m},{target:.2f},NA,NA,NA,NA")
                    md.append(f"| {d} | {target:.2f} | {m} | N/A | — | N/A | N/A |")
                    continue
                sv_ce = (100.0 * (b_ce - b) / b_ce) if b_ce is not None else None
                sv_ddo = (100.0 * (b_ddo - b) / b_ddo) if b_ddo is not None else None
                rows.append(f"{d},{m},{target:.2f},{b:.2f},"
                            f"{'NA' if b_int is None else f'{b_int:.2f}'},"
                            f"{'NA' if sv_ce is None else f'{sv_ce:.1f}'},"
                            f"{'NA' if sv_ddo is None else f'{sv_ddo:.1f}'}")
                md.append(f"| {d} | {target:.2f} | {m} | {b:.2f} | "
                          f"{'—' if b_int is None else f'{b_int:.2f}'} | "
                          f"{'N/A' if sv_ce is None else f'{sv_ce:+.1f}%'} | "
                          f"{'N/A' if sv_ddo is None else f'{sv_ddo:+.1f}%'} |")
        with open(os.path.join(OUT, f"e4_savings_{ds}.csv"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")
        with open(os.path.join(OUT, f"e4_savings_{ds}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")

        # ---- 分析三: Pareto 前沿 (事后上限) ----
        prows = ["method,cond,mean_kb,acc,dominated_by"]
        for m in METHOD_ORDER:
            pts = [(c, kb[c], acc[m][c]) for c in conds]
            front = []
            for c, k, v in pts:
                dominated = [c2 for c2, k2, v2 in pts if c2 != c and k2 <= k and v2 >= v
                             and (k2 < k or v2 > v)]
                if not dominated:
                    front.append((c, k, v))
                    prows.append(f"{m},{c},{k:.2f},{v:.2f},")
                else:
                    prows.append(f"{m},{c},{k:.2f},{v:.2f},{dominated[0]}")
        with open(os.path.join(OUT, f"e4_pareto_{ds}.csv"), "w", encoding="utf-8") as f:
            f.write("\n".join(prows) + "\n")
        print(f"[e4] {ds} 完成 (CE clean 基线 {base_ce:.2f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
