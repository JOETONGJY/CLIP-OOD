"""B4/B5 消融汇总 (2026-11-30): 五臂 × {CUB, AWA2, LADA} × 3 seeds 的 sel_target_acc 与臂间配对差。

判据 (GPT Phase 1, 预注册式): 相对臂 A (shared = 现状, 即复刻 F3 spda_cal16), 若 B/C/D 任一臂使
AWA2/LADA 的 P4 转负明显止跌 (向严格 DG ddo 基线 AWA2 85.32 / LADA 80.64 回升), 则支持
"双头共享 E′ 的原始分支梯度是 P4 退化的结构诱因之一"; 若各臂与 A 逐 seed 配对差在噪声内,
则梯度污染假设不成立, AWA2/LADA 退化须另找机制 (同时检验 B5 投影对照是否有系统差异)。
F3 锚点 (§2f, 严格 DG): CUB ddo 56.67 / ddo_cal16 60.26 / spda_cal16 60.74;
AWA2 85.32 / 83.79 / 83.74; LADA 80.64 / 79.83 / 79.86。
产物: experiment_results/P4-GradArms/p4_grad_arms.{json,md}
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from run_status import load_result  # noqa: E402

ARMS = [("A shared (现状)", "spdaGsh_cal16"),
        ("B detach", "spdaGde_cal16"),
        ("C frozen", "spdaGfr_cal16"),
        ("D no_ori", "spdaGno_cal16"),
        ("A+suppressed (B5)", "spdaGsup_cal16")]
DATASETS = ("CUB", "AWA2", "LADA")
SEEDS = (1, 2, 3)
F3_ANCHOR = {  # §2f 严格 DG 锚点 (ddo / ddo_cal16 / spda_cal16)
    "CUB": (56.67, 60.26, 60.74), "AWA2": (85.32, 83.79, 83.74), "LADA": (80.64, 79.83, 79.86)}


def main():
    out_dir = os.path.join("experiment_results", "P4-GradArms")
    os.makedirs(out_dir, exist_ok=True)
    data = {}
    missing = []
    for ds in DATASETS:
        data[ds] = {}
        for label, tag in ARMS:
            vals = []
            for seed in SEEDS:
                r = load_result(os.path.join("logs", "results", f"{ds}_{tag}_seed{seed}.json"))
                if r is None:
                    vals.append(None)
                else:
                    v = r.get("sel_target_acc")
                    v = v if v is not None else r.get("target_acc")
                    vals.append(round(float(v), 2) if v is not None else None)
            data[ds][label] = vals
            if any(v is None for v in vals):
                missing.append(f"{ds}/{tag}")

    lines = ["# B4 梯度隔离四臂 + B5 投影对照 · 汇总 (sel_target_acc, 严格 final 协议)", ""]
    verdicts = {}
    for ds in DATASETS:
        lines.append(f"## {ds}  (F3 锚点: ddo {F3_ANCHOR[ds][0]} / ddo_cal16 {F3_ANCHOR[ds][1]} / spda_cal16 {F3_ANCHOR[ds][2]})")
        lines.append("")
        lines.append("| 臂 | seed1 | seed2 | seed3 | mean±std | 配对差 vs 臂A (逐seed) |")
        lines.append("|---|---|---|---|---|---|")
        base = data[ds][ARMS[0][0]]
        for label, _tag in ARMS:
            vals = data[ds][label]
            if all(v is not None for v in vals) and all(v is not None for v in base):
                mean = sum(vals) / 3
                std = (sum((v - mean) ** 2 for v in vals) / 3) ** 0.5
                diffs = [round(v - b, 2) for v, b in zip(vals, base)]
                diff_s = " / ".join(f"{d:+.2f}" for d in diffs)
                lines.append(f"| {label} | " + " | ".join(f"{v:.2f}" for v in vals)
                             + f" | {mean:.2f}±{std:.2f} | {diff_s} |")
            else:
                lines.append(f"| {label} | " + " | ".join(str(v) for v in vals) + " | (缺 run) | |")
        lines.append("")
        # 判据: B/C/D 相对 A 的平均配对差 (回升为正)
        for label, _tag in ARMS[1:3 + 1]:
            vals, base = data[ds][label], base
            if all(v is not None for v in vals + base):
                md = sum(v - b for v, b in zip(vals, base)) / 3
                verdicts[f"{ds}/{label}"] = round(md, 2)
        if all(v is not None for v in data[ds][ARMS[4][0]] + base):
            verdicts[f"{ds}/{ARMS[4][0]}"] = round(sum(v - b for v, b in zip(data[ds][ARMS[4][0]], base)) / 3, 2)

    lines.append("## 判据读数 (平均配对差 vs 臂A, 正 = 相对现状回升)")
    lines.append("")
    for k, v in verdicts.items():
        lines.append(f"- {k}: {v:+.2f}")
    if missing:
        lines.append("")
        lines.append(f"缺 run: {', '.join(missing)} (先跑 run_p4_grad_arms.py)")

    out = {"created": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
           "per_dataset": data, "paired_diff_vs_A": verdicts, "missing": missing}
    with open(os.path.join(out_dir, "p4_grad_arms.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    report = "\n".join(lines)
    with open(os.path.join(out_dir, "p4_grad_arms.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"\n[saved] {out_dir}/p4_grad_arms.{{json,md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
