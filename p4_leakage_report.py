"""B7 泄漏审计汇总 (v2): real/random × r=0/r=16 的 2×2 对照 + 随机字典多种子 (GPT P2)。

判读 (预注册式):
  - D−C (random 增益): 随机字典下 P4 是否仍带来增益 —— 随机投影本身判别力 vs 校准的额外贡献;
  - B−A (real 增益): 真实概念下的 P4 增益; (B−A)−(D−C) = P4 增益的"语义特异性";
  - C−ddo_F3: 同环境重跑锚点核对; random 各 cs 的极差 = 单次采样偶然性。
产物: experiment_results/P4-Leakage/p4_leakage_2x2.{json,md}
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from run_status import load_result  # noqa: E402

DATASETS = ("CUB", "AWA2", "LADA")
SEEDS = (1, 2, 3)
CELLS = {  # 2×2 主格 (cs0)
    "A_real_r16": "leakReal_cal16", "B_random_r16": "leakRnd_cal16",
    "C_real_r0": "leakReal_r0", "D_random_r0": "leakRnd_r0"}
RANDOM_MULTI = {"B_random_r16": ["leakRndS1_cal16", "leakRndS2_cal16"],
                "D_random_r0": ["leakRndS1_r0", "leakRndS2_r0"]}
F3 = {"CUB": {"ddo": 56.67, "ddo_cal16": 60.26},
      "AWA2": {"ddo": 85.32, "ddo_cal16": 83.79},
      "LADA": {"ddo": 80.64, "ddo_cal16": 79.83}}


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def main():
    out_dir = os.path.join("experiment_results", "P4-Leakage")
    os.makedirs(out_dir, exist_ok=True)
    data, missing = {}, []
    for ds in DATASETS:
        data[ds] = {}
        for cell, tag in CELLS.items():
            vals = []
            for seed in SEEDS:
                r = load_result(os.path.join("logs", "results", f"{ds}_{tag}_seed{seed}.json"))
                v = r.get("sel_target_acc") if r else None
                vals.append(round(float(v), 2) if v is not None else None)
            data[ds][cell] = {"per_seed": vals, "mean": mean(vals), "tag": tag}
            if any(v is None for v in vals):
                missing.append(f"{ds}/{tag}")
            multi = []
            for t2 in RANDOM_MULTI.get(cell, []):
                mv = []
                for seed in SEEDS:
                    r = load_result(os.path.join("logs", "results", f"{ds}_{t2}_seed{seed}.json"))
                    v = r.get("sel_target_acc") if r else None
                    mv.append(round(float(v), 2) if v is not None else None)
                multi.append({"tag": t2, "per_seed": mv, "mean": mean(mv)})
                if any(v is None for v in mv):
                    missing.append(f"{ds}/{t2}")
            if multi:
                data[ds][cell]["multi_seed"] = multi

    lines = ["# B7 v2 泄漏审计 2×2 (real/random × r=0/r=16, sel_target_acc, final 协议)", ""]
    verdict = {}
    for ds in DATASETS:
        d = data[ds]
        lines.append(f"## {ds} (F3 锚点 ddo {F3[ds]['ddo']} / ddo_cal16 {F3[ds]['ddo_cal16']})")
        lines.append("")
        lines.append("| 格 | tag | mean | per_seed |")
        lines.append("|---|---|---|---|")
        for cell in CELLS:
            c = d[cell]
            lines.append(f"| {cell} | {c['tag']} | {c['mean']} | {c['per_seed']} |")
            for m in c.get("multi_seed", []):
                lines.append(f"| {cell}·{m['tag']} | {m['tag']} | {m['mean']} | {m['per_seed']} |")
        lines.append("")
        if all(d[c]["mean"] is not None for c in CELLS):
            a, b, c_, dd = (d["A_real_r16"]["mean"], d["B_random_r16"]["mean"],
                            d["C_real_r0"]["mean"], d["D_random_r0"]["mean"])
            # 2×2 正确读法 (v1 脚本把 B−A 误标为"P4 增益 real", 已修正):
            #   P4 增益 (real)   = A − C   真实概念下校准的贡献
            #   P4 增益 (random) = B − D   随机概念下校准的贡献
            #   语义特异性        = (A−C) − (B−D)  校准增益偏向真实语义的程度 (>0 放大语义)
            #   r0 语义可分性     = C − D   冻结字典下真实概念相对随机投影的精度优势 (泄漏对照主读数)
            #   r16 语义可分性    = A − B
            gain_real, gain_rand = round(a - c_, 2), round(b - dd, 2)
            spec = round(gain_real - gain_rand, 2)
            sep_r0, sep_r16 = round(c_ - dd, 2), round(a - b, 2)
            verdict[ds] = {"P4_gain_real": gain_real, "P4_gain_random": gain_rand,
                           "semantic_specificity": spec,
                           "real_minus_random_at_r0": sep_r0,
                           "real_minus_random_at_r16": sep_r16}
            lines.append(f"- P4 增益 real (A−C): {gain_real:+.2f} | P4 增益 random (B−D): {gain_rand:+.2f} "
                         f"| 语义特异性: {spec:+.2f}")
            lines.append(f"- 语义可分性 r=0 (C−D): {sep_r0:+.2f} | r=16 (A−B): {sep_r16:+.2f}")
        lines.append("")

    out = {"created": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
           "per_dataset": data, "verdict": verdict, "missing": missing}
    with open(os.path.join(out_dir, "p4_leakage_2x2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "p4_leakage_2x2.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    if missing:
        print(f"\n缺 run: {', '.join(missing)}")
    print(f"[saved] {out_dir}/p4_leakage_2x2.{{json,md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
