"""B7 泄漏审计汇总 (v3, 外审 8b33065 收敛版): real/random × r=0/r=16 的 2×2 + 全部随机字典种子。

单元格定义 (A=real r16, B=random r16, C=real r0, D=random r0):
  - P4 增益 (real) = A − C; P4 增益 (random) = B − D;
  - 语义特异性 S = (A − C) − (B − D) (>0 = 校准增益偏向真实语义);
  - 语义可分性: r0 = C − D (冻结字典, 泄漏对照主读数), r16 = A − B。
外审要求:
  - 正式汇总使用全部随机字典种子 (cs0/1/2): 逐 cs 的 S + 三字典平均 + 逐 (字典种子×训练种子)
    配对方向计数 (9 配对复用真实臂, 非独立统计样本, 仅作方向一致性描述);
  - 缺 run / seed 不全时该格标记 incomplete, 不静默用部分 seed 求均值;
  - 聚合 json 保留各臂字典身份 (dict/seed/K/sha256, 取自结果 json 的 concept_dict_info)。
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
CS = (0, 1, 2)
ARMS = {  # cell -> (tag for cs0, cal_rank, concept_dict)
    "A_real_r16": ("leakReal_cal16", 16, "real"),
    "B_random_r16": ("leakRnd_cal16", 16, "random"),
    "C_real_r0": ("leakReal_r0", 0, "real"),
    "D_random_r0": ("leakRnd_r0", 0, "random"),
}
RANDOM_CS_TAGS = {  # cell -> {cs: tag} (cs0 用 ARMS 主 tag)
    "B_random_r16": {0: "leakRnd_cal16", 1: "leakRndS1_cal16", 2: "leakRndS2_cal16"},
    "D_random_r0": {0: "leakRnd_r0", 1: "leakRndS1_r0", 2: "leakRndS2_r0"},
}
F3 = {"CUB": {"ddo": 56.67, "ddo_cal16": 60.26},
      "AWA2": {"ddo": 85.32, "ddo_cal16": 83.79},
      "LADA": {"ddo": 80.64, "ddo_cal16": 79.83}}


def load_cell(ds, cell):
    """返回 {seed: acc} 与完整性; random 格按 cs 分组。"""
    out, complete = {}, True
    if cell in RANDOM_CS_TAGS:
        per_cs = {}
        for cs, tag in RANDOM_CS_TAGS[cell].items():
            vals = {}
            for seed in SEEDS:
                r = load_result(os.path.join("logs", "results", f"{ds}_{tag}_seed{seed}.json"))
                if r is None or r.get("sel_target_acc") is None:
                    complete = False
                    vals[seed] = None
                else:
                    vals[seed] = round(float(r["sel_target_acc"]), 2)
            per_cs[cs] = vals
        out = {"per_cs": per_cs, "complete": complete}
    else:
        tag = ARMS[cell][0]
        vals = {}
        for seed in SEEDS:
            r = load_result(os.path.join("logs", "results", f"{ds}_{tag}_seed{seed}.json"))
            if r is None or r.get("sel_target_acc") is None:
                complete = False
                vals[seed] = None
            else:
                vals[seed] = round(float(r["sel_target_acc"]), 2)
        out = {"per_seed": vals, "complete": complete}
    return out


def m(vals):
    v = [x for x in vals if x is not None]
    return round(sum(v) / len(v), 2) if v else None


def dict_info(ds, tag):
    r = load_result(os.path.join("logs", "results", f"{ds}_{tag}_seed1.json"))
    return (r or {}).get("concept_dict_info")


def main():
    out_dir = os.path.join("experiment_results", "P4-Leakage")
    os.makedirs(out_dir, exist_ok=True)
    data, missing = {}, []
    for ds in DATASETS:
        rec = {"cells": {}}
        for cell in ARMS:
            c = load_cell(ds, cell)
            c["tag"] = ARMS[cell][0]
            flat = (list(c["per_seed"].values()) if "per_seed" in c
                    else [v for cs_v in c["per_cs"].values() for v in cs_v.values()])
            c["n_seeds"] = sum(1 for v in flat if v is not None)
            c["mean"] = m(flat) if c["complete"] else None
            if not c["complete"]:
                missing.append(f"{ds}/{cell}")
            rec["cells"][cell] = c
        rec["dict_info"] = {ARMS[cell][0]: dict_info(ds, ARMS[cell][0]) for cell in ARMS}

        # 判读 (仅四格完整时计算)
        c = rec["cells"]
        if all(c[cell]["complete"] for cell in ARMS):
            A = m(list(c["A_real_r16"]["per_seed"].values()))
            Cm = m(list(c["C_real_r0"]["per_seed"].values()))
            s_per_cs, pair_signs = {}, []
            for cell, other in (("B_random_r16", "D_random_r0"),):
                for cs in CS:
                    Bm = m(list(c[cell]["per_cs"][cs].values()))
                    Dm = m(list(c[other]["per_cs"][cs].values()))
                    s_per_cs[cs] = round(A - Cm - (Bm - Dm), 2)
                    for seed in SEEDS:   # 逐 (字典种子, 训练种子) 配对方向 (复用真实臂, 非独立样本)
                        pair = ((c["A_real_r16"]["per_seed"][seed] - c["C_real_r0"]["per_seed"][seed])
                                - (c[cell]["per_cs"][cs][seed] - c[other]["per_cs"][cs][seed]))
                        pair_signs.append(pair)
            multi = {f"cs{cs}": s for cs, s in s_per_cs.items()}
            multi["avg"] = round(sum(s_per_cs.values()) / len(s_per_cs), 2)
            pos = sum(1 for p in pair_signs if p > 0)
            rec["verdict"] = {
                "A": A, "B_cs_mean": {f"cs{cs}": m(list(c["B_random_r16"]["per_cs"][cs].values())) for cs in CS},
                "C": Cm, "D_cs_mean": {f"cs{cs}": m(list(c["D_random_r0"]["per_cs"][cs].values())) for cs in CS},
                "S_per_cs": multi,
                "S_paired_direction": f"{pos}/{len(pair_signs)} 正" if pos >= len(pair_signs) / 2
                                      else f"{pos}/{len(pair_signs)} 正",
                "sep_r0": round(Cm - m([v for cs in CS for v in c["D_random_r0"]["per_cs"][cs].values()]), 2),
                "sep_r16": round(A - m([v for cs in CS for v in c["B_random_r16"]["per_cs"][cs].values()]), 2),
            }
        data[ds] = rec

    lines = ["# B7 v3 泄漏审计 2×2 (real/random × r=0/r=16; 全部随机字典种子; final 协议)", "",
             "S = (A−C) − (B−D) 为校准的语义特异性; 语义可分性 r0=C−D / r16=A−B;",
             "逐 (字典种子×训练种子) 配对复用真实臂, 9 配对非独立统计样本, 仅作方向一致性描述。", ""]
    for ds in DATASETS:
        rec = data[ds]
        lines.append(f"## {ds} (F3 锚点 ddo {F3[ds]['ddo']} / ddo_cal16 {F3[ds]['ddo_cal16']})")
        lines.append("")
        for cell in ARMS:
            cc = rec["cells"][cell]
            if "per_seed" in cc:
                lines.append(f"- {cell} ({cc['tag']}): mean={cc['mean']} per_seed={cc['per_seed']}"
                             + ("" if cc["complete"] else "  [incomplete]"))
            else:
                for cs, vals in cc["per_cs"].items():
                    lines.append(f"- {cell} cs{cs} ({RANDOM_CS_TAGS[cell][cs]}): mean={m(list(vals.values()))} "
                                 f"per_seed={vals}" + ("" if cc["complete"] else "  [incomplete]"))
        v = rec.get("verdict")
        if v:
            lines.append(f"- **S 逐字典种子: {v['S_per_cs']} (方向 {v['S_paired_direction']})**")
            lines.append(f"- 语义可分性: r0 {v['sep_r0']:+} / r16 {v['sep_r16']:+}")
        lines.append("")

    out = {"created": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
           "per_dataset": data, "missing": missing}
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
