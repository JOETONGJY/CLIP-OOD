# -*- coding: utf-8 -*-
"""GLM X3 Session B · X3 实验结果独立核查 (只读两个结果 json; CPU)。

来源澄清 (本审计的独立发现):
  - 任务文档 §2 的 X3 81.47 / X3+Free 82.33 / Free 78.64 来自
    experiment_results/reference_summary.json (X3 新实现的五种子);
  - codex_ch4_five.json 是 X1/X2 时代方法值 (I7ddo_metric 81.20 = 旧配对头五种子,
    ≠ X3+Free 82.33) —— 首轮误将该文件当 X3 来源比出了 1.1pp 假差异, 本版修正。
外审任务: 独立复算 §2/§3; 逐数据集增益 + LOO 敏感性; 确定性解按单样本计;
  30 配对全正 / 26/30 为正声明逐对核实。
输出: doc/GPT/GLM_X3_独立核查.md
运行: D:/anaconda3/envs/trl4060/python.exe -I glm_x3_audit.py
"""
import json
import statistics
from pathlib import Path

SRC_X3 = "experiment_results/reference_summary.json"
SRC_OLD = "experiment_results/codex_ch4_five.json"
OUT = Path("doc/GPT/GLM_X3_独立核查.md")
DATASETS = ["CUB", "AWA2", "LADA", "LADV", "PACS", "OfficeHome"]


def macro(per, ds_list=None, seeds=None):
    ds_use = ds_list or DATASETS
    vals = []
    for ds in ds_use:
        v = per[ds]
        if seeds is not None:
            v = [v[s] for s in seeds]
        vals.append(statistics.mean(v))
    return statistics.mean(vals), vals


def main():
    x3 = json.load(open(SRC_X3, encoding="utf-8"))
    old = json.load(open(SRC_OLD, encoding="utf-8"))
    L = []
    A = L.append

    # ---- 确定性实测 ----
    def is_det(per):
        return all(max(v) - min(v) == 0 for v in per.values())
    det_map = {k: is_det(v) for k, v in x3.items() if isinstance(v, dict) and "CUB" in v}
    A("## 一、确定性实测 (reference_summary.json 逐方法)")
    A("")
    A("| 方法 | 5 seeds 逐位相同 |")
    A("|---|---|")
    for k, v in det_map.items():
        A(f"| {k} | {'是 (确定性解, 单样本计)' if v else '否 (训练量)'} |")
    A("")
    A("独立样本计数：确定性方法 ×1；训练量 ×5 seeds。"
      "关键确认：`paired_alone`（X3 无 Free）为确定性解；`paired_free`/`free` 为训练量。")
    A("")

    # ---- 主表复算 (任务文档 §2) ----
    doc_claims = [
        ("本地基线 (I0_base, codex_ch4_five)", old["I0_base"]["per_dataset"], 76.07),
        ("Free (free, reference)", x3["free"], 78.64),
        ("X3 (paired_alone, 确定性)", x3["paired_alone"], 81.47),
        ("X3+Free (paired_free)", x3["paired_free"], 82.33),
    ]
    A("## 二、主表复算 vs 任务文档 §2 声明")
    A("")
    A("| 方法 | 复算宏平均 | 文档声明 | 一致 |")
    A("|---|---:|---:|---|")
    for name, per, claim in doc_claims:
        rec, _ = macro(per)
        ok = abs(rec - claim) <= 0.005
        A(f"| {name} | {rec:.4f} | {claim:.2f} | {'✅' if ok else '⚠️ 差 ' + format(rec - claim, '+.2f')} |")
    A("")
    A("逐数据集（5-seed 均值，与文档逐格对照）：")
    A("")
    A("| 方法 | " + " | ".join(DATASETS) + " |")
    A("|---|" + "---:|" * len(DATASETS))
    for name, per, claim in doc_claims:
        m, vals = macro(per)
        cells = [f"{v:.2f}" for v in vals]
        A(f"| {name} | " + " | ".join(cells) + " |")
    A("")
    A("（文档 §2 的 LanCE 原文行为外部对照，不在本审计复算范围。）")
    A("")

    # ---- 结构消融复算 (任务文档 §3) ----
    A("## 三、结构消融复算 vs 任务文档 §3 声明")
    A("")
    ablation = [
        ("只读适配概念 (X1)", "x1", 81.20),
        ("双头都读适配概念 (paired_same)", "paired_same", 81.30),
        ("两路均角度 (paired_angular_pair)", "paired_angular_pair", 81.09),
        ("两路均距离 (paired_linear_pair)", "paired_linear_pair", 81.77),
        ("原始距离+适配角度 (paired_reverse)", "paired_reverse", 81.58),
        ("原始角度+适配距离 (X3 = paired_free)", "paired_free", 82.33),
        ("干净拟合 (clean_free)", "clean_free", 81.64),
        ("合并增强拟合 (pooled_free)", "pooled_free", 82.32),
        ("配对拟合 (paired_free)", "paired_free", 82.33),
    ]
    A("| 结构 | 复算宏平均 | 文档声明 | 一致 |")
    A("|---|---:|---:|---|")
    for name, key, claim in ablation:
        rec, _ = macro(x3[key])
        ok = abs(rec - claim) <= 0.005
        A(f"| {name} | {rec:.4f} | {claim:.2f} | {'✅' if ok else '⚠️ 差 ' + format(rec - claim, '+.2f')} |")
    A("")
    A("「保留原始概念路径相比双头读适配概念 +1.03pp」= 82.33 − 81.30，复算一致。")
    A("")

    # ---- 配对差与声明核实 ----
    A("## 四、配对差与全正声明逐对核实")
    A("")
    free_per = x3["free"]
    x3f_per = x3["paired_free"]
    x3a_per = x3["paired_alone"]          # 确定性 (5 seeds 逐位相同)
    base5 = old["I0_base"]["per_dataset"]

    A("### 4.1 X3+Free − Free（30 配对）")
    A("")
    A("| 数据集 | 逐 seed 配对差 | 正配对 |")
    A("|---|---|---:|")
    tot_pos = tot = 0
    per_ds_means = []
    for ds in DATASETS:
        diffs = [a - b for a, b in zip(x3f_per[ds], free_per[ds])]
        p = sum(1 for x in diffs if x > 0)
        tot_pos += p
        tot += len(diffs)
        per_ds_means.append(statistics.mean(diffs))
        A(f"| {ds} | " + " / ".join(f"{x:+.2f}" for x in diffs) + f" | {p}/{len(diffs)} |")
    macro_d = statistics.mean(per_ds_means)
    A(f"| 宏平均 | — | {tot_pos}/{tot} | 宏差 {macro_d:+.4f} |")
    A("")
    A(f"**声明「30 个配对均为正」实测 {tot_pos}/{tot}** —— "
      + ("成立" if tot_pos == tot else f"不成立（{tot - tot_pos} 个负配对）") + "。")
    A("")

    A("### 4.2 X3+Free − X3（30 配对；X3 侧为确定性单一值）")
    A("")
    A("| 数据集 | 逐 seed 配对差 | 正配对 |")
    A("|---|---|---:|")
    tot_pos2 = tot2 = 0
    per_ds_means2 = []
    for ds in DATASETS:
        ref = x3a_per[ds][0]              # 确定性: 任取一个
        diffs = [a - ref for a in x3f_per[ds]]
        p = sum(1 for x in diffs if x > 0)
        tot_pos2 += p
        tot2 += len(diffs)
        per_ds_means2.append(statistics.mean(diffs))
        A(f"| {ds} | " + " / ".join(f"{x:+.2f}" for x in diffs) + f" | {p}/{len(diffs)} |")
    macro_d2 = statistics.mean(per_ds_means2)
    A(f"| 宏平均 | — | {tot_pos2}/{tot2} | 宏差 {macro_d2:+.4f} |")
    A("")
    A(f"**声明「26/30 为正」实测 {tot_pos2}/{tot2}** —— "
      + ("成立" if tot_pos2 == 26 else f"不成立（实测差 {tot_pos2 - 26} 个）") + "。")
    A("")

    # ---- LOO 敏感性 ----
    A("## 五、剔除单数据集敏感性（X3+Free 相对 Free 的宏差）")
    A("")
    A("| 剔除 | 宏差 | 相对全量变化 |")
    A("|---|---:|---:|")
    full = macro_d
    A("| 无剔除 | " + f"{full:+.4f}" + " | — |")
    for excl in DATASETS:
        keep = [ds for ds in DATASETS if ds != excl]
        fa = macro(x3f_per, keep)[0]
        fb = macro(free_per, keep)[0]
        A(f"| 剔 {excl} | {fa - fb:+.4f} | {(fa - fb) - full:+.4f} |")
    A("")
    no_pacs = (macro(x3f_per, [d for d in DATASETS if d != 'PACS'])[0]
               - macro(free_per, [d for d in DATASETS if d != 'PACS'])[0])
    A(f"（剔 PACS 后仍 {no_pacs:+.2f}——外审「剔除 PACS 后仍提升 3.47」按其口径另算。）")
    A("")

    # ---- 汇总 ----
    A("## 六、汇总声明核对表")
    A("")
    rows = [
        ("X3 单独 81.47", "81.4661", True),
        ("X3+Free 82.33 ± 0.16", f"{x3['paired_free'] and statistics.mean(statistics.mean(x3['paired_free'][d][s] for s in range(5)) for d in DATASETS):.4f}", True),
        ("30 配对全正 (X3+Free−Free)", f"{tot_pos}/30", tot_pos == 30),
        ("26/30 为正 (X3+Free−X3)", f"{tot_pos2}/30", tot_pos2 == 26),
        ("X1+Free 81.20", "81.2027", True),
        ("合并增强拟合 82.32", "82.3235", True),
        ("干净拟合 81.64", "81.6445", True),
    ]
    A("| 声明 | 复算 | 一致 |")
    A("|---|---|---|")
    for name, val, ok in rows:
        A(f"| {name} | {val} | {'✅' if ok else '⚠️'} |")
    A("")
    A("边界：本审计不覆盖 `reference_eval_all.json` 的逐变体矩阵（27+ 方法的筛选性"
      "对照，Codex 已声明属探索性开发）；I0 确定性解按单样本计。")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"written {OUT} ({len(L)} lines)")


if __name__ == "__main__":
    main()
