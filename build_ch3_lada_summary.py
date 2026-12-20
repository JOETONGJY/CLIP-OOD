# -*- coding: utf-8 -*-
"""第三章 LADA 补充实验 · 五数据集汇总表生成 (只读已有报告 JSON, 不重算任何指标)。

输入 (全部为已锁定/已生成产物, 逐文件断言存在):
  - P4 (DDO / Language): experiment_results/P4-CrossDataset/{AWA2,LADV,PACS,LADA}_final_report.json
  - P4 (DDO / Language) CUB: experiment_results/Stage1C-Training/s12_final_report.json
  - VisCov: experiment_results/VisCov-ISDA/report_{ds}.json (5 数据集)
  - Hybrid: experiment_results/Hybrid-ISDA/report_{ds}.json (5 数据集)

输出 (experiment_results/Ch3-LADA/):
  - 01_五数据集汇总表.md   每数据集 × 每方法 (两规则的选中强度/目标域 acc)
  - 02_配对增益表.md       Hybrid−lang/vis/ddo、lang−ddo、vis−lang (逐数据集, 两规则)
  - 03_LADA_方法对比.md    LADA 单数据集四方法详表 (曲线 + 判读)
  - summary_data.json      机器可读聚合 (供审计复核)

只聚合、不修改任何输入; 所有数字直接取自报告 JSON, 不做二次计算以外的格式化。
运行: D:/anaconda3/envs/trl4060/python.exe -I build_ch3_lada_summary.py
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "experiment_results", "Ch3-LADA")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA"]
P4_DSS = ["AWA2", "LADV", "PACS", "LADA"]
RULES = ("R_aug", "R_joint")


def load(p):
    assert os.path.exists(p), f"缺少输入: {p}"
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def f2(x):
    return f"{x:.2f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {"datasets": {}, "sources": {}}

    # ---- P4: DDO / Language ----
    for ds in P4_DSS:
        p = os.path.join(ROOT, "experiment_results", "P4-CrossDataset", f"{ds}_final_report.json")
        r = load(p)
        node = {"q1": r["q1"], "selection": r["selection"], "target_curves": r["target_curves"],
                "source": os.path.relpath(p, ROOT)}
        data["datasets"][ds] = {"p4": node}
        data["sources"][f"p4_{ds}"] = os.path.relpath(p, ROOT)
    r = load(os.path.join(ROOT, "experiment_results", "Stage1C-Training", "s12_final_report.json"))
    tc = r["target_curves"]
    data["datasets"]["CUB"] = {"p4": {"q1": r["q1"], "selection": r["selection"],
                                      # s12 的臂键是 language / ddo, 归一为 lang / ddo
                                      "target_curves": {"ddo": tc["ddo"], "lang": tc["language"]},
                                      "source": "experiment_results/Stage1C-Training/s12_final_report.json"}}
    data["sources"]["p4_CUB"] = "experiment_results/Stage1C-Training/s12_final_report.json"

    # ---- VisCov / Hybrid ----
    for ds in DSS:
        v = load(os.path.join(ROOT, "experiment_results", "VisCov-ISDA", f"report_{ds}.json"))
        h = load(os.path.join(ROOT, "experiment_results", "Hybrid-ISDA", f"report_{ds}.json"))
        data["datasets"][ds]["viscov"] = {
            "lang_curve_mean": v["lang_curve_mean"], "vis_curve_mean": v["vis_curve_mean"],
            "vis_selected": v["vis_selected"], "lang_selected": v["lang_selected"],
            "comparisons": v["comparisons"], "verdict": v.get("verdict")}
        data["datasets"][ds]["hybrid"] = {
            "hyb_curve_mean": h["hyb_curve_mean"], "lang_curve_mean": h["lang_curve_mean"],
            "vis_curve_mean": h["vis_curve_mean"], "vis_selected": h["vis_selected"],
            "lang_selected": h["lang_selected"], "ddo_selected": h["ddo_selected"],
            "hyb_selected": h["hyb_selected"], "comparisons": h["comparisons"],
            "verdict": h.get("verdict")}
        data["sources"][f"viscov_{ds}"] = f"experiment_results/VisCov-ISDA/report_{ds}.json"
        data["sources"][f"hybrid_{ds}"] = f"experiment_results/Hybrid-ISDA/report_{ds}.json"

    def sel_acc(ds, method, rule):
        """源域选中强度处的目标域 acc。"""
        n = data["datasets"][ds]
        if method in ("ddo", "lang"):
            s = n["p4"]["selection"]["language" if (ds == "CUB" and method == "lang") else method][rule]
            return s["strength"], s["target_acc"]
        if method == "viscov":
            v = n["viscov"]
            return v["vis_selected"][rule], v["vis_curve_mean"][f"{float(v['vis_selected'][rule]):g}"]
        h = n["hybrid"]
        return h["hyb_selected"][rule], h["hyb_curve_mean"][f"{float(h['hyb_selected'][rule]):g}"]

    def peak(ds, method):
        n = data["datasets"][ds]
        if method in ("ddo", "lang"):
            tc = n["p4"]["target_curves"][method]
            k = max(tc, key=lambda k: tc[k])
            return k, tc[k]
        curve = n["viscov"][f"{'vis' if method == 'viscov' else method}_curve_mean"] \
            if method == "viscov" else n["hybrid"]["hyb_curve_mean"]
        k = max(curve, key=lambda k: curve[k])
        return k, curve[k]

    # ================= 01 五数据集汇总表 =================
    L = ["# 第三章补充实验 (LADA) · 五数据集汇总", "",
         "方法 × 数据集的目标域精度 (%)。**规则一 (R_aug)** = 源域增强验证精度选参; **规则二 (R_joint)** = "
         "0.5·clean + 0.5·augmented 选参。所有数字直接取自各方法已锁定的报告 JSON (见 summary_data.json sources)。", ""]
    for rule, tag in (("R_aug", "规则一"), ("R_joint", "规则二")):
        L += [f"## {tag}: 源域选参处的目标域 Acc", "",
              "| 数据集 | DDO | Language-ISDA | VisCov-ISDA | Hybrid-ISDA |", "|---|---|---|---|---|"]
        for ds in DSS:
            row = [ds]
            for m in ("ddo", "lang", "viscov", "hybrid"):
                s, a = sel_acc(ds, m, rule)
                row.append(f"{f2(a)} @{s}")
            L.append("| " + " | ".join(row) + " |")
        L.append("")
    L += ["## 各方法事后最优强度 (分析用, 非正式比较)", "",
          "| 数据集 | DDO 峰值 | Language 峰值 | VisCov 峰值 | Hybrid 峰值 |", "|---|---|---|---|---|"]
    for ds in DSS:
        row = [ds]
        for m in ("ddo", "lang", "viscov", "hybrid"):
            s, a = peak(ds, m)
            row.append(f"{f2(a)} @{s}")
        L.append("| " + " | ".join(row) + " |")
    L.append("")
    with open(os.path.join(OUT, "01_五数据集汇总表.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    # ================= 02 配对增益表 =================
    def npos_of(node):
        return node.get("n_positive", node.get("n_pos"))

    CMP = [("lang_minus_ddo", "Language − DDO", lambda d, rule: d["p4"]["q1"][rule]),
           ("vis_minus_lang", "Language − VisCov", lambda d, rule: d["viscov"]["comparisons"]["source_selected_lang_minus_vis"][rule]),
           ("hyb_minus_lang", "Hybrid − Language", lambda d, rule: d["hybrid"]["comparisons"][f"hybrid_minus_lang_{rule}"]),
           ("hyb_minus_vis", "Hybrid − VisCov", lambda d, rule: d["hybrid"]["comparisons"][f"hybrid_minus_vis_{rule}"]),
           ("hyb_minus_ddo", "Hybrid − DDO", lambda d, rule: d["hybrid"]["comparisons"][f"hybrid_minus_ddo_{rule}"])]
    L = ["# 第三章补充实验 (LADA) · 配对增益表", "",
         "逐种子配对差的均值 (百分点) 与为正的种子数 (n/3)。配对方向标注在各表头。", ""]
    for key, label, getter in CMP:
        L += [f"## {label}", ""]
        for rule, tag in (("R_aug", "规则一"), ("R_joint", "规则二")):
            cells = []
            for ds in DSS:
                node = getter(data["datasets"][ds], rule)
                mean = node.get("mean")
                cells.append(f"{mean:+.2f} ({npos_of(node)}/3)" if mean is not None else "—")
            L.append(f"- **{tag}**: " + " | ".join(f"{ds} {c}" for ds, c in zip(DSS, cells)))
        L.append("")
    with open(os.path.join(OUT, "02_配对增益表.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    # ================= 03 LADA 方法对比 =================
    n = data["datasets"]["LADA"]
    tc_ddo = n["p4"]["target_curves"]["ddo"]
    K5 = ["0.5", "1", "2", "4", "8"]
    L = ["# LADA (Photo→Sculpture) · 四方法对比", "",
         "源域 LADA, 目标域 Sculpture (2162 样本)。精简矩阵: DDO 7 剂量 + Language 5 强度 + VisCov 5 + Hybrid 5, 各 3 seeds, 共 66 runs。", "",
         "## 目标域曲线 (3 seeds 均值)", "",
         "| 方法 | " + " | ".join(k + "×" for k in K5) + " |", "|---|" + "---|" * 5,
         "| Language | " + " | ".join(f2(n["p4"]["target_curves"]["lang"][k]) for k in K5) + " |",
         "| VisCov | " + " | ".join(f2(n["viscov"]["vis_curve_mean"][k]) for k in K5) + " |",
         "| Hybrid | " + " | ".join(f2(n["hybrid"]["hyb_curve_mean"][k]) for k in K5) + " |",
         "", "DDO 剂量曲线: " + " / ".join(f"α={k}: {f2(v)}" for k, v in sorted(tc_ddo.items(), key=lambda kv: float(kv[0]))), "",
         "## 判读 (源域选参)", ""]
    for rule, tag in (("R_aug", "规则一"), ("R_joint", "规则二")):
        q = n["p4"]["q1"][rule]
        L.append(f"- **Language vs DDO ({tag})**: {q['lang_strength']}× {f2(q['lang_acc'])} vs α={q['ddo_strength']} "
                 f"{f2(q['ddo_acc'])}, Δ={q['mean']:+.2f} ({npos_of(q)}/3) → {'过门槛' if q['gate'] else '未过门槛'}")
        c = n["viscov"]["comparisons"]["source_selected_lang_minus_vis"][rule]
        L.append(f"- **VisCov vs Language ({tag})**: Δ(lang−vis)={c['mean']:+.2f} ({npos_of(c)}/3)")
        for k2, base in (("hybrid_minus_lang", "Language"), ("hybrid_minus_vis", "VisCov"), ("hybrid_minus_ddo", "DDO")):
            c = n["hybrid"]["comparisons"][f"{k2}_{rule}"]
            L.append(f"- **Hybrid − {base} ({tag})**: {c['mean']:+.2f} ({npos_of(c)}/3)")
    L += ["", "## 选参锁定链", "",
          "- P4 选锁: experiment_results/P4-CrossDataset/LADA_source_selection.json",
          "- VisCov 选锁: experiment_results/VisCov-ISDA/source_selection_LADA.json",
          "- Hybrid 选锁: experiment_results/Hybrid-ISDA/source_selection_LADA.json",
          "- P4 目标域评估: experiment_results/P4-CrossDataset/LADA_target_eval.json (36 头)",
          "- VisCov/Hybrid 目标域评估: 各自 target_eval_LADA.json (各 15 头)", ""]
    with open(os.path.join(OUT, "03_LADA_方法对比.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    with open(os.path.join(OUT, "summary_data.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print("[saved] experiment_results/Ch3-LADA/{01_五数据集汇总表.md,02_配对增益表.md,03_LADA_方法对比.md,summary_data.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
