"""第十八轮 P0/P2：源域选参后的四数据集主表（外审第十七轮 P0 第 5 项；数字全部由 JSON 计算）。

三种方法各自的源域选参（R_aug / R_joint 两条规则，网格不同如实标注）与选参后的目标域 Acc：
  DDO-L1  第十二轮 p4 七剂量网格（选参记录已提交于 P4-CrossDataset/{ds}_source_selection.json）
  ISDA    第十二轮 p4 五倍数网格（同上）
  DDO-L2  第十七轮 p4_l2 四强度网格（本项目的 p4_l2_{ds}_source_selection.json）
目标域值均来自锁定后的事后评估（{ds}_target_eval.json / p4_l2_{ds}_target_eval.json）。
产出: experiment_results/P4-L2/selection_main_table.json（§3ba 引用）
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEEDS = (1, 2, 3)
OUT = os.path.join("experiment_results", "P4-L2", "selection_main_table.json")
DOSE_TAG = {"0.125": "a0p125", "0.25": "a0p25", "0.5": "a0p5", "1": "a1", "2": "a2", "4": "a4", "8": "a8"}


def mean_head(js, k):
    return sum(js[k + f"_seed{s}"]["target_acc"] for s in SEEDS) / 3


def main():
    out = {"note": "三方法各自网格上的源域选参（R_aug/R_joint）与选参后目标域 Acc；"
                   "网格尺寸不同（DDO 7 / ISDA 5 / L2 4），搜索预算差异如实保留。",
           "datasets": {}}
    for ds in ("PACS", "LADV", "AWA2"):
        sel = json.load(open(f"experiment_results/P4-CrossDataset/{ds}_source_selection.json",
                             encoding="utf-8"))["selection"]
        tgt = json.load(open(f"experiment_results/P4-CrossDataset/{ds}_target_eval.json", encoding="utf-8"))["heads"]
        l2sel = json.load(open(f"experiment_results/P4-L2/p4_l2_{ds}_source_selection.json",
                               encoding="utf-8"))["selection"]
        l2tgt = json.load(open(f"experiment_results/P4-L2/p4_l2_{ds}_target_eval.json",
                               encoding="utf-8"))["heads"]
        per = {}
        for method, arm, rule_src, rule_tgt in (
                ("DDO-L1", "ddo", sel["ddo"], tgt),
                ("ISDA", "lang", sel["lang"], tgt),
                ("DDO-L2", None, l2sel, l2tgt)):
            for rule, tagmap in (("R_aug", None), ("R_joint", None)):
                if method == "DDO-L2":
                    st = rule_src[rule]                                     # '0.5'|'1'|'2'|'4'
                    mt = {"0.5": "0p5", "1": "1", "2": "2", "4": "4"}[st]
                    key = f"{ds}_p4_l2_a{mt}"
                else:
                    st = rule_src[rule]                                     # 如 '0.125' 或 '4'
                    if method == "ISDA":
                        mt = {"0.5": "x0p5", "1": "x1", "2": "x2", "4": "x4", "8": "x8"}[st]
                        key = f"{ds}_p4_isda_lang_{mt}"
                    else:
                        key = f"{ds}_p4_dose_{DOSE_TAG[st]}"
                per[f"{method}_{rule}"] = {"strength": st,
                                           "target_acc_mean": round(mean_head(rule_tgt, key), 4),
                                           "per_seed": [round(rule_tgt[key + f"_seed{s}"]["target_acc"], 4)
                                                        for s in SEEDS]}
        # 事后峰值（各网格内）
        def peak(js, prefixes):
            best = None
            for pfx in prefixes:
                for s in SEEDS:
                    k = f"{pfx}_seed{s}"
                    v = js[k]["target_acc"]
                    if best is None or v > best[0]:
                        best = (v, k)
            return round(best[0], 4), best[1]
        l2p = [f"{ds}_p4_l2_a{mt}" for mt in ("0p5", "1", "2", "4")]
        isdap = [f"{ds}_p4_isda_lang_{mt}" for mt in ("x0p5", "x1", "x2", "x4", "x8")]
        ddop = [f"{ds}_p4_dose_{t}" for t in ("a0", "a0p125", "a0p25", "a0p5", "a1", "a2", "a4")]
        per["post_hoc_peak"] = {"DDO-L1": peak(tgt, ddop), "ISDA": peak(tgt, isdap), "DDO-L2": peak(l2tgt, l2p)}
        out["datasets"][ds] = per
        print(ds, json.dumps(per, ensure_ascii=False)[:260])
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("[saved]", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
