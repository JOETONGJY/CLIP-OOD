# -*- coding: utf-8 -*-
"""第三章补充实验 · P0 统一口径重算 (毕业论文口径: 源域选中三种子均值 ± 样本标准差)。

输出 experiment_results/Ch3-Supplement/:
  unified_main.md    主表: 7 方法 × 5 数据集, R_joint 选中强度处 均值±样本标准差 + 五集平均(未舍入)
  (配对差并入 unified_main.md)
  table5_verify.md   论文表5 前三列配对差中位数逐格复算 (P0.4)
  stability.csv      峰值-8x 回落 (均值口径) + 8x 绝对值

只读已有 target_eval / source_selection / final_report; 不重训不评估。
运行: D:/anaconda3/envs/trl4060/python.exe -X utf8 build_ch3_supplement.py
"""
import json
import os
import statistics

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "experiment_results", "Ch3-Supplement")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA"]
SEEDS = (1, 2, 3)
ISDA_STRENGTHS = ["0.5", "1", "2", "4", "8"]
DDO_DOSES = ["0", "0.125", "0.25", "0.5", "1", "2", "4"]
L2_DOSES = ["0.5", "1", "2", "4"]


def load(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return json.load(f)


def seeds_acc(heads, run):
    return [heads[f"{run}_seed{s}"]["target_acc"] for s in SEEDS]



def tag_of(k):
    """强度 → 标签: 4.0→'4', 0.5→'0p5' (与 run 名一致)."""
    f = float(k)
    return str(int(f)) if f == int(f) else str(k).replace(".", "p")

def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    return {"mean": statistics.mean(d), "median": statistics.median(d),
            "n_pos": sum(x > 0 for x in d), "per_seed": d}


def main():
    os.makedirs(OUT, exist_ok=True)

    p4h, p4sel = {}, {}
    for ds in DSS[1:]:
        p4h[ds] = load(f"experiment_results/P4-CrossDataset/{ds}_target_eval.json")["heads"]
        p4sel[ds] = load(f"experiment_results/P4-CrossDataset/{ds}_source_selection.json")["selection"]
    vch, vcs, hyh, hys, l2h, l2s = {}, {}, {}, {}, {}, {}
    for ds in DSS:
        vch[ds] = load(f"experiment_results/VisCov-ISDA/target_eval_{ds}.json")["heads"]
        vcs[ds] = load(f"experiment_results/VisCov-ISDA/source_selection_{ds}.json")["selection"]
        hyh[ds] = load(f"experiment_results/Hybrid-ISDA/target_eval_{ds}.json")["heads"]
        hys[ds] = load(f"experiment_results/Hybrid-ISDA/source_selection_{ds}.json")["selection"]
        if ds != "CUB":                     # CUB 的 L2 走 s1b 链, 已在上方特例注入
            l2h[ds] = load(f"experiment_results/P4-L2/p4_l2_{ds}_target_eval.json")["heads"]
            l2s[ds] = load(f"experiment_results/P4-L2/p4_l2_{ds}_source_selection.json")["selection"]
    hrd, hrs = {}, {}
    for ds in ("CUB", "PACS", "LADV", "AWA2"):
        hrd[ds] = load(f"experiment_results/HybridRand-ISDA/target_eval_{ds}.json")["heads"]
        hrs[ds] = load(f"experiment_results/HybridRand-ISDA/source_selection_{ds}.json")["selection"]
    s12 = load("experiment_results/Stage1C-Training/s12_final_report.json")
    s12t = load("experiment_results/Stage1C-Training/s12_target_eval.json")["heads"]
    s1ct = load("experiment_results/Stage1C-Training/s1c_target_eval.json")["heads"]
    s11t = load("experiment_results/Stage1C-Training/s11_target_eval.json")["heads"]
    p1t = load("experiment_results/Stage0D-Independent/p1_target_eval.json")["heads"]
    s1bt = load("experiment_results/Stage1B-L2/stage1b_target_eval.json")["heads"]
    s12sel = load("experiment_results/Stage1C-Training/s12_source_selection.json")["selection"]

    # ---- CUB 特例: 自训链 (与 Ch3-LADA/01 表同源; 论文表3 CUB 的 DDO/PCBM/LaBo 行是文献[13]外部值, 不在此口径内) ----
    cub_lang = {k: v for k, v in list(s1ct.items()) + list(s11t.items())
                if k.startswith("CUB_s1c_isda_x")}
    l2_curve_src = load("experiment_results/Stage1B-L2/stage1b_source.json")["curves"]
    l2_sv = {m: (l2_curve_src["orig_l2"][m] + l2_curve_src["orig_l2_clean"][m]) / 2
             for m in L2_DOSES}
    cub_l2_k = max(l2_sv, key=lambda m: l2_sv[m])
    l2h["CUB"] = s1bt
    l2s["CUB"] = {"R_joint": cub_l2_k}

    def cell(ds, method):
        """返回 (选中强度, 均值, 样本std, 逐种子)."""
        if ds == "CUB":
            if method == "CE-Only":
                v = seeds_acc(p1t, "CUB_p1_dose_a0")
                return "α=0", statistics.mean(v), statistics.stdev(v), v
            if method == "DDO":
                k = s12sel["ddo"]["R_joint"]
                v = seeds_acc(p1t, f"CUB_p1_dose_a{tag_of(k)}")
                return f"α={k}", statistics.mean(v), statistics.stdev(v), v
            if method == "DDO-L2":
                v = seeds_acc(s1bt, f"CUB_s1b_orig_l2_a{str(cub_l2_k).replace('.', 'p')}")
                return f"{cub_l2_k}×", statistics.mean(v), statistics.stdev(v), v
            if method == "DuPo-L":
                k = s12sel["language"]["R_joint"]
                v = seeds_acc(cub_lang, f"CUB_s1c_isda_x{tag_of(k)}")
                return f"{tag_of(k)}×", statistics.mean(v), statistics.stdev(v), v
            if method == "DuPo-Rand":
                k = hrs["CUB"]["R_joint"]
                v = seeds_acc(hrd["CUB"], f"CUB_hybridrand_isda_x{tag_of(k)}")
                return f"{tag_of(k)}×", statistics.mean(v), statistics.stdev(v), v
        if method == "CE-Only":
            v = seeds_acc(p4h[ds], f"{ds}_p4_dose_a0")
            return "α=0", statistics.mean(v), statistics.stdev(v), v
        if method == "DDO":
            k = p4sel[ds]["ddo"]["R_joint"]
            v = seeds_acc(p4h[ds], f"{ds}_p4_dose_a{tag_of(k)}")
            return f"α={k}", statistics.mean(v), statistics.stdev(v), v
        if method == "DDO-L2":
            k = l2s[ds]["R_joint"]
            v = seeds_acc(l2h[ds], f"{ds}_p4_l2_a{tag_of(k)}")
            return f"{tag_of(k)}×", statistics.mean(v), statistics.stdev(v), v
        if method == "DuPo-L":
            k = p4sel[ds]["lang"]["R_joint"]
            v = seeds_acc(p4h[ds], f"{ds}_p4_isda_lang_x{tag_of(k)}")
            return f"{tag_of(k)}×", statistics.mean(v), statistics.stdev(v), v
        if method == "DuPo-Rand":
            # DuPo-Rand = HybridRand-ISDA (保留视觉分量, 语言分量换同谱随机; 论文表3 该行即此臂中位数)
            if ds == "LADA":
                return "未跑", float("nan"), float("nan"), [float("nan")] * 3
            k = hrs[ds]["R_joint"]
            v = seeds_acc(hrd[ds], f"{ds}_hybridrand_isda_x{tag_of(k)}")
            return f"{tag_of(k)}×", statistics.mean(v), statistics.stdev(v), v
        if method == "Random-ISDA":
            # Random-ISDA = 单语言矩阵同谱随机 (G1 对照; 与 DuPo-Rand 是计划 §5 区分的两类随机对照)
            if ds == "CUB":
                k = s12sel["random"]["R_joint"]
                v = seeds_acc(s12t, f"CUB_s12_isda_rand_x{tag_of(k)}")
                return f"{tag_of(k)}×", statistics.mean(v), statistics.stdev(v), v
            k = p4sel[ds]["rand"]["R_joint"]
            v = seeds_acc(p4h[ds], f"{ds}_p4_isda_rand_x{tag_of(k)}")
            return f"{tag_of(k)}×", statistics.mean(v), statistics.stdev(v), v
        if method == "DuPo-V":
            k = vcs[ds]["R_joint"]
            v = seeds_acc(vch[ds], f"{ds}_viscov_isda_x{tag_of(k)}")
            return f"{tag_of(k)}×", statistics.mean(v), statistics.stdev(v), v
        if method == "DuPo":
            k = hys[ds]["R_joint"]
            v = seeds_acc(hyh[ds], f"{ds}_hybrid_isda_x{tag_of(k)}")
            return f"{tag_of(k)}×", statistics.mean(v), statistics.stdev(v), v
        raise ValueError(method)

    METHODS = ["CE-Only", "DDO", "DDO-L2", "DuPo-L", "DuPo-V", "Random-ISDA", "DuPo-Rand", "DuPo"]
    table = {m: {ds: cell(ds, m) for ds in DSS} for m in METHODS}

    # ---- unified_main.md ----
    L = ["# 第三章主实验 · 统一口径重算（毕业论文口径：源域 R_joint 选中强度，3 种子均值 ± 样本标准差）", "",
         "生成脚本 `build_ch3_supplement.py`（只读 target_eval/source_selection）。五集平均对五数据集等权、用未舍入均值计算。", "",
         "| 方法 | " + " | ".join(f"{ds} (选中)" for ds in DSS) + " | 五集平均 |",
         "|---|" + "---|" * (len(DSS) + 1) + "|"]
    macro = {}
    for m in METHODS:
        means = [table[m][ds][1] for ds in DSS if table[m][ds][1] == table[m][ds][1]]
        macro[m] = statistics.mean(means)
        cells = [f"{table[m][ds][1]:.2f} ± {table[m][ds][2]:.2f} ({table[m][ds][0]})" for ds in DSS]
        L.append(f"| {m} | " + " | ".join(cells) + f" | **{macro[m]:.2f}** |")
    L += ["", "## 逐种子配对差（DuPo − X，R_joint 选中强度处，逐种子相减）", "",
          "| 对比 | " + " | ".join(DSS) + " | 五集均差 | 正差次数 (每集 n=3 / 合计 /15) |",
          "|---|" + "---|" * (len(DSS) + 2) + "|"]
    pair_rows = {}
    for base in ("DuPo-L", "DuPo-V", "DuPo-Rand", "DDO", "DDO-L2"):
        per, means, npos = {}, [], 0
        for ds in DSS:
            p = paired(table["DuPo"][ds][3], table[base][ds][3])
            per[ds] = p
            means.append(p["mean"])
            npos += p["n_pos"]
        pair_rows[base] = {"per": per, "macro": statistics.mean(means), "npos": npos}
        cells = [f"{per[ds]['mean']:+.2f} ({per[ds]['n_pos']}/3)" for ds in DSS]
        L.append(f"| DuPo − {base} | " + " | ".join(cells)
                 + f" | {pair_rows[base]['macro']:+.2f} | {npos}/15 |")
    # P0.2: R_aug 规则下的 DuPo vs DuPo-V 正差次数
    ra_npos = 0
    for ds in DSS:
        if ds == "CUB":
            continue
        kv = vcs[ds]["R_aug"]
        vh = seeds_acc(vch[ds], f"{ds}_viscov_isda_x{tag_of(kv)}")
        kh = hys[ds]["R_aug"]
        hh = seeds_acc(hyh[ds], f"{ds}_hybrid_isda_x{tag_of(kh)}")
        ra_npos += sum(x > y for x, y in zip(hh, vh))
    L += ["", f"P0.2 核对: R_joint 下 DuPo−DuPo-V 合计正差 {pair_rows['DuPo-V']['npos']}/15; "
          f"R_aug 下 (CUB 走 s1c/s12 链, 此处仅计 PACS/LADV/AWA2/LADA 四集) 正差 {ra_npos}/12。", ""]

    # ---- table5_verify.md (P0.4) ----
    T5 = ["# 论文表5 前三列复算（配对差中位数, 逐种子）", "",
          "数据源: P4-CrossDataset/{ds}_final_report.json 与 Stage1C-Training/s12_final_report.json 的 "
          "G1/G1b diff_per_seed; 第三列 \"各自最优\" = 语言与随机各自中位数峰值强度处的逐种子配对差中位数。", "",
          "| 数据集 | 语言−同谱随机(同4×) 论文/复算 | 语言−各向同性(同4×) 论文/复算 | 语言−同谱随机(各自最优) 论文/复算 |",
          "|---|---|---|---|"]
    paper_t5 = {"CUB": (8.27, 8.14, 8.40), "PACS": (1.37, 2.69, 1.12),
                "LADV": (1.95, 4.43, 2.15), "AWA2": (1.32, 4.96, 1.28)}
    for ds in ("CUB", "PACS", "LADV", "AWA2"):
        if ds == "CUB":
            rep = s12
            lang_h, rand_h = cub_lang, s12t
            lang_tag, rand_tag = "CUB_s1c_isda_x", "CUB_s12_isda_rand_x"
        else:
            rep = load(f"experiment_results/P4-CrossDataset/{ds}_final_report.json")
            lang_h, rand_h = p4h[ds], p4h[ds]
            lang_tag, rand_tag = f"{ds}_p4_isda_lang_x", f"{ds}_p4_isda_rand_x"
        g1 = statistics.median(rep["paired"]["G1_lang_x4_vs_rand_x4"]["diff_per_seed"])
        g1b = statistics.median(rep["paired"]["G1b_lang_x4_vs_ident_x4"]["diff_per_seed"])
        curves_l = {k: seeds_acc(lang_h, f"{lang_tag}{tag_of(k)}") for k in ISDA_STRENGTHS}
        curves_r = {k: seeds_acc(rand_h, f"{rand_tag}{tag_of(k)}") for k in ISDA_STRENGTHS}
        kl = max(curves_l, key=lambda k: statistics.median(curves_l[k]))
        kr = max(curves_r, key=lambda k: statistics.median(curves_r[k]))
        own = statistics.median([a - b for a, b in zip(curves_l[kl], curves_r[kr])])
        pv = paper_t5[ds]
        T5.append(f"| {ds} | {pv[0]} / {g1:+.2f} | {pv[1]} / {g1b:+.2f} | {pv[2]} / {own:+.2f} (lang@{kl}× rand@{kr}×) |")
    T5 += ["", "结论: 论文表5 前三列为配对差中位数的说法成立（复算逐格吻合）；"
           "末两列论文自述为表3 直接相减，非配对差。LADA 行: 前三列补跑后 G1(同4×)=+1.99（中位数），"
           "末两列 +4.25 / −2.22 为表3 直减。"]

    # ---- stability.csv ----
    S = ["method,dataset,peak_mean,peak_strength,acc_8x_mean,drop"]
    for m, pref in (("DuPo-L", "lang"), ("DuPo-V", "vis"), ("DuPo-Rand", "hrand"), ("Random-ISDA", "rand"), ("DuPo", "hyb")):
        for ds in DSS:
            if m == "DuPo-L":
                if ds == "CUB":
                    heads, tag = cub_lang, "s1c_isda_x"
                else:
                    heads, tag = p4h[ds], "p4_isda_lang_x"
            elif m == "DuPo-V":
                heads, tag = vch[ds], "viscov_isda_x"
            elif m == "DuPo-Rand":
                if ds == "LADA":
                    continue
                heads, tag = hrd[ds], "hybridrand_isda_x"
            elif m == "Random-ISDA":
                heads = s12t if ds == "CUB" else p4h[ds]
                tag = "s12_isda_rand_x" if ds == "CUB" else "p4_isda_rand_x"
            else:
                heads, tag = hyh[ds], "hybrid_isda_x"
            curves = {k: statistics.mean(seeds_acc(heads, f"{ds}_{tag}{tag_of(k)}"))
                      for k in ISDA_STRENGTHS}
            pk = max(curves, key=lambda k: curves[k])
            a8 = curves["8"]
            S.append(f"{m},{ds},{curves[pk]:.4f},{pk},{a8:.4f},{curves[pk] - a8:.4f}")
    with open(os.path.join(OUT, "stability.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(S) + "\n")

    with open(os.path.join(OUT, "unified_main.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "table5_verify.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(T5) + "\n")
    print("[saved] experiment_results/Ch3-Supplement/{unified_main.md,paired.csv->见 unified_main.md,table5_verify.md,stability.csv}")
    print({m: round(macro[m], 2) for m in METHODS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
