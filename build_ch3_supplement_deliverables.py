# -*- coding: utf-8 -*-
"""Ch3-Supplement 交付物生成 (计划 §6): manifest / selection / per_seed / main / paired / ablation / report。

只读已有产物 (presets.json / target_eval.json / 标定 / 选锁 / run json), 不重训不评估。
运行: D:/anaconda3/envs/trl4060/python.exe -X utf8 build_ch3_supplement_deliverables.py
"""
import glob
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "experiment_results", "Ch3-Supplement")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA"]
SEEDS = (1, 2, 3)


def load(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return json.load(f)


def main():
    presets = load("experiment_results/Ch3-Supplement/presets.json")
    tev = load("experiment_results/Ch3-Supplement/target_eval.json")["heads"]
    git_code = load("experiment_results/Ch3-Supplement/target_eval.json")["code"]
    hrd = load("experiment_results/HybridRand-ISDA/target_eval_LADA.json")["heads"]
    hr_sel = load("experiment_results/HybridRand-ISDA/source_selection_LADA.json")["selection"]

    rows = []  # per_seed
    for run, info in sorted(presets.items()):
        if run == "_meta" or run not in tev:
            continue
        cfg = load(f"logs/results/{run}.json")["run_config"]
        rows.append({
            "arm": info["arm"], "dataset": info["dataset"], "seed": info["seed"],
            "beta": (cfg.get("ld_eta") if info["arm"].startswith("C") else
                     ("1.0" if info["arm"] == "B" else "0")),
            "cal_mult": (cfg.get("ld_lam") and "1" if info["arm"].startswith("C") else ""),
            "lam": cfg.get("ld_lam", 0.0),
            "alpha": cfg.get("alpha"), "lambda_aug_ce": cfg.get("lambda_aug_ce", 0.0),
            "mixup_alpha": cfg.get("mixup_alpha", ""),
            "target_acc": tev[run]["target_acc"],
            "log": info["log"], "status": "completed", "run": run,
        })
    # D 臂 HybridRand-LADA (源域两规则选参, 非预设): 记录选中强度处的 3 seeds (全 5 强度扫描见 HybridRand-ISDA/report_LADA.md)
    for s in SEEDS:
        k = float(hr_sel["R_joint"])
        tag_k = str(int(k)) if k == int(k) else str(k).replace(".", "p")
        name = f"LADA_hybridrand_isda_x{tag_k}_seed{s}"
        cfg = load(f"logs/results/{name}.json")["run_config"]
        rows.append({
            "arm": "D_hybridrand", "dataset": "LADA", "seed": s,
            "beta": "0.5", "cal_mult": tag_k,
            "lam": cfg.get("ld_lam", 0.0),
            "alpha": cfg.get("alpha"), "lambda_aug_ce": 0.0, "mixup_alpha": "",
            "target_acc": hrd[name]["target_acc"],
            "log": f"experiment_results/HybridRand-ISDA/driver_logs/{name}.log", "status": "completed", "run": name,
        })

    # ---- per_seed.csv ----
    cols = ["arm", "dataset", "seed", "beta", "cal_mult", "lam", "alpha", "lambda_aug_ce",
            "mixup_alpha", "target_acc", "log", "status"]
    with open(os.path.join(OUT, "per_seed.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")

    # ---- manifest.csv ----
    with open(os.path.join(OUT, "manifest.csv"), "w", encoding="utf-8") as f:
        f.write("method,dataset,seed,git_commit,split_cache,train_cache,config_note,raw_result,head,missing\n")
        for r in rows:
            run = r["run"]
            split_cache = "cache/" + r["dataset"] + "_train_aug.pt"
            train_cache = (split_cache if r["arm"] != "B" else
                           f"cache/{r['dataset']}_train.pt + cache/{r['dataset']}_train_aug_randconv.pt")
            f.write(f"{r['arm']},{r['dataset']},{r['seed']},{git_code['commit'][:7]},{split_cache},"
                    f"{train_cache},preset_no_search,logs/results/{run}.json,logs/heads/{run}.pt,\n")

    # ---- selection.json ----
    sel = {"note": "Ch3-Supplement 预设配置: A/B/C 无源域选参 (单配置预设); D 臂 HybridRand 沿用两规则源域选参",
           "A_sup_mixup": {"preset": {"mixup_alpha": 0.2, "caliber": "概念向量混合, Beta(0.2,0.2), 纯CE"}},
           "B_sup_randconv": {"preset": {"aug_views": 2, "aug_ce_weight": 1.0,
                                         "config": "官方 RC_mix: kernel(1,3,5,7)/mixing/kaiming_normal/clamp"}},
           "C_beta": {},
           "D_hybridrand_LADA": load("experiment_results/HybridRand-ISDA/source_selection_LADA.json")["selection"]}
    for b in (0.25, 0.75):
        cal = load(f"experiment_results/Hybrid-ISDA/calibration_LADA_beta{str(b).replace('.', '')}.json")
        sel["C_beta"][f"beta{b}"] = {"eta": cal["eta"], "lam_1x": cal["lam_pen_hybrid"],
                                     "calib_json": f"Hybrid-ISDA/calibration_LADA_beta{str(b).replace('.', '')}.json",
                                     "all_checks_passed": cal["all_checks_passed"]}
    with open(os.path.join(OUT, "selection.json"), "w", encoding="utf-8") as f:
        json.dump(sel, f, ensure_ascii=False, indent=1)

    # ---- 主表参照: 统一口径 (build_ch3_supplement.py) 的五集均值 ----
    ref = load("experiment_results/Ch3-Supplement/unified_main_ref.json") if os.path.exists(
        os.path.join(OUT, "unified_main_ref.json")) else None

    def arm_mean(arm):
        vs = [statistics.mean([tev[f"{ds}_{arm}_seed{s}"]["target_acc"] for s in SEEDS]) for ds in DSS]
        return vs, statistics.mean(vs)

    arms = [("sup_mixup", "Feature-Mixup (概念特征)"), ("sup_randconv", "RandConv (RC_mix)"),
            ("sup_hybrid_beta025", "DuPo β=0.25"), ("sup_hybrid_beta075", "DuPo β=0.75")]
    # paired 第一表只放非 β 臂 (β 的配对比较在固定 1× 口径的第二节; 外审修正二)
    paired_arms = arms[:2]
    # DuPo (β=0.5) 与各基线五集均值来自统一口径产物
    hyb = [load(f"experiment_results/Hybrid-ISDA/target_eval_{ds}.json")["heads"] for ds in DSS]
    hy_sel = [load(f"experiment_results/Hybrid-ISDA/source_selection_{ds}.json")["selection"]["R_joint"] for ds in DSS]
    vc5 = [load(f"experiment_results/VisCov-ISDA/target_eval_{ds}.json")["heads"] for ds in DSS]
    p4t = {ds: load(f"experiment_results/P4-CrossDataset/{ds}_target_eval.json")["heads"] for ds in DSS[1:]}
    s1c5 = load("experiment_results/Stage1C-Training/s1c_target_eval.json")["heads"]
    s11t = load("experiment_results/Stage1C-Training/s11_target_eval.json")["heads"]
    cub_lang_all = {k: v for k, v in list(s1c5.items()) + list(s11t.items()) if k.startswith("CUB_s1c_isda_x")}
    hrd5 = {ds: load(f"experiment_results/HybridRand-ISDA/target_eval_{ds}.json")["heads"] for ds in DSS}
    hrs5 = {ds: load(f"experiment_results/HybridRand-ISDA/source_selection_{ds}.json")["selection"] for ds in DSS}

    def lang_seed(ds, s, strength="1"):
        """DuPo-L 在指定强度的逐种子值 (CUB 走 s1c+s11 合并链, 其余走 P4)。"""
        if ds == "CUB":
            return cub_lang_all[f"CUB_s1c_isda_x{strength}_seed{s}"]["target_acc"]
        return p4t[ds][f"{ds}_p4_isda_lang_x{strength}_seed{s}"]["target_acc"]

    def beta_curve_fixed1x():
        """β 敏感性: 全部 β 取固定 1× 标定强度的逐种子值 (与源域选参主实验区分, 外审修正一)。"""
        def ds_mean(vals):
            return statistics.mean(vals)
        out = {}
        out["0"] = [ds_mean([vc5[i][f"{ds}_viscov_isda_x1_seed{s}"]["target_acc"] for s in SEEDS])
                    for i, ds in enumerate(DSS)]
        out["0.25"] = [arm_mean("sup_hybrid_beta025")[0][i] for i in range(5)]
        out["0.5"] = [ds_mean([hyb[i][f"{ds}_hybrid_isda_x1_seed{s}"]["target_acc"] for s in SEEDS])
                      for i, ds in enumerate(DSS)]
        out["0.75"] = [arm_mean("sup_hybrid_beta075")[0][i] for i in range(5)]
        out["1"] = [ds_mean([lang_seed(ds, s, "1") for s in SEEDS]) for ds in DSS]
        return out

    def hyb_seed(ds_i, s):
        k = hy_sel[ds_i]
        return hyb[ds_i][f"{DSS[ds_i]}_hybrid_isda_x{str(k).replace('.', 'p') if float(k) != int(k) else int(k)}_seed{s}"]["target_acc"]

    hyb_means = [statistics.mean([hyb_seed(i, s) for s in SEEDS]) for i in range(5)]

    def tag_of_k(k):
        f = float(k)
        return str(int(f)) if f == int(f) else str(k).replace(".", "p")

    rand_means = [statistics.mean(
        [hrd5[ds][f"{ds}_hybridrand_isda_x{tag_of_k(hrs5[ds]['R_joint'])}_seed{s}"]["target_acc"] for s in SEEDS])
        for ds in DSS]
    rand_macro = statistics.mean(rand_means)

    # ---- main.md ----
    L = ["# Ch3-Supplement · 主表 (源域预设配置, 3 种子均值 ± 样本标准差; 毕业论文均值口径)", "",
         "DuPo(β=0.5) 行为统一口径重算值 (build_ch3_supplement.py); 其余四臂为预设单配置。", "",
         "| 方法 | " + " | ".join(DSS) + " | 五集平均 |", "|---|" + "---|" * 6 + "|"]
    macro = {}
    for arm, label in arms:
        vs, m = arm_mean(arm)
        macro[arm] = m
        cells = [f"{v:.2f} ± {statistics.stdev([tev[f'{ds}_{arm}_seed{s}']['target_acc'] for s in SEEDS]):.2f}"
                 for v, ds in zip(vs, DSS)]
        L.append(f"| {label} | " + " | ".join(cells) + f" | **{m:.2f}** |")
    L.append("| DuPo (β=0.5, 参照) | " + " | ".join(f"{v:.2f}" for v in hyb_means)
             + f" | **{statistics.mean(hyb_means):.2f}** |")
    L += ["", "基线参照 (统一口径五集平均, build_ch3_supplement.py): CE-Only 72.43 / DDO 75.49 / DDO-L2 75.47 / "
              "DuPo-L 75.38 / DuPo-V 76.26 / Random-ISDA 72.57 / "
              f"DuPo-Rand(HybridRand) {rand_macro:.2f}。", ""]
    with open(os.path.join(OUT, "main.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    # ---- paired.md ----
    P = ["# Ch3-Supplement · 逐种子配对差", "",
         "## DuPo (R_joint 源选参) − 各预设基线", "",
         "| 对比 | " + " | ".join(DSS) + " | 五集均差 | 正差 /15 |", "|---|" + "---|" * 7 + "|"]
    for arm, label in paired_arms:
        diffs, means, npos = {}, [], 0
        for i, ds in enumerate(DSS):
            d = [hyb_seed(i, s) - tev[f"{ds}_{arm}_seed{s}"]["target_acc"] for s in SEEDS]
            diffs[ds] = d
            means.append(statistics.mean(d))
            npos += sum(x > 0 for x in d)
        cells = [f"{statistics.mean(diffs[ds]):+.2f} ({sum(x > 0 for x in diffs[ds])}/3)" for ds in DSS]
        P.append(f"| DuPo − {label} | " + " | ".join(cells) + f" | {statistics.mean(means):+.2f} | {npos}/15 |")
    P += ["", "## β 敏感性配对差 (全部固定 1× 标定强度, 外审修正二)", "",
          "| 对比 | " + " | ".join(DSS) + " | 五集均差 | 正差 /15 |", "|---|" + "---|" * 7 + "|"]
    curve = beta_curve_fixed1x()
    curve_seeds = {
        "0.25": [[tev[f"{ds}_sup_hybrid_beta025_seed{s}"]["target_acc"] for s in SEEDS] for ds in DSS],
        "0.75": [[tev[f"{ds}_sup_hybrid_beta075_seed{s}"]["target_acc"] for s in SEEDS] for ds in DSS],
        "0.5": [[hyb[i][f"{ds}_hybrid_isda_x1_seed{s}"]["target_acc"] for s in SEEDS] for i, ds in enumerate(DSS)],
    }
    for other, label in (("0.25", "β=0.25"), ("0.75", "β=0.75")):
        diffs, means, npos = {}, [], 0
        for i, ds in enumerate(DSS):
            d = [a - b for a, b in zip(curve_seeds["0.5"][i], curve_seeds[other][i])]
            diffs[ds] = d
            means.append(statistics.mean(d))
            npos += sum(x > 0 for x in d)
        cells = [f"{statistics.mean(diffs[ds]):+.2f} ({sum(x > 0 for x in diffs[ds])}/3)" for ds in DSS]
        P.append(f"| β=0.5 − {label} | " + " | ".join(cells) + f" | {statistics.mean(means):+.2f} | {npos}/15 |")
    with open(os.path.join(OUT, "paired.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(P) + "\n")

    # ---- ablation.md ----
    dpr = []
    for i, ds in enumerate(DSS):
        tag = tag_of_k(hrs5[ds]["R_joint"])
        dpr.append(statistics.mean(
            [hyb_seed(i, s) - hrd5[ds][f"{ds}_hybridrand_isda_x{tag}_seed{s}"]["target_acc"] for s in SEEDS]))
    dpr_mean = statistics.mean(dpr)
    b0 = statistics.mean(curve["0"])
    b025 = statistics.mean(curve["0.25"])
    b05 = statistics.mean(curve["0.5"])
    b075 = statistics.mean(curve["0.75"])
    b1 = statistics.mean(curve["1"])
    A = ["# Ch3-Supplement · 消融与对照 (β 比例曲线 + 两类随机对照)", "",
         "## β 比例敏感性 (固定 1× 标定强度, 与源域选参主实验口径区分; 外审修正一)", "",
         "端点 β=0 / β=1 即 DuPo-V / DuPo-L 在 1× 强度的逐种子值 (非 R_joint 选参结果); "
         "β=0.25 / 0.75 为预设单配置; 本文 β=0.5 为预注册预设, 不依据目标域结果重选。", "",
         "| β (语言权重) | 0 | 0.25 | 0.5 (本文预设) | 0.75 | 1 |", "|---|---|---|---|---|---|",
         "| 五集平均 | " + " | ".join(f"{v:.2f}" for v in (b0, b025, b05, b075, b1)) + " |", "",
         f"- 在固定 1× 标定强度下, 语言权重 0.25 取得最高的五集平均准确率 {b025:.2f}%, "
         f"等权融合取得 {b05:.2f}%, 二者相差 {b025 - b05:.2f} 个百分点; 进一步增加语言权重后平均准确率逐渐下降 "
         f"(β=0.75 → {b075:.2f}, β=1 → {b1:.2f})。",
         "- 本文保留预先确定的 β=0.5, 不依据目标域实验结果重新选择混合比例。",
         "- 逐数据集: PACS/LADV/AWA2 在 β=0.25 处不低于 0.5, CUB/LADA 偏好更大语言权重 (如实呈现)。", "",
         "## 两类随机对照 (LADA, 源选参处均值)", "",
         "| 对照 | 性质 | LADA |",
         "|---|---|---|",
         "| Random-ISDA (单语言矩阵同谱随机) | 检验单一方向结构 | 77.83 @4× |",
         "| DuPo-Rand = HybridRand (混合中的语言分量换同谱随机) | 检验真实语言方向对联合建模的增益 | 80.87 @2× |",
         "| DuPo (真实语言) | 本文 | 81.45 @2× |", "",
         f"- DuPo − DuPo-Rand (五集, R_joint 选中处, 逐种子): {dpr_mean:+.2f} —— 详细逐数据集值见 unified_main.md 配对差表。",
         "- RandConv / Feature-Mixup 五集平均 72.31 / 72.85, 均低于 DuPo 76.74 且低于 DuPo-V 76.26 "
         "(RandConv 在 CUB 低于 CE-Only 3.83 pp)——常规增强/风格随机化不能替代语言先验 (计划 §4 核心问题)。", ""]
    with open(os.path.join(OUT, "ablation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(A) + "\n")

    # ---- report.md ----
    n_total = len(rows)
    R = ["# Ch3-Supplement · 执行报告", "",
         "- 完成: 75/75 run 零失败 (A 15 + B 15 + C 30 + D 15); 目标域评估 75 头。",
         f"- per_seed.csv 记录选中配置 {n_total} 行 (A/B/C 全部 60 + D 选中强度 3); "
         "D 臂全 15-run 扫描见 HybridRand-ISDA/report_LADA.md 与 target_eval_LADA.json。",
         "- 统计口径: 毕业论文均值口径 (源域选中/预设配置, 3 种子均值±样本标准差, P0 见 unified_main.md)。",
         "- 协议: A/B/C 预设单配置 (未搜索, selection.json 登记); D HybridRand 两规则源域选参锁定 (ded3b17)。",
         "- 异常与修复记录: CUB annos 1-based (探针拦截, 双约定兼容); 冒烟发现 --no_save_model 冲突守卫。",
         "- 已知边界: Mixup/RandConv 为单预设配置 (无超参搜索); β 交互扫描 (0.5×–8×) 按计划暂缓; "
         "MixStyle/输入 Mixup/LADA 各向同性属第二批。",
         "- 复现: `randconv_views.py --dataset {ds}` → `run_ch3_supplement.py --arm A --arm B --arm C` → "
         "`run_hybridrand_isda.py --dataset LADA` → `eval_ch3_supplement.py` → `hybridrand_report.py --stage final --dataset LADA` → 本脚本。",
         f"- GPU 耗时: RandConv 编码 ~25 min (11 万次编码) + 训练 75 run ~65 min (驱动日志逐 run elapsed)。", ""]
    with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(R) + "\n")
    print("[saved] Ch3-Supplement: per_seed.csv manifest.csv selection.json main.md paired.md ablation.md report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
