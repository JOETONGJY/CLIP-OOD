# -*- coding: utf-8 -*-
"""Ch4-Supplement Task A: 双路融合权重敏感性 (P0; 事后分析, 不改变默认配置)。

设计 (任务书 §Task A):
  s_alpha = alpha * s_o + (1 - alpha) * s_a
  s_o = 原始概念角度路的标准化得分 = unit_scores(joint.angular(N(r - center)))
  s_a = 适配概念距离路的标准化得分 = unit_scores(joint.discriminant(c))
  alpha 扫描 {0.0, 0.1, ..., 1.0}; alpha=0.5 即正式 X3。

纪律:
  - 每个 (ds, seed) 只拟合一次 ReferenceHead(control='paired', 与正式配置相同),
    11 个 alpha 全部从同一对标准化得分后处理得到 —— 不逐 alpha 重复拟合。
  - 一致性断言 (任何一条失败即中止、不写产物):
      A1) alpha=0.5 的逐样本 argmax 与官方 joint(r, c) 前向逐位相同 (同一数学);
      A2) alpha=1 (仅角度路) 的逐种子域均值 与 reference_summary.json 的 paired_angle 一致 (<1e-8);
      A3) alpha=0 (仅距离路) 与 reference_summary 的 paired_disc 一致 (<1e-8)。
  - 这是事后敏感性分析: 无论哪个 alpha 更高, 默认 0.5 保持不变; 各数据集最优 alpha
    仅作描述性记录 (禁止用于选参)。

复用: run_ch4_candidates.projectors (检查点/Adapter 还原) + probe_concept_metric.embeddings
(AWA2 按 cp936 读概念表) + model/reference_head.ReferenceHead。
数据准备与 run_joint_readout.evaluate 逐行同构 (clean + aug_feats 原始顺序 + 目标域)。

规模: 6 数据集 x 5 seeds x 11 alpha x (clean+7视图+目标域) 评估。
输出: experiment_results/Ch4-Supplement/A_fusion_weight/{results.json, per_seed.csv, summary.md}
      (任一输出文件已存在即拒绝启动 —— 中途失败后重跑需先手动清理已写文件)。
运行: D:/anaconda3/envs/trl4060/python.exe ch4_supp_a_fusion.py [--allow_shared_gpu]
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = os.path.join("experiment_results", "Ch4-Supplement", "A_fusion_weight")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA", "OfficeHome"]
SEEDS = [1, 2, 3, 4, 5]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TOL_REF = 1e-8


def gpu_context(allow_shared):
    def q(fields, kind):
        r = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader"],
                           capture_output=True, text=True)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]

    def is_own(ln):
        return ln.split(",")[0].strip() == str(os.getpid())

    listed = [ln for ln in q("pid,process_name,used_memory", "compute-apps") if not is_own(ln)]
    apps = [ln for ln in listed if "python" in ln.lower()]
    if apps and not allow_shared:
        print("拒绝启动: 同卡有其它 python 计算进程 ——\n  " + "\n  ".join(apps)
              + "\n(确要继续加 --allow_shared_gpu)")
        return None
    return {"other_python_compute_apps": apps, "gpu": q("name,memory.total", "gpu")}


def acc(scores, y):
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite fusion scores")
    return float((scores.argmax(1) == y).double().mean() * 100)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow_shared_gpu", action="store_true")
    a = ap.parse_args()
    if gpu_context(a.allow_shared_gpu) is None:
        return 2

    for fn in ("results.json", "per_seed.csv", "summary.md"):
        p = os.path.join(OUT_DIR, fn)
        if os.path.exists(p):
            print(f"拒绝启动: {p} 已存在")
            return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    from torch.nn import functional as F
    from model.concept_metric import unit_scores
    from model.reference_head import ReferenceHead
    from probe_concept_metric import DEVICE, embeddings, load
    from run_ch4_candidates import EXTRA, projectors
    from run_status import git_info

    with open(os.path.join("experiment_results", "reference_summary.json"), encoding="utf8") as f:
        ref = json.load(f)

    rows = []            # 逐 (ds, seed, split, alpha) 准确率
    dom = {}             # dom[alpha][ds] = [逐 seed 的目标域均值]
    src = {}             # src[alpha][ds] = [逐 seed 的源域均值 (clean 与 7 视图各半)]
    checks = {"A1_alpha05_matches_joint_forward": True,
              "A2_alpha1_vs_paired_angle": 0.0,
              "A3_alpha0_vs_paired_disc": 0.0}

    for ds in DSS:
        E = embeddings([ds])[ds]
        data = load(f"cache/{ds}_train_aug.pt")
        targets = {"original": load(f"cache/{ds}_target_test.pt")}
        for d in EXTRA.get(ds, ()):
            targets[d] = load(f"cache/{ds}_metric_{d}_v1.pt")
        domain_keys = ["original", *EXTRA.get(ds, ())]
        labels = data["labels"].long().to(DEVICE)
        for seed in SEEDS:
            head, project = projectors(ds, "I7ddo", seed, E)
            # 与 run_joint_readout.evaluate 逐行一致: tr/va 保持 CPU (特征缓存在 CPU,
            # cpu_tensor[cuda_index] 会 RuntimeError; 反方向 cuda_tensor[cpu_index] 才合法)
            tr, va = (torch.as_tensor(data["split"][s]).long()
                      for s in ("train_core", "heldout_val"))
            assert torch.equal(torch.cat((tr, va)).sort().values,
                               torch.arange(len(labels))), "invalid split"

            def pair(x):
                return F.normalize(x.float().to(DEVICE)) @ E.T, project(x)

            train, split_scores = [], {}
            for i, x in enumerate([data["clean_feats"], *data["aug_feats"].values()]):
                train.append(pair(x[tr]))
                split_scores["clean" if not i else f"view{i}"] = (*pair(x[va]), labels[va])
            for key, t in targets.items():
                split_scores[key] = (*pair(F.normalize(t["feats"].float())), t["labels"].to(DEVICE))

            raw_list, ada_list = zip(*train)
            y_tr = labels[tr]
            joint = ReferenceHead.fit(raw_list, ada_list, y_tr, control="paired")

            # 逐 split: 一次算出两路标准化得分, 11 个 alpha 后处理
            for key, (r, c, y) in split_scores.items():
                ang = unit_scores(joint.angular(F.normalize(r - joint.center, dim=-1)))
                disc = unit_scores(joint.discriminant(c))
                official = joint(r, c)                       # 官方 X3 前向 (alpha=0.5)
                for alpha in ALPHAS:
                    s = alpha * ang + (1.0 - alpha) * disc
                    rows.append({"ds": ds, "seed": seed, "split": key, "alpha": alpha,
                                 "acc": acc(s, y)})
                # A1: alpha=0.5 必须与官方前向逐样本一致 (0.5*x 在二进制浮点下精确, 两式逐位相同)
                if not torch.equal((0.5 * ang + 0.5 * disc).argmax(1), official.argmax(1)):
                    checks["A1_alpha05_matches_joint_forward"] = False
            # 逐 seed 的域均值 / 源域均值
            by_split = {}
            for q_ in rows[-len(ALPHAS) * len(split_scores):]:
                by_split.setdefault(q_["alpha"], {})[q_["split"]] = q_["acc"]
            for alpha in ALPHAS:
                dom.setdefault(alpha, {}).setdefault(ds, []).append(
                    statistics.mean(by_split[alpha][k] for k in domain_keys))
                src.setdefault(alpha, {}).setdefault(ds, []).append(
                    0.5 * (by_split[alpha]["clean"]
                           + statistics.mean(v for k, v in by_split[alpha].items()
                                             if k.startswith("view"))))
            print(f"[A] {ds} seed{seed}: a0.5={dom[0.5][ds][-1]:.2f} "
                  f"a1={dom[1.0][ds][-1]:.2f} a0={dom[0.0][ds][-1]:.2f}", flush=True)
        del head, project

    # ---- A2/A3: 与 reference_summary 的单路锚点逐格比对 (逐种子域均值) ----
    for method, alpha, tag in (("paired_angle", 1.0, "A2_alpha1_vs_paired_angle"),
                               ("paired_disc", 0.0, "A3_alpha0_vs_paired_disc")):
        worst = 0.0
        for ds in DSS:
            assert len(dom[alpha][ds]) == len(ref[method][ds]) == len(SEEDS), \
                f"种子数不一致: {method}/{ds} ({len(dom[alpha][ds])} vs {len(ref[method][ds])})"
            for x, y in zip(dom[alpha][ds], ref[method][ds]):
                worst = max(worst, abs(x - y))
        checks[tag] = worst
    ok = (checks["A1_alpha05_matches_joint_forward"] is True
          and checks["A2_alpha1_vs_paired_angle"] <= TOL_REF
          and checks["A3_alpha0_vs_paired_disc"] <= TOL_REF)
    if not ok:
        print(f"[A] 一致性断言失败: {checks} —— 不写产物")
        return 1

    # ---- 汇总: 宏平均曲线 + 任务书要求的差值 ----
    macro = {alpha: statistics.mean(statistics.mean(v) for v in dom[alpha].values())
             for alpha in ALPHAS}
    best_alpha = max(macro, key=lambda k: (macro[k], -k))
    grid_03_07 = [alpha for alpha in ALPHAS if 0.3 - 1e-12 <= alpha <= 0.7 + 1e-12]
    summary = {
        "macro_curve": {f"{a:g}": macro[a] for a in ALPHAS},
        "default_minus_endpoints": {
            "minus_alpha1_only_angular": macro[0.5] - macro[1.0],
            "minus_alpha0_only_disc": macro[0.5] - macro[0.0]},
        "default_minus_best": {"best_alpha": best_alpha,
                               "delta": macro[0.5] - macro[best_alpha]},
        "range_03_07": {"alphas": grid_03_07,
                        "macro_min": min(macro[a] for a in grid_03_07),
                        "macro_max": max(macro[a] for a in grid_03_07)},
        "per_dataset": {ds: {"best_alpha": max(dom.keys(), key=lambda k: (statistics.mean(dom[k][ds]), -k)),
                             "macro_curve": {f"{a:g}": statistics.mean(dom[a][ds]) for a in ALPHAS}}
                        for ds in DSS},
    }
    # 配对差 (逐种子, alpha=0.5 相对两端点)
    paired = {}
    for tag, alpha in (("vs_alpha1", 1.0), ("vs_alpha0", 0.0)):
        diffs = [x - y for ds in DSS for x, y in zip(dom[0.5][ds], dom[alpha][ds])]
        paired[tag] = {"n_pairs": len(diffs), "n_pos": sum(d > 0 for d in diffs),
                       "n_tie": sum(d == 0 for d in diffs), "n_neg": sum(d < 0 for d in diffs),
                       "mean": statistics.mean(diffs)}

    with open(os.path.join(OUT_DIR, "results.json"), "x", encoding="utf8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
                   "note": "事后敏感性分析 (探索性): 默认 alpha=0.5 保持不变; 各数据集最优 alpha 仅描述性记录",
                   "alphas": ALPHAS, "consistency_checks": checks, "tolerance_vs_ref": TOL_REF,
                   "rows": rows, "per_seed_domain_mean": {f"{a:g}": dom[a] for a in ALPHAS},
                   "per_seed_source_mean": {f"{a:g}": src[a] for a in ALPHAS},
                   "summary": summary, "paired_counts": paired}, f, indent=2)
    with open(os.path.join(OUT_DIR, "per_seed.csv"), "x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alpha", "ds", "seed", "target_domain_mean", "source_mean"])
        for alpha in ALPHAS:
            for i, ds in enumerate(DSS):
                for s_i, seed in enumerate(SEEDS):
                    w.writerow([alpha, ds, seed, dom[alpha][ds][s_i], src[alpha][ds][s_i]])

    L = ["# Task A: 双路融合权重敏感性 (alpha 扫描; 事后分析)", "",
         f"- 一致性断言: alpha=0.5 与官方前向逐样本一致 = {checks['A1_alpha05_matches_joint_forward']}; "
         f"alpha=1/0 与 reference_summary 的 paired_angle/paired_disc 最大偏差 "
         f"{checks['A2_alpha1_vs_paired_angle']:.2e} / {checks['A3_alpha0_vs_paired_disc']:.2e} (容差 {TOL_REF:g})。", "",
         "| alpha | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 (默认) | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 |",
         "|---|" + "---:|" * 11]
    L.append("| 六集宏平均 | " + " | ".join(f"{macro[a]:.2f}" for a in ALPHAS) + " |")
    L.append("")
    L.append(f"- 默认 0.5 − 仅角度路(1.0): {summary['default_minus_endpoints']['minus_alpha1_only_angular']:+.2f} pp; "
             f"默认 0.5 − 仅距离路(0.0): {summary['default_minus_endpoints']['minus_alpha0_only_disc']:+.2f} pp。")
    L.append(f"- 扫描最高: alpha={best_alpha:g} ({macro[best_alpha]:.2f}); 默认 0.5 相对最高 {summary['default_minus_best']['delta']:+.2f} pp。")
    L.append(f"- alpha∈[0.3,0.7] 宏平均范围: [{summary['range_03_07']['macro_min']:.2f}, {summary['range_03_07']['macro_max']:.2f}]。")
    L.append(f"- 配对 (逐种子 30 对): 0.5 vs 1.0 正/平/负 = {paired['vs_alpha1']['n_pos']}/{paired['vs_alpha1']['n_tie']}/{paired['vs_alpha1']['n_neg']}; "
             f"0.5 vs 0.0 = {paired['vs_alpha0']['n_pos']}/{paired['vs_alpha0']['n_tie']}/{paired['vs_alpha0']['n_neg']}。")
    L.append("")
    L.append("各数据集曲线 (目标域均值, 逐 seed 平均; **最优 alpha 仅为事后描述, 不用于选参**):")
    L.append("")
    L.append("| 数据集 | " + " | ".join(f"{a:g}" for a in ALPHAS) + " | 事后最优 |")
    L.append("|---|" + "---:|" * (len(ALPHAS) + 1))
    for ds in DSS:
        cur = summary["per_dataset"][ds]
        L.append(f"| {ds} | " + " | ".join(f"{cur['macro_curve'][f'{a:g}']:.2f}" for a in ALPHAS)
                 + f" | {cur['best_alpha']:g} |")
    with open(os.path.join(OUT_DIR, "summary.md"), "x", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")

    print(f"\n[A] 宏平均: " + " ".join(f"{a:g}:{macro[a]:.2f}" for a in ALPHAS))
    print(f"[A] 默认0.5 相对最高(alpha={best_alpha:g}) {summary['default_minus_best']['delta']:+.3f} pp; "
          f"一致性断言全部通过 -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
