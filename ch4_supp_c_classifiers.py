# -*- coding: utf-8 -*-
"""Ch4-Supplement Task C: 统一分类头对比 (P0 重点; 复用优先, 新头仅 C6/C7 与可选 learned 臂)。

方法表 (全部在适配概念上, 除 C8 的角度路读原始概念; 训练信息统一 = train_core 的
干净 + 7 增强视图; 评估 = 目标域 + 源域 split, 与 Task A/B 同一数据准备):

  C0 Original Free Head   I7ddo 分类头读适配概念          (= reference_summary 的 free)
  C1 Nearest Class Mean   ConceptMetric(mode='centroid') alone
  C2 Cosine Prototype     ch4_candidates.prototype_heads 的 raw_mean
  C3 Ridge                ch4_candidates.fit('ridge', ...) (clean+views 联合拟合, 同 v1 协议)
  C4 GDA/LDA              ConceptMetric(mode='lda') alone
  C5 X1                   ConceptMetric(mode='paired') alone  (= reference_summary 的 x1)
  C6 Concat + Ridge       [新] concat(normalize(r-mean_r), normalize(c-mean_a)) 后同一 ridge 配方
  C7 Dual Ridge Fusion    [新] 两路各自 ridge, unit_scores 后等权融合 (X3 融合规则 + 普通判别头)
  C8 X3 + Free            官方 ReferenceHead(control='paired') (= reference_summary 的 paired_free)
  可选 learned            ldc / dsal / proker / cbm (ch4_candidates, epochs=24/width=512, 同 v1 协议;
                          seeds 1-3 与 ch4_candidates_v1 同源, 4-5 为本轮新跑)

交叉核对 (任何一条失败 => 不写产物, 退出码 1; 容差 1e-8):
  X1) C0/C5/C8 的逐种子目标域均值 vs reference_summary.json 的 free/x1/paired_free (5 seeds)
  X2) C3 的逐 split 目标域值 vs ch4_candidates_v1.json (I7ddo, seeds 1-3) 的 'ridge'
  X3) C2 vs ch4_compare_v1.json (I7ddo, seeds 1-3) 的 'raw_mean'
  X4) C1/C4 vs concept_metric_v1(+pacs/officehome_extra).json (I7ddo, seeds 1-3) 的
      'centroid_alone' / 'lda_alone' (逐目标域)

输出: experiment_results/Ch4-Supplement/C_classifier_comparison/{results.json, per_seed.csv,
      summary.md} (任一已存在即拒绝启动)。
运行: D:/anaconda3/envs/trl4060/python.exe ch4_supp_c_classifiers.py [--allow_shared_gpu]
      [--no_learned]   (跳过 ldc/dsal/proker/cbm 的 seeds 4-5 补跑)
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

OUT_DIR = os.path.join("experiment_results", "Ch4-Supplement", "C_classifier_comparison")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA", "OfficeHome"]
SEEDS = [1, 2, 3, 4, 5]
CORE = ["C0_free", "C1_ncm", "C2_cos_proto", "C3_ridge", "C4_lda", "C5_x1",
        "C6_concat_ridge", "C7_dual_ridge", "C8_x3_free"]
LEARNED = ["ldc", "dsal", "proker", "cbm"]
LEARNED_KEY = {"ldc": "ldc", "dsal": "dsal", "proker": "proker", "cbm": "cbm"}
TOL = 1e-8
DOMAINS = {"PACS": ["cartoon", "sketch"], "OfficeHome": ["Clipart", "Product"]}
CORE_KEY_MAP = {"C0_free": "free", "C5_x1": "x1", "C8_x3_free": "paired_free"}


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
        raise ValueError("non-finite classifier scores")
    return float((scores.argmax(1) == y).double().mean() * 100)


def load_reference_maps():
    """交叉核对底账: 返回 (ref_summary, cand_v1, compare_v1, metric_map)。
    metric_map: {(ds, domain): {seed: {'centroid_alone':…, 'lda_alone':…}}} (arm=I7ddo, seeds 1-3)。"""
    with open("experiment_results/reference_summary.json", encoding="utf8") as f:
        ref = json.load(f)
    with open("experiment_results/ch4_candidates_v1.json", encoding="utf8") as f:
        cand = json.load(f)
    with open("experiment_results/ch4_compare_v1.json", encoding="utf8") as f:
        comp = json.load(f)
    metric = {}
    for fn in ("concept_metric_v1.json", "concept_metric_pacs_extra.json",
               "concept_metric_officehome_extra.json"):
        with open(f"experiment_results/{fn}", encoding="utf8") as f:
            for r in json.load(f):
                if r.get("arm") != "I7ddo":
                    continue
                key = (r["dataset"], r.get("domain", "original"))
                metric.setdefault(key, {}).setdefault(
                    r["seed"], {})["centroid_alone"] = r["target"]["centroid_alone"]
                metric[key][r["seed"]]["lda_alone"] = r["target"]["lda_alone"]
    return ref, cand, comp, metric


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow_shared_gpu", action="store_true")
    ap.add_argument("--no_learned", action="store_true")
    a = ap.parse_args()
    ROOT = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(ROOT, "run_joint_readout.py")):
        print("拒绝启动: 脚本目录异常")
        return 1
    if not os.path.isdir("cache"):
        print("拒绝启动: 请在仓库根目录运行 (当前工作目录下没有 cache/)")
        return 1
    if gpu_context(a.allow_shared_gpu) is None:
        return 2
    for fn in ("results.json", "per_seed.csv", "summary.md"):
        if os.path.exists(os.path.join(OUT_DIR, fn)):
            print(f"拒绝启动: {os.path.join(OUT_DIR, fn)} 已存在")
            return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    from torch.nn import functional as F
    from model.ch4_candidates import fit as cand_fit, prototype_heads, ridge
    from model.concept_metric import ConceptMetric, unit_scores
    from model.reference_head import ReferenceHead
    from probe_concept_metric import DEVICE, embeddings, load
    from run_ch4_candidates import EXTRA, projectors
    from run_status import git_info

    ref, cand_v1, comp_v1, metric_map = load_reference_maps()
    cand_rows = {(r["dataset"], r["arm"], r["seed"]): r["scores"] for r in cand_v1["rows"]}
    comp_rows = {(r["dataset"], r["arm"], r["seed"]): r["scores"] for r in comp_v1["rows"]}

    methods = CORE + ([] if a.no_learned else LEARNED)
    rows = []                   # {ds,seed,split,method,acc,reused}
    dom = {}                    # dom[method][ds] = [逐 seed 目标域均值]
    fail = []
    check_log = {"X1_vs_reference_summary": 0.0, "X2_c3_vs_candidates_v1": 0.0,
                 "X3_c2_vs_compare_v1": 0.0, "X4_c1c4_vs_concept_metric": 0.0}
    n_checks = {"X1": 0, "X2": 0, "X3": 0, "X4": 0}     # 实际触发的比对格数 (防静默跳过)

    for ds in DSS:
        E = embeddings([ds])[ds]
        data = load(f"cache/{ds}_train_aug.pt")
        targets = {"original": load(f"cache/{ds}_target_test.pt")}
        for d in EXTRA.get(ds, ()):
            targets[d] = load(f"cache/{ds}_metric_{d}_v1.pt")
        domain_keys = ["original", *EXTRA.get(ds, ())]
        labels = data["labels"].long().to(DEVICE)
        n_cls = int(labels.max().item()) + 1
        for seed in SEEDS:
            head, project = projectors(ds, "I7ddo", seed, E)
            tr, va = (torch.as_tensor(data["split"][s]).long()
                      for s in ("train_core", "heldout_val"))
            assert torch.equal(torch.cat((tr, va)).sort().values,
                               torch.arange(len(labels))), "invalid split"

            # 底账约定 (run_ch4_candidates.run / run_joint_readout.evaluate): 先投影全矩阵,
            # 再用 tr/va 索引 —— 消除"先索引后投影"在 PACS 上的 ~1e-6 逐位差 (边界样本
            # 假性失败风险); 目标域保持双重 normalize (与 reference_summary 的构造逐位一致)
            raw_full = F.normalize(data["clean_feats"].float().to(DEVICE)) @ E.T
            ada_full = project(data["clean_feats"].float().to(DEVICE))
            raw_views_full = [F.normalize(v.float().to(DEVICE)) @ E.T
                              for v in data["aug_feats"].values()]
            ada_views_full = [project(v.float().to(DEVICE)) for v in data["aug_feats"].values()]
            train = [(raw_full[tr], ada_full[tr])] + \
                [(rv[tr], av[tr]) for rv, av in zip(raw_views_full, ada_views_full)]
            split_scores = {}
            for i in range(len(data["aug_feats"]) + 1):
                rsrc = raw_full if i == 0 else raw_views_full[i - 1]
                asrc = ada_full if i == 0 else ada_views_full[i - 1]
                split_scores["clean" if i == 0 else f"view{i}"] = (rsrc[va], asrc[va],
                                                                   labels[va])
            for key, t in targets.items():
                split_scores[key] = (F.normalize(F.normalize(t["feats"].float().to(DEVICE))) @ E.T,
                                     project(F.normalize(t["feats"].float())),
                                     t["labels"].to(DEVICE))
            raw_list, ada_list = zip(*train)
            ada_views = list(ada_list)
            y_tr = labels[tr]

            # ---- 官方判别头 (全部复用现成实现) ----
            joint = ReferenceHead.fit(raw_list, ada_views, y_tr, control="paired")
            ncm = ConceptMetric.fit(ada_views[0], y_tr, n_cls, mode="centroid")
            lda = ConceptMetric.fit(ada_views[0], y_tr, n_cls, mode="lda")
            x1 = ConceptMetric.fit(ada_views[0], y_tr, n_cls, ada_views[1:], mode="paired")
            proto = prototype_heads(torch.stack(ada_views), y_tr)

            # ---- ridge 族特征 (mirror ch4_candidates.fit 的 features/labels 约定) ----
            mean_r = raw_list[0].mean(0)
            mean_a = ada_views[0].mean(0)
            A_t = [F.normalize(x - mean_r) for x in raw_list]        # clean + views
            C_t = [F.normalize(x - mean_a) for x in ada_views]
            Y = F.one_hot(y_tr, n_cls).float().repeat(len(A_t), 1)
            Y = Y - 1.0 / n_cls                                      # mirror analytic() 的标签编码
            X_c6 = torch.cat([torch.cat((at, ct), dim=1) for at, ct in zip(A_t, C_t)], dim=0)
            w_c6 = ridge(X_c6, Y)
            w_r = ridge(torch.cat(A_t, dim=0), Y)
            w_a = ridge(torch.cat(C_t, dim=0), Y)
            del X_c6

            # ---- 可选 learned (官方 cand_fit, 同 v1 协议) ----
            learned_models = {}
            if not a.no_learned:
                for kind in LEARNED:
                    learned_models[kind] = cand_fit(kind, ada_views[0], ada_views[1:],
                                                    y_tr, head, seed, epochs=24, width=512, align=1.0)
            # C3: 与 ch4_candidates_v1 完全同路径 (fit 内部对 clean+views 联合拟合), 拟合一次
            m3 = cand_fit("ridge", ada_views[0], ada_views[1:], y_tr, head, seed)

            per_method = {m: {} for m in methods}
            for key, (r, c, y) in split_scores.items():
                scores = {
                    "C0_free": head(c),
                    "C1_ncm": ncm(c),
                    "C2_cos_proto": proto(c)["raw_mean"],
                    "C3_ridge": m3(c)["ridge"],
                    "C4_lda": lda(c),
                    "C5_x1": x1(c),
                    "C8_x3_free": joint(r, c),
                }
                # ridge 族测试特征 (用 train 均值中心化, mirror ch4_candidates.features())
                r_n = F.normalize(r - mean_r)
                c_n = F.normalize(c - mean_a)
                # C6/C7 (新对照)
                scores["C6_concat_ridge"] = torch.cat((r_n, c_n), dim=1) @ w_c6
                scores["C7_dual_ridge"] = unit_scores(r_n @ w_r) + unit_scores(c_n @ w_a)
                for kind in learned_models:
                    scores[kind] = learned_models[kind](c)[LEARNED_KEY[kind]]
                for m in methods:
                    per_method[m][key] = acc(scores[m], y)
                # ---- 交叉核对 (逐 split, 只在对应种子; 实际触发格数入计数, 闸门处硬断言) ----
                if seed <= 3 and key in domain_keys:
                    row = cand_rows.get((ds, "I7ddo", seed))
                    if row is not None and key in row and "ridge" in row[key]:
                        d = abs(per_method["C3_ridge"][key] - row[key]["ridge"])
                        check_log["X2_c3_vs_candidates_v1"] = max(
                            check_log["X2_c3_vs_candidates_v1"], d)
                        n_checks["X2"] += 1
                    row = comp_rows.get((ds, "I7ddo", seed))
                    if row is not None and key in row and "raw_mean" in row[key]:
                        d = abs(per_method["C2_cos_proto"][key] - row[key]["raw_mean"])
                        check_log["X3_c2_vs_compare_v1"] = max(
                            check_log["X3_c2_vs_compare_v1"], d)
                        n_checks["X3"] += 1
                    mm = metric_map.get((ds, key), {}).get(seed)
                    if mm is not None:
                        # probe_concept_metric 存储时 round(...,5) —— 复算值同样舍入后比对
                        # (舍入后偏差实测恰为 0; 未舍入比对会在 1e-8 容差下假性失败)
                        d = abs(round(per_method["C1_ncm"][key], 5) - mm["centroid_alone"])
                        check_log["X4_c1c4_vs_concept_metric"] = max(
                            check_log["X4_c1c4_vs_concept_metric"], d)
                        n_checks["X4"] += 1
                        d = abs(round(per_method["C4_lda"][key], 5) - mm["lda_alone"])
                        check_log["X4_c1c4_vs_concept_metric"] = max(
                            check_log["X4_c1c4_vs_concept_metric"], d)
                        n_checks["X4"] += 1
            for m in methods:
                rows.append({"ds": ds, "seed": seed, "method": m,
                             "splits": dict(per_method[m])})
            # 逐方法逐 seed 目标域均值
            for m in methods:
                dom.setdefault(m, {}).setdefault(ds, []).append(
                    statistics.mean(per_method[m][k] for k in domain_keys))
            print(f"[C] {ds} seed{seed}: " + " ".join(
                f"{m}={dom[m][ds][-1]:.2f}" for m in CORE), flush=True)
        del head, project

    # ---- X1: C0/C5/C8 vs reference_summary (5 seeds) ----
    for m, key in (("C0_free", "free"), ("C5_x1", "x1"), ("C8_x3_free", "paired_free")):
        for ds in DSS:
            assert len(dom[m][ds]) == len(ref[key][ds]) == len(SEEDS), f"种子数不一致 {m}/{ds}"
            for x, y in zip(dom[m][ds], ref[key][ds]):
                check_log["X1_vs_reference_summary"] = max(
                    check_log["X1_vs_reference_summary"], abs(x - y))
                n_checks["X1"] += 1

    # 比对格数硬闸: 底账缺行时静默跳过会让闸门空转放行 (审查 P2)
    n_dom = sum(len(["original", *EXTRA.get(ds, ())]) for ds in DSS)
    n_x1_expect = len(CORE_KEY_MAP) * len(DSS) * len(SEEDS)
    n_x2x3_expect = n_dom * 3                                  # seeds 1-3
    if not (n_checks["X1"] == n_x1_expect and n_checks["X2"] == n_x2x3_expect
            and n_checks["X3"] == n_x2x3_expect and n_checks["X4"] == 2 * n_x2x3_expect):
        print(f"[C] 比对格数不足, 底账可能缺行 —— 不写产物: 期望 "
              f"X1={n_x1_expect} X2=X3={n_x2x3_expect} X4={2 * n_x2x3_expect}, "
              f"实际 {n_checks}")
        return 1

    worst = max(check_log.values())
    if worst > TOL:
        print(f"[C] 交叉核对失败: {check_log} (容差 {TOL:g}) —— 不写产物")
        return 1

    macro = {m: statistics.mean(statistics.mean(dom[m][ds]) for ds in DSS) for m in methods}
    non_x3 = [m for m in methods if m != "C8_x3_free"]
    best_other = max(non_x3, key=lambda m: macro[m])
    paired = {}
    for m in methods:
        if m == "C8_x3_free":
            continue
        diffs = [x - y for ds in DSS for x, y in zip(dom["C8_x3_free"][ds], dom[m][ds])]
        paired[m] = {"n_pairs": len(diffs), "n_pos": sum(d > 0 for d in diffs),
                     "n_tie": sum(d == 0 for d in diffs), "n_neg": sum(d < 0 for d in diffs),
                     "mean": statistics.mean(diffs)}

    with open(os.path.join(OUT_DIR, "results.json"), "x", encoding="utf8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
                   "note": "统一分类头对比; C0-C5/C8 全部复用官方实现; C6/C7 为新受控对照; "
                           "learned 臂 (ldc/dsal/proker/cbm) seeds 1-3 与 ch4_candidates_v1 同源, 4-5 新跑; "
                           "实现为原论文方法的简化变体时不得泛化为对原方法的结论",
                   "methods": methods, "method_notes": {
                       "C6": "输入 = concat(normalize(r-mean_r), normalize(c-mean_a)); ridge 配方与 C3 同一 "
                             "(ch4_candidates.ridge, clean+views 联合拟合, 标签 one-hot 减 1/C)",
                       "C7": "两路各自 ridge (同一配方), unit_scores 后等权融合 —— X3 的融合规则 + 普通判别头"},
                   "cross_checks": {**check_log, "tolerance": TOL, "n_checks": n_checks,
                                    "x4_rounding": "复算值 round(...,5) 后比对 (底账以 5 位小数存储)"},
                   "reused": {"C0/C5/C8": "reference_summary.json (free/x1/paired_free), 已逐位复现",
                              "C3_seeds123": "ch4_candidates_v1.json", "C2_seeds123": "ch4_compare_v1.json",
                              "C1/C4_seeds123": "concept_metric_v1(+extras).json (5 位小数舍入口径)"},
                   "learned_note": "learned 臂 (ldc/dsal/proker/cbm) 全部 5 seeds 为同协议重训 "
                                   "(代码与 v1 相同; 非读取 v1 存值)",
                   "rows": rows, "per_seed_domain_mean": {m: dom[m] for m in methods},
                   "macro": macro, "best_non_x3": {"method": best_other, "macro": macro[best_other]},
                   "paired_C8_minus_method": paired}, f, indent=2)
    with open(os.path.join(OUT_DIR, "per_seed.csv"), "x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "ds", "seed", "target_domain_mean"])
        for m in methods:
            for i, ds in enumerate(DSS):
                for s_i, seed in enumerate(SEEDS):
                    w.writerow([m, ds, seed, dom[m][ds][s_i]])

    L = ["# Task C: 统一分类头对比 (目标域域均值, 逐 seed 平均; 全部同一检查点/划分/协议)", "",
         f"- 交叉核对全部通过 (最大偏差 {worst:.2e} < {TOL:g}): "
         "C0/C5/C8≡reference_summary; C3≡candidates_v1(s1-3); C2≡compare_v1(s1-3); "
         "C1/C4≡concept_metric(s1-3)。", "",
         "| 方法 | " + " | ".join(DSS) + " | 六集宏平均 | X3−方法 (30 对; 正/平/负) |",
         "|---|" + "---:|" * (len(DSS) + 2)]
    label = {"C0_free": "C0 Free Head", "C1_ncm": "C1 Nearest Class Mean",
             "C2_cos_proto": "C2 Cosine Prototype", "C3_ridge": "C3 Ridge",
             "C4_lda": "C4 GDA/LDA", "C5_x1": "C5 X1",
             "C6_concat_ridge": "C6 Concat+Ridge", "C7_dual_ridge": "C7 Dual Ridge Fusion",
             "C8_x3_free": "C8 X3 + Free (本文)",
             "ldc": "LDC (实现变体)", "dsal": "DS-AL (实现变体)",
             "proker": "ProKeR (实现变体)", "cbm": "CBM-MLP (实现变体)"}
    for m in methods:
        p = paired.get(m)
        ptxt = "—" if p is None else f"{p['mean']:+.2f} ({p['n_pos']}/{p['n_tie']}/{p['n_neg']})"
        name = label.get(m, m)
        if m == best_other:
            name += " ←最强非 X3"
        if m in ("C6_concat_ridge", "C7_dual_ridge"):
            name += " ←新对照"
        L.append(f"| {name} | " + " | ".join(f"{statistics.mean(dom[m][ds]):.2f}" for ds in DSS)
                 + f" | **{macro[m]:.2f}** | {ptxt} |")
    L += ["", f"- **X3 相对最强非 X3 方法 ({label.get(best_other, best_other)})**: "
              f"{paired[best_other]['mean']:+.2f} pp ({paired[best_other]['n_pos']}/"
              f"{paired[best_other]['n_pos'] + paired[best_other]['n_tie'] + paired[best_other]['n_neg']} 正)。",
          f"- X3 − C6 (Concat+Ridge): {paired['C6_concat_ridge']['mean']:+.2f} pp; "
          f"X3 − C7 (Dual Ridge Fusion): {paired['C7_dual_ridge']['mean']:+.2f} pp "
          "—— 检验'简单拼接'与'普通双路融合'能否复现 X3。", "",
          "边界: learned 臂为对应外部方法的实现变体 (24 epoch 小 MLP), 不能泛化为对原论文完整方法的结论; "
          "C6/C7 为新构造对照, 其超参未做搜索 (与 X3 无超参搜索对齐)。", ""]
    with open(os.path.join(OUT_DIR, "summary.md"), "x", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")

    print(f"\n[C] 宏平均: " + " ".join(f"{m}:{macro[m]:.2f}" for m in methods))
    print(f"[C] 最强非 X3 = {best_other} ({macro[best_other]:.2f}); "
          f"X3−C6 {paired['C6_concat_ridge']['mean']:+.2f}; X3−C7 {paired['C7_dual_ridge']['mean']:+.2f}; "
          f"交叉核对最大偏差 {worst:.2e} -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
