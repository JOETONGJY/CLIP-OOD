# -*- coding: utf-8 -*-
"""Ch4-Supplement 前置闸门: 默认 X3 配置复现检查 (任务书 §3.4)。

不重新实现任何数学: 直接调用 run_joint_readout.evaluate 的原始代码路径
(同 r2 检查点 / 同 train_core-holdout 划分 / 同 ReferenceHead.fit 拟合 / 同目标域缓存),
六数据集 x 5 seeds 重算 6 个参照方法, 与两份权威来源双重比对:
  1) experiment_results/reference_summary.json  (逐种子域均值, 容差 1e-8)
  2) 任务书 §3.4 论文表 (宏平均, 容差 0.005 = 舍入范围)
偏差超出容差时 checks_passed=false, 拒绝继续大规模补充实验。

方法映射 (键名来自 run_joint_readout evaluate 输出):
  Free        -> free          (I7ddo 分类头读适配概念)
  X1 + Free   -> x1            (ConceptMetric paired 读适配概念)
  X3 Alone    -> paired_alone  (ReferenceHead 拟合 raw,raw, 两路都读原始概念; 确定性)
  X3 + Free   -> paired_free   (angular(raw) + disc(adapted); 确定性头 + 训练量)
  Clean Free  -> clean_free    (control=clean 拟合的双路)
  Pooled Free -> pooled_free   (control=pooled 拟合的双路)

只读检查点与缓存; 输出到 experiment_results/Ch4-Supplement/repro_default.json (已存在则拒绝)。
运行: D:/anaconda3/envs/trl4060/python.exe ch4_supp_repro.py [--allow_shared_gpu]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = os.path.join("experiment_results", "Ch4-Supplement")
OUT_PATH = os.path.join(OUT_DIR, "repro_default.json")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA", "OfficeHome"]
SEEDS = [1, 2, 3, 4, 5]
# 任务书 §3.4 的六集宏平均 (论文表, 舍入到两位)
PAPER = {"free": 78.64, "x1": 81.20, "paired_alone": 81.47,
         "paired_free": 82.33, "clean_free": 81.64, "pooled_free": 82.32}
PAPER_LABEL = {"free": "Free", "x1": "X1 + Free", "paired_alone": "X3 Alone",
               "paired_free": "X3 + Free", "clean_free": "Clean Free", "pooled_free": "Pooled Free"}
TOL_EXACT = 1e-8
TOL_PAPER = 0.005


def gpu_context(allow_shared):
    """与 bench_ch3_overhead 同款守卫: 同卡有其它 python 计算进程时拒绝启动。"""
    def q(fields, kind):
        r = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader"],
                           capture_output=True, text=True)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]

    def is_own(ln):
        return ln.split(",")[0].strip() == str(os.getpid())

    listed = [ln for ln in q("pid,process_name,used_memory", "compute-apps") if not is_own(ln)]
    apps = [ln for ln in listed if "python" in ln.lower()]
    if apps and not allow_shared:
        print("拒绝启动: 同卡有其它 python 计算进程, 计时/评估会被干扰 ——\n  " + "\n  ".join(apps)
              + "\n(确要继续加 --allow_shared_gpu)")
        return None
    return {"other_python_compute_apps": apps, "gpu": q("name,memory.total", "gpu")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow_shared_gpu", action="store_true")
    a = ap.parse_args()
    ROOT = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(ROOT, "run_joint_readout.py")):
        print("拒绝启动: 脚本目录异常 (找不到 run_joint_readout.py)")
        return 1
    if not os.path.isdir("cache"):
        print("拒绝启动: 请在仓库根目录运行 (当前工作目录下没有 cache/)")
        return 1
    ctx = gpu_context(a.allow_shared_gpu)
    if ctx is None:
        return 2

    os.makedirs(OUT_DIR, exist_ok=True)
    if os.path.exists(OUT_PATH):
        print(f"拒绝启动: {OUT_PATH} 已存在 (复现检查只跑一次; 确要重跑请换新文件名)")
        return 1

    # 延迟 import: 重库与 GPU 初始化放在守卫之后
    import torch
    from probe_concept_metric import DEVICE, embeddings, load
    from run_ch4_candidates import EXTRA
    from run_joint_readout import evaluate
    from run_status import git_info

    with open(os.path.join("experiment_results", "reference_summary.json"), encoding="utf8") as f:
        ref_summary = json.load(f)

    rows, per_method = [], {}
    t0_dss = []
    for ds in DSS:
        E = embeddings([ds])[ds]
        data = load(f"cache/{ds}_train_aug.pt")
        targets = {"original": load(f"cache/{ds}_target_test.pt")}
        for d in EXTRA.get(ds, ()):
            targets[d] = load(f"cache/{ds}_metric_{d}_v1.pt")
        domain_keys = ["original", *EXTRA.get(ds, ())]
        for seed in SEEDS:
            row = evaluate(data, ds, seed, E, targets, False, True)
            rows.append(row)
            for method in PAPER:
                dom_mean = statistics.mean(row["scores"][k][method] for k in domain_keys)
                per_method.setdefault(method, {}).setdefault(ds, []).append(dom_mean)
            free_clean = row["scores"]["clean"]["free"]
            print(f"[repro] {ds} seed{seed}: clean free {free_clean:.2f}", flush=True)
        t0_dss.append(ds)

    # ---- 比对 1: 逐种子域均值 vs reference_summary.json (权威原始值) ----
    exact = {}
    worst_exact = 0.0
    for method, by_ds in per_method.items():
        if method not in ref_summary:
            exact[method] = {"missing_in_ref": True}
            worst_exact = float("inf")
            continue
        per_ds = {}
        for ds, vals in by_ds.items():
            ref_vals = ref_summary[method][ds]
            assert len(vals) == len(ref_vals) == len(SEEDS), \
                f"种子数不一致: {method}/{ds} ({len(vals)} vs {len(ref_vals)})"
            diffs = [abs(x - y) for x, y in zip(vals, ref_vals)]
            worst = max(diffs)
            worst_exact = max(worst_exact, worst)
            per_ds[ds] = {"mine": vals, "ref": ref_vals, "max_abs_diff": worst}
        exact[method] = per_ds
    # ---- 比对 2: 宏平均 vs 论文表 (§3.4) ----
    macro = {}
    paper_ok = True
    for method, by_ds in per_method.items():
        m = statistics.mean(statistics.mean(v) for v in by_ds.values())
        macro[method] = m
        ok = abs(m - PAPER[method]) <= TOL_PAPER
        paper_ok &= ok
    checks_passed = (worst_exact <= TOL_EXACT) and paper_ok

    out = {"created": __import__("time").strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
           "device": DEVICE, "environment": ctx, "datasets": DSS, "seeds": SEEDS,
           "method_map": PAPER_LABEL,
           "tolerances": {"exact_vs_reference_summary": TOL_EXACT, "macro_vs_paper": TOL_PAPER},
           "rows": [{"ds": r["ds"], "seed": r["seed"], "scores": r["scores"]} for r in rows],
           "per_seed_domain_mean": per_method,
           "exact_check": exact, "worst_exact_abs_diff": worst_exact,
           "macro": macro,
           "paper_check": {m: {"mine": macro[m], "paper": PAPER[m],
                               "abs_diff": abs(macro[m] - PAPER[m])} for m in PAPER},
           "checks_passed": checks_passed}
    with open(OUT_PATH, "x", encoding="utf8") as f:
        json.dump(out, f, indent=2)

    print("\n==== 宏平均比对 (论文 §3.4 表) ====")
    for m in PAPER:
        flag = "OK " if abs(macro[m] - PAPER[m]) <= TOL_PAPER else "BAD"
        print(f"  [{flag}] {PAPER_LABEL[m]:<12} 复算 {macro[m]:.4f} / 论文 {PAPER[m]:.2f}")
    print(f"\n逐种子比对 reference_summary: 最大绝对差 {worst_exact:.3e} (容差 {TOL_EXACT:g})")
    print(f"REPRO: {'PASS' if checks_passed else 'FAIL'}  -> {OUT_PATH}")
    return 0 if checks_passed else 1


if __name__ == "__main__":
    sys.exit(main())
