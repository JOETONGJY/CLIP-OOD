"""§2w 解除静音初始化消融 (外审批准的最后机制验证; 8 runs; 冻结协议)。

仅改门控初始值 g0=-2 (sigmoid≈0.119), W2 零初始化与其余结构/超参一律不动:
  {Capacity, CDG, MPG K=4, VTJ} × {CUB, PACS} × seed1 × 100 epochs, main_knowledge.py。

预注册止损 (外审 2.3):
  某知识模块相对 Capacity 在至少一个数据集 +0.5pp 以上, 且另一数据集负退化 ≤0.2pp
  ⇒ 允许该模块扩 seed2/3; 否则知识模块族正式归档, 不再扩大实验。
  本消融是机制诊断, 不是对当前负结果的推翻。

用法: python run_gate_ablation.py [--datasets CUB,PACS] [--dry_run]
"""
import argparse
import json
import os
import subprocess
import sys
import time

from run_knowledge_matrix import artifacts, existing_artifacts, val_eq

PY = sys.executable
CLIP = "ViT-L/14"
GATE_INIT = -2.0

CONFIGS = [  # (tag, knowledge_type, knowledge_k)
    ("G2Kcapacity_aug", "capacity", None),
    ("G2Kcdg_aug", "cdg", None),
    ("G2Kmpg4_aug", "mpg", 4),
    ("G2Kvtj_aug", "vtj", None),
]

EXPECTED = {"epochs": 100, "batch_size": 128, "alpha": 1, "beta": 0, "tau": 0.8,
            "protect_k": 0, "weight_mode": "none", "lambda_aug_ce": 0.5,
            "target_eval": "none", "CBM_type": "clip_cbm_subspace",
            "ch4_mode": "headonly", "adapter_rank": 32, "gate_init": GATE_INIT}


def git_clean_or_die():
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                         capture_output=True, text=True).stdout.strip()
    if out:
        print(f"[ablation] 工作区存在未提交修改, 拒绝执行 (证据须绑定干净版本):\n{out}", flush=True)
        sys.exit(2)


def build_runs(datasets, seed=1):
    runs = []
    for ds in datasets:
        common = ["--dataset", ds, "--batch_size", "128", "--epochs", "100",
                  "--alpha", "1", "--beta", "0", "--tau", "0.8", "--protect_k", "0",
                  "--weight_mode", "none", "--gate_init", str(GATE_INIT),
                  "--train_subset_cache", f"cache/{ds}_train_aug.pt",
                  "--source_val_cache", f"cache/{ds}_train_aug.pt",
                  "--aug_subspace_file", f"cache/aug_subspace_{ds}_traincore.pt",
                  "--target_eval", "none", "--lambda_aug_ce", "0.5",
                  "--no_legacy_ckpt", "--save_head", "--CLIP_type", CLIP,
                  "--CBM_type", "clip_cbm_subspace", "--ch4_mode", "headonly",
                  "--seed", str(seed)]
        for tag, kt, k in CONFIGS:
            cmd = [PY, "-u", "main_knowledge.py", *common,
                   "--knowledge_type", kt, "--run_tag", tag]
            if k is not None:
                cmd += ["--knowledge_k", str(k)]
            runs.append((f"{ds}_{tag}_seed{seed}", cmd, kt, k))
    return runs


def check_run(name, kt, k, seed=1):
    res = os.path.join("logs", "results", f"{name}.json")
    old = existing_artifacts(name)
    if not os.path.exists(res):
        if old:
            return "stop", f"JSON 缺失但存在旧产物 {old}"
        return "launch", "无历史产物"
    try:
        meta = json.load(open(res, encoding="utf-8"))
    except Exception as e:
        return "stop", f"JSON 不可解析: {e}"
    if meta.get("status") != "completed":
        return "stop", f"status={meta.get('status')}"
    ck = os.path.join("checkpoints", f"{name}_final.pth")
    if not (os.path.isfile(ck) and os.path.getsize(ck) > 0):
        return "stop", "完成但 checkpoint 缺失"
    rc = meta.get("run_config", {})
    mism = []
    # 外审: 必需字段缺失直接 stop
    for key, want in EXPECTED.items():
        if key not in rc:
            mism.append(f"{key}: 字段缺失 (预期 {want})")
        elif not val_eq(rc[key], want):
            mism.append(f"{key}: {rc[key]} != {want}")
    if int(meta.get("completed_epochs", -1)) != int(EXPECTED["epochs"]):
        mism.append(f"completed_epochs: {meta.get('completed_epochs')} != {EXPECTED['epochs']}")
    if not val_eq(rc.get("seed"), seed):
        mism.append(f"seed: {rc.get('seed')} != {seed}")
    if kt == "mpg" and int(rc.get("knowledge_k", -1)) != int(k):
        mism.append(f"knowledge_k: {rc.get('knowledge_k')} != {k}")
    if rc.get("knowledge_type") != kt:
        mism.append(f"knowledge_type: {rc.get('knowledge_type')} != {kt}")
    if mism:
        return "stop", f"run_config 不一致: {'; '.join(mism)}"
    return "skip", "已完成 + checkpoint 完整 + 配置一致 (断点续跑)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="CUB,PACS")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    git_clean_or_die()
    runs = build_runs(args.datasets.split(","))
    print(f"[ablation] {len(runs)} runs (gate_init={GATE_INIT}, 冻结协议, seed=1)", flush=True)
    plan, ok = [], True
    for name, cmd, kt, k in runs:
        action, detail = check_run(name, kt, k)
        plan.append((name, cmd, action))
        print(f"[precheck] [{'+' if action=='launch' else '=' if action=='skip' else '!'}] "
              f"{name}: {detail}", flush=True)
        ok &= action != "stop"
    if not ok:
        print("[ablation] 预检未通过, 不启动", flush=True)
        sys.exit(2)
    to_launch = sum(1 for p in plan if p[2] == "launch")
    print(f"[ablation] 预检通过: 启动 {to_launch}, 跳过 {len(plan)-to_launch}", flush=True)
    if args.dry_run:
        print("[ablation] dry_run 结束, 未训练", flush=True)
        return
    t0 = time.time()
    for name, cmd, action in plan:
        if action == "skip":
            continue
        print(f"\n[ablation] {name} 启动\n{' '.join(cmd)}\n", flush=True)
        if subprocess.run(cmd).returncode != 0:
            print(f"[ablation] {name} FAILED —— 中止 (已完成 runs 保留)", flush=True)
            sys.exit(1)
    print(f"\n[ablation] 全部完成, 总耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
