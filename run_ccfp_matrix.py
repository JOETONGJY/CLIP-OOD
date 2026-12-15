"""§2x CCFP 首轮矩阵 (外审批准方案; 6 新 runs; C0=Kidentity_aug 复用核验)。

C1/C2/C3 × {CUB, PACS} × seed1 × 100 epochs, main_ccfp.py 正式入口, r2 协议不变。
C0 (Identity+Free) 复用既有 Kidentity_aug_seed1 (同协议, 核验后参比)。
Git clean 硬校验 + 全局预检 + 断点续跑 + fail-fast (与 run_knowledge_matrix 同纪律)。

用法: python run_ccfp_matrix.py [--datasets CUB,PACS] [--dry_run]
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

CONFIGS = [  # (tag, ccfp_type)
    ("C1insure_aug", "insure_soft"),
    ("C2global_aug", "global"),
    ("C3ccfp_aug", "classcond"),
]

EXPECTED = {"epochs": 100, "batch_size": 128, "alpha": 1, "beta": 0, "tau": 0.8,
            "protect_k": 0, "weight_mode": "none", "lambda_aug_ce": 0.5,
            "target_eval": "none", "CBM_type": "clip_cbm_subspace",
            "ch4_mode": "headonly", "knowledge_type": "none",
            "gate_init": -4.0, "ccfp_lambda_suff": 0.5, "ccfp_lambda_pur": 1.0,
            "ccfp_alpha": 0.01, "ccfp_shrink": 64}


def git_clean_or_die():
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                         capture_output=True, text=True).stdout.strip()
    if out:
        print(f"[ccfp-matrix] 工作区存在未提交修改, 拒绝执行:\n{out}", flush=True)
        sys.exit(2)


def build_runs(datasets, seed=1):
    runs = []
    for ds in datasets:
        common = ["--dataset", ds, "--batch_size", "128", "--epochs", "100",
                  "--alpha", "1", "--beta", "0", "--tau", "0.8", "--protect_k", "0",
                  "--weight_mode", "none",
                  "--train_subset_cache", f"cache/{ds}_train_aug.pt",
                  "--source_val_cache", f"cache/{ds}_train_aug.pt",
                  "--aug_subspace_file", f"cache/aug_subspace_{ds}_traincore.pt",
                  "--target_eval", "none", "--lambda_aug_ce", "0.5",
                  "--no_legacy_ckpt", "--save_head", "--CLIP_type", CLIP,
                  "--CBM_type", "clip_cbm_subspace", "--ch4_mode", "headonly",
                  "--seed", str(seed)]
        for tag, ct in CONFIGS:
            cmd = [PY, "-u", "main_ccfp.py", *common,
                   "--ccfp_type", ct, "--run_tag", tag]
            runs.append((f"{ds}_{tag}_seed{seed}", cmd, ct))
    return runs


def check_run(name, ct, seed=1):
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
    for key, want in EXPECTED.items():
        if key not in rc:
            mism.append(f"{key}: 字段缺失 (预期 {want})")
        elif not val_eq(rc[key], want):
            mism.append(f"{key}: {rc[key]} != {want}")
    if int(meta.get("completed_epochs", -1)) != int(EXPECTED["epochs"]):
        mism.append(f"completed_epochs: {meta.get('completed_epochs')}")
    if not val_eq(rc.get("seed"), seed):
        mism.append(f"seed: {rc.get('seed')} != {seed}")
    if rc.get("ccfp_type") != ct:
        mism.append(f"ccfp_type: {rc.get('ccfp_type')} != {ct}")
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
    print(f"[ccfp-matrix] {len(runs)} runs (C1/C2/C3 × 2 数据集, seed1, 100 epochs; "
          f"C0 复用 Kidentity_aug_seed1)", flush=True)
    plan, ok = [], True
    for name, cmd, ct in runs:
        action, detail = check_run(name, ct)
        plan.append((name, cmd, action))
        mark = {"launch": "+", "skip": "=", "stop": "!"}[action]
        print(f"[precheck] [{mark}] {name}: {detail}", flush=True)
        ok &= action != "stop"
    if not ok:
        print("[ccfp-matrix] 预检未通过, 不启动", flush=True)
        sys.exit(2)
    to_launch = sum(1 for p in plan if p[2] == "launch")
    print(f"[ccfp-matrix] 预检通过: 启动 {to_launch}, 跳过 {len(plan)-to_launch}", flush=True)
    if args.dry_run:
        print("[ccfp-matrix] dry_run 结束, 未训练", flush=True)
        return
    t0 = time.time()
    for name, cmd, action in plan:
        if action == "skip":
            continue
        print(f"\n[ccfp-matrix] {name} 启动\n{' '.join(cmd)}\n", flush=True)
        if subprocess.run(cmd).returncode != 0:
            print(f"[ccfp-matrix] {name} FAILED —— 中止 (已完成 runs 保留)", flush=True)
            sys.exit(1)
    print(f"\n[ccfp-matrix] 全部完成, 总耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
