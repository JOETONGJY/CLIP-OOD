"""§2w PACS headonly 家族确认 (外审批准; 5 runs; 冻结协议)。

目的: 区分家族级 PACS 增益的来源 (外审 3.2/3.3):
  - Kidentity / Kcapacity seed2、seed3 (4 runs, main_knowledge.py): 家族增益跨 seed 复现性;
  - headonly-no-Free seed1 (1 run, main_cached.py): headonly 双头基座本身 (无知识无 Adapter)
    —— 若 ~90% ⇒ 双头训练基座为主因; 若明显下降 ⇒ 双头×Adapter 交互待查。
不重跑 I0/I7ddo (已有三 seed 参照)。目标域仍只在源域选择锁定后事后评估。

用法: python run_headonly_family.py [--dry_run]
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
DS = "PACS"

KNOWLEDGE_RUNS = [  # (name, cmd_extra, knowledge_type)
    (f"{DS}_Kidentity_aug_seed2", ["--seed", "2", "--knowledge_type", "identity",
                                   "--run_tag", "Kidentity_aug"], "identity"),
    (f"{DS}_Kidentity_aug_seed3", ["--seed", "3", "--knowledge_type", "identity",
                                   "--run_tag", "Kidentity_aug"], "identity"),
    (f"{DS}_Kcapacity_aug_seed2", ["--seed", "2", "--knowledge_type", "capacity",
                                   "--run_tag", "Kcapacity_aug"], "capacity"),
    (f"{DS}_Kcapacity_aug_seed3", ["--seed", "3", "--knowledge_type", "capacity",
                                   "--run_tag", "Kcapacity_aug"], "capacity"),
]
HNF_RUN = (f"{DS}_HNF_aug_seed1",
           [PY, "-u", "main_cached.py", "--dataset", DS, "--batch_size", "128",
            "--epochs", "100", "--alpha", "1", "--beta", "0", "--tau", "0.8",
            "--protect_k", "0", "--weight_mode", "none",
            "--train_subset_cache", f"cache/{DS}_train_aug.pt",
            "--source_val_cache", f"cache/{DS}_train_aug.pt",
            "--aug_subspace_file", f"cache/aug_subspace_{DS}_traincore.pt",
            "--target_eval", "none", "--lambda_aug_ce", "0.5",
            "--no_legacy_ckpt", "--save_head", "--CLIP_type", CLIP,
            "--CBM_type", "clip_cbm_subspace", "--ch4_mode", "headonly",
            "--seed", "1", "--run_tag", "HNF_aug"])

EXPECTED = {"epochs": 100, "batch_size": 128, "alpha": 1, "beta": 0, "tau": 0.8,
            "protect_k": 0, "weight_mode": "none", "lambda_aug_ce": 0.5,
            "target_eval": "none", "CBM_type": "clip_cbm_subspace",
            "ch4_mode": "headonly", "gate_init": -4.0}


def git_clean_or_die():
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                         capture_output=True, text=True).stdout.strip()
    if out:
        print(f"[family] 工作区存在未提交修改, 拒绝执行:\n{out}", flush=True)
        sys.exit(2)


def knowledge_cmd(name, extra):
    seed = extra[extra.index("--seed") + 1]
    return ([PY, "-u", "main_knowledge.py", "--dataset", DS, "--batch_size", "128",
             "--epochs", "100", "--alpha", "1", "--beta", "0", "--tau", "0.8",
             "--protect_k", "0", "--weight_mode", "none",
             "--train_subset_cache", f"cache/{DS}_train_aug.pt",
             "--source_val_cache", f"cache/{DS}_train_aug.pt",
             "--aug_subspace_file", f"cache/aug_subspace_{DS}_traincore.pt",
             "--target_eval", "none", "--lambda_aug_ce", "0.5",
             "--no_legacy_ckpt", "--save_head", "--CLIP_type", CLIP,
             "--CBM_type", "clip_cbm_subspace", "--ch4_mode", "headonly", *extra], seed)


def check_run(name, seed, kt=None):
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
    if kt is not None and rc.get("knowledge_type") != kt:
        mism.append(f"knowledge_type: {rc.get('knowledge_type')} != {kt}")
    if mism:
        return "stop", f"run_config 不一致: {'; '.join(mism)}"
    return "skip", "已完成 + 配置一致 (断点续跑)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    git_clean_or_die()
    plan = []
    for name, extra, kt in KNOWLEDGE_RUNS:
        cmd, seed = knowledge_cmd(name, extra)
        plan.append((name, cmd, seed, kt))
    plan.append((HNF_RUN[0], HNF_RUN[1], 1, None))
    print(f"[family] {len(plan)} runs (PACS; 4 知识臂跨 seed + 1 headonly-no-Free)", flush=True)
    ok = True
    checked = []
    for name, cmd, seed, kt in plan:
        action, detail = check_run(name, seed, kt)
        checked.append((name, cmd, action))
        print(f"[precheck] [{'+' if action=='launch' else '=' if action=='skip' else '!'}] "
              f"{name}: {detail}", flush=True)
        ok &= action != "stop"
    if not ok:
        print("[family] 预检未通过, 不启动", flush=True)
        sys.exit(2)
    to_launch = sum(1 for c in checked if c[2] == "launch")
    print(f"[family] 预检通过: 启动 {to_launch}, 跳过 {len(checked)-to_launch}", flush=True)
    if args.dry_run:
        print("[family] dry_run 结束, 未训练", flush=True)
        return
    t0 = time.time()
    for name, cmd, action in checked:
        if action == "skip":
            continue
        print(f"\n[family] {name} 启动\n{' '.join(cmd)}\n", flush=True)
        if subprocess.run(cmd).returncode != 0:
            print(f"[family] {name} FAILED —— 中止 (已完成 runs 保留)", flush=True)
            sys.exit(1)
    print(f"\n[family] 全部完成, 总耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
