"""§2v 正式 14 runs 矩阵 (外审签字批准版; 冻结协议, 不得改动)。

7 新配置 × {CUB, PACS} × seed 1 × 100 epochs, 全部走 main_knowledge.py 正式入口。
协议 (与 r2 严格一致): batch 128 / α=1 / β=0 / τ=0.8 / protect_k=0 / weight_mode none /
train_core 训练 + heldout_val 源域评估 / target_eval none (选模 final) / λ_aug=0.5 /
no_legacy_ckpt / save_head / ViT-L/14。

对照臂 I2/I7ddo 历史 r2 结果复用 (不重训); 复用前核验 (协议字段/缓存 SHA256) 在评估
阶段由 eval_srda_plus_targets.py 的重建对账机制覆盖。

启动前全局预检 (外审: 不得跑到第 8 个 run 才发现文件冲突), 一次性检查全部 14 run 的:
  - 结果 json / final checkpoint / besttarget / head / weights 目录五类产物;
  - JSON 已完成 ⇒ checkpoint 必须存在且非空, run_config 必须与预期一致, 否则停止;
  - JSON 不完整 ⇒ 停止;
  - JSON 缺失但存在任何旧产物 ⇒ 停止 (防跨 run 覆盖)。
仅全部通过后才逐个启动; 中途任一 run 失败即停, 已完成 runs 保留 (重启即续跑)。

用法: python run_knowledge_matrix.py [--datasets CUB,PACS] [--dry_run]
"""
import argparse
import json
import os
import subprocess
import sys
import time

PY = sys.executable
CLIP = "ViT-L/14"

CONFIGS = [  # (tag, knowledge_type, knowledge_k)
    ("Kidentity_aug", "identity", None),
    ("Kcapacity_aug", "capacity", None),
    ("Kcdg_aug", "cdg", None),
    ("Kmpg2_aug", "mpg", 2),
    ("Kmpg4_aug", "mpg", 4),
    ("Kmpg8_aug", "mpg", 8),
    ("Kvtj_aug", "vtj", None),
]

# 冻结协议的 run_config 期望值 (与启动命令逐项一致; argparse 存原类型, 比较用 str)
EXPECTED = {"epochs": 100, "batch_size": 128, "alpha": 1, "beta": 0, "tau": 0.8,
            "protect_k": 0, "weight_mode": "none", "lambda_aug_ce": 0.5,
            "target_eval": "none", "CBM_type": "clip_cbm_subspace",
            "ch4_mode": "headonly", "adapter_rank": 32, "gate_init": -4.0}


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
        for tag, kt, k in CONFIGS:
            cmd = [PY, "-u", "main_knowledge.py", *common,
                   "--knowledge_type", kt, "--run_tag", tag]
            if k is not None:
                cmd += ["--knowledge_k", str(k)]
            runs.append((f"{ds}_{tag}_seed{seed}", cmd, kt, k))
    return runs


def artifacts(name):
    """run 专属产物路径 (legacy best_{DS}.pth 已被 no_legacy_ckpt 排除, 不属 run 专属)。"""
    return [os.path.join("checkpoints", f"{name}_final.pth"),
            os.path.join("checkpoints", f"{name}_besttarget.pth"),
            os.path.join("logs", "heads", f"{name}.pt"),
            os.path.join("logs", "weights", name)]


def existing_artifacts(name):
    return [p for p in artifacts(name)
            if os.path.isdir(p) and os.listdir(p) or
            (os.path.isfile(p) and os.path.getsize(p) > 0)]


def val_eq(got, want):
    """类型感知比较: 数值走 float (alpha 1 vs argparse 1.0), 其余走 str (audit workflow 实锤修复)。"""
    if isinstance(got, (int, float)) and not isinstance(got, bool) \
            and isinstance(want, (int, float)) and not isinstance(want, bool):
        return float(got) == float(want)
    return str(got) == str(want)


def check_run(name, kt, k, seed=1):
    """返回 (action, detail)。action ∈ {launch, skip, stop}。"""
    res = os.path.join("logs", "results", f"{name}.json")
    old = existing_artifacts(name)
    if not os.path.exists(res):
        if old:
            return "stop", f"JSON 缺失但存在旧产物 {old} (跨 run 覆盖风险)"
        return "launch", "无历史产物"
    try:
        meta = json.load(open(res, encoding="utf-8"))
    except Exception as e:
        return "stop", f"JSON 不可解析: {e}"
    if meta.get("status") != "completed":
        return "stop", f"JSON 存在但 status={meta.get('status')} (需人工裁决)"
    ck = os.path.join("checkpoints", f"{name}_final.pth")
    if not (os.path.isfile(ck) and os.path.getsize(ck) > 0):
        return "stop", "JSON 已完成但 final checkpoint 缺失或为空"
    rc = meta.get("run_config", {})
    mism = []
    # 外审: 必需字段缺失直接 stop (不允许静默跳过校验)
    for key, want in EXPECTED.items():
        if key not in rc:
            mism.append(f"{key}: 字段缺失 (预期 {want})")
        elif not val_eq(rc[key], want):
            mism.append(f"{key}: {rc[key]} != {want}")
    if int(meta.get("completed_epochs", -1)) != int(EXPECTED["epochs"]):
        mism.append(f"completed_epochs: {meta.get('completed_epochs')} != {EXPECTED['epochs']}")
    if not val_eq(rc.get("seed"), seed):
        mism.append(f"seed: {rc.get('seed')} != {seed}")
    if rc.get("knowledge_type") != kt:
        mism.append(f"knowledge_type: {rc.get('knowledge_type')} != {kt}")
    want_k = k if k is not None else 4
    if kt == "mpg" and int(rc.get("knowledge_k", -1)) != int(want_k):
        mism.append(f"knowledge_k: {rc.get('knowledge_k')} != {want_k}")
    if mism:
        return "stop", f"run_config 与预期不一致: {'; '.join(mism)}"
    return "skip", "JSON 已完成 + checkpoint 完整 + 配置一致 (断点续跑)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="CUB,PACS")
    ap.add_argument("--dry_run", action="store_true",
                    help="只执行全局预检并列出将启动的 runs, 不训练")
    args = ap.parse_args()
    # 外审工程要求: 后续实验必须固定干净的 git commit (tracked 未提交修改拒绝启动)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        print(f"[matrix] 工作区存在未提交修改, 拒绝启动:\n{dirty}", flush=True)
        sys.exit(2)
    datasets = args.datasets.split(",")
    runs = build_runs(datasets)
    print(f"[matrix] {len(runs)} runs (冻结协议, seed=1, epochs=100)", flush=True)

    # --- 全局预检: 先检查全部 14 个 run, 再决定是否启动任何一个 ---
    plan, ok = [], True
    for name, cmd, kt, k in runs:
        action, detail = check_run(name, kt, k)
        plan.append((name, cmd, action, detail))
        mark = {"launch": "+", "skip": "=", "stop": "!"}[action]
        print(f"[precheck] [{mark}] {name}: {detail}", flush=True)
        if action == "stop":
            ok = False
    if not ok:
        print("[matrix] 全局预检未通过 —— 不启动任何训练, 人工裁决后重跑", flush=True)
        sys.exit(2)
    to_launch = [p for p in plan if p[2] == "launch"]
    print(f"[matrix] 预检通过: 启动 {len(to_launch)}, 跳过 {len(plan)-len(to_launch)}", flush=True)
    if args.dry_run:
        print("[matrix] dry_run 结束, 未训练", flush=True)
        return

    t0 = time.time()
    for name, cmd, action, _ in plan:
        if action == "skip":
            print(f"[matrix] {name}: 已完成, 跳过", flush=True)
            continue
        print(f"\n[matrix] {name} 启动\n{' '.join(cmd)}\n", flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[matrix] {name} FAILED exit={r.returncode} —— 中止后续 "
                  "(已完成 runs 保留, 重启即续跑)", flush=True)
            sys.exit(1)
    print(f"\n[matrix] 全部完成, 总耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
