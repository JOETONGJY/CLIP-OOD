"""§2v 正式 14 runs 矩阵 (外审签字批准版; 冻结协议, 不得改动)。

7 新配置 × {CUB, PACS} × seed 1 × 100 epochs, 全部走 main_knowledge.py 正式入口。
协议 (与 r2 严格一致): batch 128 / α=1 / β=0 / τ=0.8 / protect_k=0 / weight_mode none /
train_core 训练 + heldout_val 源域评估 / target_eval none (选模 final) / λ_aug=0.5 /
no_legacy_ckpt / save_head / ViT-L/14。

对照臂 I2/I7ddo 历史 r2 结果复用 (不重训); 复用前核验 (协议字段/缓存 SHA256) 在评估
阶段由 eval_srda_plus_targets.py 的重建对账机制覆盖。

断点续跑: logs/results/{DS}_{tag}_seed1.json 存在且 status=completed 则跳过;
存在但未完成则报错退出 (需人工裁决, 不静默覆盖)。任一 run 失败即停。

用法: python run_knowledge_matrix.py [--datasets CUB,PACS]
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
            runs.append((f"{ds}_{tag}_seed{seed}", cmd))
    return runs


def completed(path):
    if not os.path.exists(path):
        return False
    try:
        return json.load(open(path, encoding="utf-8")).get("status") == "completed"
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="CUB,PACS")
    args = ap.parse_args()
    datasets = args.datasets.split(",")
    runs = build_runs(datasets)
    print(f"[matrix] {len(runs)} runs (冻结协议, seed=1, epochs=100)", flush=True)
    t0 = time.time()
    for name, cmd in runs:
        res = os.path.join("logs", "results", f"{name}.json")
        if completed(res):
            print(f"[matrix] {name}: 已完成, 跳过 (断点续跑)", flush=True)
            continue
        if os.path.exists(res):
            print(f"[matrix] {name}: 结果 json 存在但未完成 —— 需人工裁决, 拒绝静默覆盖", flush=True)
            sys.exit(2)
        print(f"\n[matrix] {name} 启动\n{' '.join(cmd)}\n", flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[matrix] {name} FAILED exit={r.returncode} —— 中止后续 (已完成的 runs 保留, 重启即续跑)", flush=True)
            sys.exit(1)
    print(f"\n[matrix] 全部完成, 总耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)


if __name__ == "__main__":
    main()
