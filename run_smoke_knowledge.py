"""§2v smoke test: 知识臂接线验证 (CUB × 2 epochs × seed 901, 5 配置串行)。
目的: 知识库构建 / 前反传 / 双头训练 / 源域评估 / checkpoint 保存全链走通, 非结果判读。"""
import subprocess
import sys
import time

PY = sys.executable
COMMON = ["--dataset", "CUB", "--batch_size", "128", "--epochs", "2",
          "--alpha", "1", "--beta", "0", "--tau", "0.8", "--protect_k", "0",
          "--weight_mode", "none",
          "--train_subset_cache", "cache/CUB_train_aug.pt",
          "--source_val_cache", "cache/CUB_train_aug.pt",
          "--aug_subspace_file", "cache/aug_subspace_CUB_traincore.pt",
          "--target_eval", "none", "--lambda_aug_ce", "0.5",
          "--no_legacy_ckpt", "--save_head", "--overwrite_run", "--CLIP_type", "ViT-L/14",
          "--CBM_type", "clip_cbm_subspace", "--ch4_mode", "headonly",
          "--seed", "901"]

for kt in ["identity", "capacity", "mpg", "vtj", "cdg"]:
    tag = f"SMOKE_k{kt}"
    cmd = [PY, "-u", "main_knowledge.py", *COMMON, "--knowledge_type", kt,
           "--run_tag", tag]
    print(f"\n{'='*70}\n[smoke] {kt} -> {tag}\n{' '.join(cmd)}\n", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    print(f"[smoke] {kt}: exit={r.returncode} elapsed={time.time()-t0:.0f}s", flush=True)
    if r.returncode != 0:
        print(f"[smoke] {kt} FAILED — 中止后续", flush=True)
        sys.exit(1)
print("\n[smoke] 全部 5 配置通过", flush=True)
