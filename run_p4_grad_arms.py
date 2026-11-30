"""B4 梯度隔离四臂 + B5 不变头 DDO 投影对照的批量跑 (2026-11-30, GPT Phase 1 第一优先)。

协议: 复刻 F3 的 spda_cal16 口径 (§2f; batch 128 硬约束 / epochs 100 / α=1 β=0 / λ_cal=0.01 /
τ=0.8 / protect_k=0(τ_c=0.9) / λ_a=λ_v=0.1 / model_selection=final), 全量训练缓存 (与 F3 一致,
不传 --train_subset_cache), 历史 B_aug (与 F3 一致, 不传 --aug_subspace_file)。
每次只改一个开关, 臂与结果文件:
  shared (臂A, 现状)         --p4_grad_mode shared    → {DS}_spdaGsh_cal16_seed{n}.json
  detach (臂B)               --p4_grad_mode detach    → {DS}_spdaGde_cal16_seed{n}.json
  frozen (臂C)               --p4_grad_mode frozen    → {DS}_spdaGfr_cal16_seed{n}.json
  no_ori (臂D)               --p4_grad_mode no_ori    → {DS}_spdaGno_cal16_seed{n}.json
  shared+suppressed (B5)     --ddo_proj_suppressed    → {DS}_spdaGsup_cal16_seed{n}.json
数据集: CUB / AWA2 / LADA × 3 seeds = 45 runs (F3 中 P4 转负的 AWA2/LADA 是主要观察对象;
判据 = 与臂 A 的逐 seed 配对差, AWA2/LADA 是否止跌回升)。
启动: D:\\anaconda3\\envs\\trl4060\\python.exe run_p4_grad_arms.py   (断点续跑: 重复启动自动跳过已完成)
汇总: p4_grad_arms_report.py
"""
import argparse
import os
import subprocess
import sys
import time

from run_status import result_is_complete

ROOT = r"F:\CLIP-OOD"
PY = r"D:\anaconda3\envs\trl4060\python.exe"
CLIP = r"F:/CLIP-OOD/clip_weights/ViT-L-14.pt"
os.chdir(ROOT)

ARMS = [
    ("spdaGsh_cal16", ["--p4_grad_mode", "shared"]),
    ("spdaGde_cal16", ["--p4_grad_mode", "detach"]),
    ("spdaGfr_cal16", ["--p4_grad_mode", "frozen"]),
    ("spdaGno_cal16", ["--p4_grad_mode", "no_ori"]),
    ("spdaGsup_cal16", ["--p4_grad_mode", "shared", "--ddo_proj_suppressed"]),
]
DATASETS = ("CUB", "AWA2", "LADA")
SEEDS = (1, 2, 3)


def build_runs():
    runs = []  # (json_name, [args...], expect)
    for tag, arm_args in ARMS:
        mode = arm_args[arm_args.index("--p4_grad_mode") + 1]
        suppressed = "--ddo_proj_suppressed" in arm_args
        # P4 (外审 f9f2a0b): expect 校验加入关键配置, 防断点续跑误判
        expect = {"epochs": 100, "batch_size": 128, "alpha": 1.0, "model_selection": "final",
                  "cal_rank": 16, "lambda_cal": 0.01,
                  "p4_grad_mode": mode, "ddo_proj_suppressed": suppressed}
        for ds in DATASETS:
            for seed in SEEDS:
                json_name = f"{ds}_{tag}_seed{seed}.json"
                args = ["--dataset", ds, "--CBM_type", "clip_cbm_subspace",
                        "--ch4_mode", "full_align", "--tau", "0.8",
                        "--cal_rank", "16", "--lambda_cal", "0.01", "--lambda_inv", "1.0",
                        "--epochs", "100", "--batch_size", "128",
                        "--alpha", "1.0", "--beta", "0", "--seed", str(seed),
                        "--model_selection", "final",
                        "--CLIP_type", CLIP, "--no_save_model", "--run_tag", tag] + arm_args
                runs.append((json_name, args, expect))
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only_arm", type=str, default="", choices=["", "shared", "detach", "frozen", "no_ori", "sup"],
                        help="只跑某一臂 (tag 后缀 sh/de/fr/no/sup); 空=全部")
    opt = parser.parse_args()

    runs = build_runs()
    if opt.only_arm:
        suffix = {"shared": "sh", "detach": "de", "frozen": "fr", "no_ori": "no", "sup": "sup"}[opt.only_arm]
        runs = [r for r in runs if f"spdaG{suffix}_" in r[0]]
    print(f"B4/B5 消融: {len(runs)} runs (--only_arm '{opt.only_arm}')", flush=True)

    t0 = time.time()
    done = skipped = failed = 0
    for i, (json_name, args, expect) in enumerate(runs):
        path = os.path.join("logs", "results", json_name)
        if result_is_complete(path, expect):
            skipped += 1
            print(f"[skip {i+1}/{len(runs)}] {json_name}", flush=True)
            continue
        log = os.path.join("downloads", f"pipe_{json_name.replace('.json', '')}.log")
        print(f"[run  {i+1}/{len(runs)}] {json_name}  {time.strftime('%H:%M:%S')}", flush=True)
        r = subprocess.run([PY, "main_spda.py"] + args,
                           stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
        ok = result_is_complete(path, expect)
        done += int(ok)
        failed += int(not ok)
        print(f"       -> {'OK' if ok else 'FAIL(exit %s)' % r.returncode}", flush=True)

    print(f"\n新完成 {done} | 跳过 {skipped} | 失败 {failed} | 总耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
    print("汇总: python p4_grad_arms_report.py", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
