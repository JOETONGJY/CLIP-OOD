"""B7 P4 泄漏基线审计的批量跑 (2026-11-30, GPT Phase 1 第 4 项; CBM-Suite 式随机概念对照)。

问题: P4 高秩下接近 Linear Probe 精度, 可能来自更有效的概念表达, 也可能来自概念通道
承载额外类别信息 (泄漏)。同维数随机概念字典 (种子固定, 独立于训练 seed) 替换 E 后重训,
若精度接近 real 则泄漏显著, 若大幅下降则概念语义真实有效。

臂 (复刻 F3 ddo_cal16 单头口径: ch4_mode=ddo + cal_rank=16 / batch 128 / epochs 100 /
α=1 β=0 / λ_cal=0.01 / final 协议; --concept_dict 为唯一开关):
  real   → {DS}_leakReal_cal16_seed{n}.json   (同环境重跑的 real 锚点, 与随机臂严格配对)
  random → {DS}_leakRnd_cal16_seed{n}.json
数据集 CUB / AWA2 / LADA × 3 seeds = 18 runs。判读参照 F3 锚点 ddo 56.67/85.32/80.64 与
ddo_cal16 60.26/83.79/79.83 (§2f)。
启动: D:\\anaconda3\\envs\\trl4060\\python.exe run_p4_leakage.py   (断点续跑)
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

ARMS = [("leakReal_cal16", ["--concept_dict", "real"]),
        ("leakRnd_cal16", ["--concept_dict", "random"])]
DATASETS = ("CUB", "AWA2", "LADA")
SEEDS = (1, 2, 3)


def build_runs():
    runs = []
    for tag, arm_args in ARMS:
        cdict = arm_args[arm_args.index("--concept_dict") + 1]
        expect = {"epochs": 100, "batch_size": 128, "alpha": 1.0, "concept_dict": cdict}
        for ds in DATASETS:
            for seed in SEEDS:
                json_name = f"{ds}_{tag}_seed{seed}.json"
                args = ["--dataset", ds, "--CBM_type", "clip_cbm_subspace",
                        "--ch4_mode", "ddo", "--tau", "0.8",
                        "--cal_rank", "16", "--lambda_cal", "0.01", "--lambda_inv", "1.0",
                        "--epochs", "100", "--batch_size", "128",
                        "--alpha", "1.0", "--beta", "0", "--seed", str(seed),
                        "--CLIP_type", CLIP, "--no_save_model", "--run_tag", tag] + arm_args
                runs.append((json_name, args, expect))
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only_arm", type=str, default="", choices=["", "real", "random"])
    opt = parser.parse_args()

    runs = build_runs()
    if opt.only_arm:
        key = {"real": "leakReal_", "random": "leakRnd_"}[opt.only_arm]
        runs = [r for r in runs if key in r[0]]
    print(f"B7 泄漏审计: {len(runs)} runs (--only_arm '{opt.only_arm}')", flush=True)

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
        r = subprocess.run([PY, "main_cached.py"] + args,
                           stdout=open(log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
        ok = result_is_complete(path, expect)
        done += int(ok)
        failed += int(not ok)
        print(f"       -> {'OK' if ok else 'FAIL(exit %s)' % r.returncode}", flush=True)

    print(f"\n新完成 {done} | 跳过 {skipped} | 失败 {failed} | 总耗时 {(time.time()-t0)/60:.1f} 分钟", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
