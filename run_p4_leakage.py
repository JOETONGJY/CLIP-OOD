"""B7 P4 泄漏基线审计的批量跑 (v2, 2026-11-30; GPT Phase 1 第 4 项 + P2 补全要求)。

问题: P4 高秩下接近 Linear Probe 精度, 来自更有效的概念表达还是概念通道承载额外类别信息?
同维数随机概念字典替换 E 后重训对照。v2 按外审要求补全 2×2 对照与多种子:

  2×2 (真实/随机 × 冻结 r=0/校准 r=16) —— 区分"随机投影本身判别力"与"P4 带来的额外增益":
    A real  r=16 cs0 → {DS}_leakReal_cal16_seed{n}.json   (已完成的 B 臂)
    B random r=16 cs0 → {DS}_leakRnd_cal16_seed{n}.json   (已完成的 D 臂)
    C real  r=0  cs0 → {DS}_leakReal_r0_seed{n}.json      (同环境重跑 F3 ddo 基线锚点)
    D random r=0  cs0 → {DS}_leakRnd_r0_seed{n}.json
  多 concept_seed (1/2) 随机字典重复 (区分单次采样的偶然性):
    E/F random r=16 cs{1,2} → leakRndS{1,2}_cal16
    G/H random r=0  cs{1,2} → leakRndS{1,2}_r0
  共 8 臂 × 3 数据集 × 3 seeds = 72 runs (已完成 18 自动跳过)。

协议: 复刻 F3 ddo_cal16/ddo 单头口径 (ch4_mode=ddo / batch 128 / epochs 100 / α=1 β=0 /
λ_cal=0.01 / model_selection=final 显式传入)。断点续跑: result_is_complete 校验 epochs/batch/
alpha/model_selection/concept_dict/concept_seed/cal_rank。
汇总: p4_leakage_report.py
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

# (tag, concept_dict, concept_seed, cal_rank)
ARMS = [
    ("leakReal_cal16", "real", 0, 16),
    ("leakRnd_cal16", "random", 0, 16),
    ("leakReal_r0", "real", 0, 0),
    ("leakRnd_r0", "random", 0, 0),
    ("leakRndS1_cal16", "random", 1, 16),
    ("leakRndS2_cal16", "random", 2, 16),
    ("leakRndS1_r0", "random", 1, 0),
    ("leakRndS2_r0", "random", 2, 0),
]
DATASETS = ("CUB", "AWA2", "LADA")
SEEDS = (1, 2, 3)


def build_runs():
    runs = []
    for tag, cdict, cseed, rank in ARMS:
        expect = {"epochs": 100, "batch_size": 128, "alpha": 1.0, "model_selection": "final",
                  "concept_dict": cdict, "concept_seed": cseed, "cal_rank": rank,
                  "lambda_cal": 0.01}
        for ds in DATASETS:
            for seed in SEEDS:
                json_name = f"{ds}_{tag}_seed{seed}.json"
                args = ["--dataset", ds, "--CBM_type", "clip_cbm_subspace",
                        "--ch4_mode", "ddo", "--tau", "0.8",
                        "--cal_rank", str(rank), "--lambda_cal", "0.01", "--lambda_inv", "1.0",
                        "--epochs", "100", "--batch_size", "128",
                        "--alpha", "1.0", "--beta", "0", "--seed", str(seed),
                        "--model_selection", "final",
                        "--concept_dict", cdict, "--concept_seed", str(cseed),
                        "--CLIP_type", CLIP, "--no_save_model", "--run_tag", tag]
                runs.append((json_name, args, expect))
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only_arm", type=str, default="",
                        choices=["", "leakReal_cal16", "leakRnd_cal16", "leakReal_r0", "leakRnd_r0",
                                 "leakRndS1_cal16", "leakRndS2_cal16", "leakRndS1_r0", "leakRndS2_r0"])
    opt = parser.parse_args()

    runs = build_runs()
    if opt.only_arm:
        runs = [r for r in runs if r[0].split("_seed")[0].endswith(opt.only_arm) or opt.only_arm in r[0]]
    print(f"B7 泄漏审计 v2 (2×2 + 多种子): {len(runs)} runs", flush=True)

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
    print("汇总: python p4_leakage_report.py", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
