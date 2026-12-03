"""D2 完整验证批量跑 (外审 a7a5444 第 3 节批准; RESULTS §2k 扩展判读第 5 条)。

四臂 × CUB/AWA2/LADA × 3 seeds = 36 runs (CUB seed1 的 4 臂复用既有结果, 自动跳过):
  Free P4 λ0.01     d1U001_cal16   原始校准基线 (匹配协议锚点)
  Free P4 λ0.03     d1U003_cal16   同强度对照
  Domain orth λ0.03 d2orth_cal16   D2 候选主方法 (冻结 B_text 正交补受限残差)
  Random orth λ0.03 d2rorth_cal16  同维随机子空间对照
r=0 冻结字典参考复用 B7 的 leakReal_r0 / ddo 基线 (不重跑)。
首要指标: OOD Accuracy (sel_target_acc, final 协议); 辅助: CUB 逐臂属性对齐
(eval_concept_alignment, 逐臂检查点已随 run 保存)。AWA2/LADA 无逐样本属性
标注, 不照搬 CUB 的 Pearson 流程 (外审第 5 节)。
目标 (外审第 3 节): CUB 保持 P4 精度优势并检查属性对齐; AWA2/LADA 尽量恢复
P4 相对冻结字典的精度损失。已知边界: 当前 D2 基于冻结 B_text, 不等同于
SRDA 训练后 B_safe; SRDA 联合验证单独进行。
启动: D:\\anaconda3\\envs\\trl4060\\python.exe run_d2_validate.py   (断点续跑)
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

# (tag, cal_residual, lambda_cal, cal_proj_seed 仅 random 臂)
ARMS = [
    ("d1U001_cal16", "free", 0.01, None),
    ("d1U003_cal16", "free", 0.03, None),
    ("d2orth_cal16", "domain_orth", 0.03, None),
    ("d2rorth_cal16", "random_orth", 0.03, 3),
]
DATASETS = ("CUB", "AWA2", "LADA")
SEEDS = (1, 2, 3)


def build_runs():
    runs = []
    for tag, res, lam, pseed in ARMS:
        expect = {"epochs": 100, "batch_size": 128, "alpha": 1.0, "model_selection": "final",
                  "cal_rank": 16, "concept_dict": "real", "tau": 0.8, "lambda_inv": 1.0,
                  "cal_residual": res, "lambda_cal": lam}
        extra = ["--cal_residual", res, "--lambda_cal", f"{lam:g}"]
        if pseed is not None:
            extra += ["--cal_proj_seed", str(pseed)]
            expect["cal_proj_seed"] = pseed
        for ds in DATASETS:
            for seed in SEEDS:
                json_name = f"{ds}_{tag}_seed{seed}.json"
                args = ["--dataset", ds, "--CBM_type", "clip_cbm_subspace",
                        "--ch4_mode", "ddo", "--tau", "0.8",
                        "--cal_rank", "16", "--lambda_cal", f"{lam:g}", "--lambda_inv", "1.0",
                        "--epochs", "100", "--batch_size", "128",
                        "--alpha", "1.0", "--beta", "0", "--seed", str(seed),
                        "--model_selection", "final", "--concept_dict", "real",
                        "--CLIP_type", CLIP, "--no_legacy_ckpt", "--run_tag", tag] + extra
                runs.append((json_name, args, expect))
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only_ds", type=str, default="", choices=["", "CUB", "AWA2", "LADA"])
    opt = parser.parse_args()
    runs = build_runs()
    if opt.only_ds:
        runs = [r for r in runs if r[0].startswith(opt.only_ds)]
    print(f"D2 完整验证: {len(runs)} runs (CUB seed1 四臂复用既有结果)", flush=True)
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
