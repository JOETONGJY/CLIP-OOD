"""P4+ CUB 初筛批量跑 (D1/D2 独立验证, 外审 8b33065 第六节批准; 预注册判据见 RESULTS §2k)。

口径: CUB × seed 1 初筛 (ch4_mode=ddo + cal_rank=16 单头, real 字典, batch 128 / epochs 100 /
λ_cal=0.01 / final 协议; 与 B7 real 臂同协议以便对照)。保存检查点 (per-run 隔离, 供 CUB 属性
对齐 Pearson 评价 —— CUB 的 D1/D2 目标是"保持精度收益 + 改善属性对齐")。
臂 (uniform λ0.01 基线复用 B7 的 leakReal_cal16, 不重跑):
  uniform λ0.03      → d1U003_cal16      (强度扫描对照: 排除"只是锚定强度"解释)
  ω_stability        → d1stab_cal16      (D1 主臂: 跨增强稳定性加权)
  ω_disc             → d1disc_cal16      (D1 第二统计量: ANOVA 判别力加权)
  ω_stab shuffle     → d1stabShuf_cal16  (同分布打乱对照)
  ω_disc shuffle     → d1discShuf_cal16
  D2 domain_orth     → d2orth_cal16      (冻结 B_text 正交补受限残差)
  D2 random_orth     → d2rorth_cal16     (同维随机子空间对照)
依赖: cache/CUB_cal_weights.pt (compute_concept_weights.py)。
汇总: 精度与本 runner; Pearson 用 eval_concept_alignment.py 逐臂 --weights checkpoints/{tag}_final.pth。
启动: D:\\anaconda3\\envs\\trl4060\\python.exe run_p4plus_screen.py   (断点续跑)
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

# (tag, 额外 args, expect 覆盖)
ARMS = [
    ("d1U001_cal16", [], {}),   # P1 (外审 58ce163): 同协议 uniform λ0.01 匹配基线 (独立检查点, 双指标)
    ("d1U003_cal16", ["--lambda_cal", "0.03"], {"lambda_cal": 0.03}),
    ("d1stab_cal16", ["--cal_weight_file", "cache/CUB_cal_weights.pt"],
     {"cal_weight_key": "omega_stability", "cal_weight_shuffle": 0}),
    ("d1disc_cal16", ["--cal_weight_file", "cache/CUB_cal_weights.pt",
                      "--cal_weight_key", "omega_disc"],
     {"cal_weight_key": "omega_disc", "cal_weight_shuffle": 0}),
    ("d1stabShuf_cal16", ["--cal_weight_file", "cache/CUB_cal_weights.pt",
                          "--cal_weight_shuffle", "11"],
     {"cal_weight_key": "omega_stability", "cal_weight_shuffle": 11}),
    ("d1discShuf_cal16", ["--cal_weight_file", "cache/CUB_cal_weights.pt",
                          "--cal_weight_key", "omega_disc", "--cal_weight_shuffle", "11"],
     {"cal_weight_key": "omega_disc", "cal_weight_shuffle": 11}),
    ("d2orth_cal16", ["--cal_residual", "domain_orth"], {"cal_residual": "domain_orth"}),
    ("d2rorth_cal16", ["--cal_residual", "random_orth", "--cal_proj_seed", "3"],
     {"cal_residual": "random_orth", "cal_proj_seed": 3}),
    # ---- 扩展验证 (外审 58ce163 预批准: 修正评价后 D2 语义判据仍不过 → 有限 λ 扫描, 不放宽语义目标) ----
    ("d1U01_cal16", ["--lambda_cal", "0.1"], {"lambda_cal": 0.1}),
    ("d2orth_l003", ["--cal_residual", "domain_orth", "--lambda_cal", "0.03"],
     {"cal_residual": "domain_orth", "lambda_cal": 0.03}),
    ("d2orth_l01", ["--cal_residual", "domain_orth", "--lambda_cal", "0.1"],
     {"cal_residual": "domain_orth", "lambda_cal": 0.1}),
    ("d2rorth_l003", ["--cal_residual", "random_orth", "--lambda_cal", "0.03",
                      "--cal_proj_seed", "3"],
     {"cal_residual": "random_orth", "lambda_cal": 0.03, "cal_proj_seed": 3}),
    ("d2rorth_l01", ["--cal_residual", "random_orth", "--lambda_cal", "0.1",
                     "--cal_proj_seed", "3"],
     {"cal_residual": "random_orth", "lambda_cal": 0.1, "cal_proj_seed": 3}),
]
DATASETS = ("CUB",)
SEEDS = (1,)


def build_runs():
    runs = []
    for tag, extra, expect_extra in ARMS:
        expect = {"epochs": 100, "batch_size": 128, "alpha": 1.0, "model_selection": "final",
                  "cal_rank": 16, "concept_dict": "real", "seed": 1, "tau": 0.8, "lambda_inv": 1.0}
        expect.update(expect_extra)
        for ds in DATASETS:
            for seed in SEEDS:
                json_name = f"{ds}_{tag}_seed{seed}.json"
                args = ["--dataset", ds, "--CBM_type", "clip_cbm_subspace",
                        "--ch4_mode", "ddo", "--tau", "0.8",
                        "--cal_rank", "16", "--lambda_cal", "0.01", "--lambda_inv", "1.0",
                        "--epochs", "100", "--batch_size", "128",
                        "--alpha", "1.0", "--beta", "0", "--seed", str(seed),
                        "--model_selection", "final", "--concept_dict", "real", "--no_legacy_ckpt",
                        "--CLIP_type", CLIP, "--run_tag", tag]
                runs.append((json_name, args + extra, expect))
    return runs


def main():
    parser = argparse.ArgumentParser()
    opt = parser.parse_args()
    runs = build_runs()
    print(f"P4+ CUB 初筛: {len(runs)} runs (uniform λ0.01 基线复用 leakReal_cal16)", flush=True)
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
    print("下一步: 逐臂 eval_concept_alignment (Pearson) 对比", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
