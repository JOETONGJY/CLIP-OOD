"""§2o 第一阶段 I0-I4 验证矩阵 (RESULTS.md §2o 预注册; 外审 cfcf21a 批准)。

I0 DDO+Aug      → main_cached  (clip_cbm, weight_mode none)
I1 原始SRDA+Aug  → main_spda    (adapter none, 即原始 SRDA + 匹配增强)
I2 SRDA+Free    → main_spda    (--adapter free)
I3 SRDA+QProt   → main_spda    (--adapter q_protected)
I4 SRDA+Dual    → main_spda    (--adapter dual_protected)

公共协议 (§2o 预注册): batch 128 / epochs 100 / alpha 1 / beta 0 / tau 0.8 / protect_k 0 /
train_core 训练 + heldout_val 源域评估 (R_joint 选参) / target_eval none (目标域事后评估) /
aug_subspace _traincore / lambda_aug_ce 匹配增强 / no_legacy_ckpt / save_head。

断点续跑: logs/results/{ds}_{tag}_aug_seed{n}.json 已存在则跳过; 单 run 失败记录不中断矩阵。
用法: python run_i_matrix_phase1.py [--datasets CUB,PACS] [--seeds 1,2,3]
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

CLIP = os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt"))


def build_runs(datasets, seeds, lambda_aug_ce, suffix="aug"):
    runs = []
    for ds in datasets:
        common = ["--dataset", ds, "--batch_size", "128", "--epochs", "100",
                  "--alpha", "1", "--beta", "0", "--tau", "0.8", "--protect_k", "0",
                  "--train_subset_cache", f"cache/{ds}_train_aug.pt",
                  "--source_val_cache", f"cache/{ds}_train_aug.pt",
                  "--aug_subspace_file", f"cache/aug_subspace_{ds}_traincore.pt",
                  "--target_eval", "none", "--lambda_aug_ce", str(lambda_aug_ce),
                  "--no_legacy_ckpt", "--save_head", "--CLIP_type", CLIP]
        spec = [
            ("I0", [sys.executable, "main_cached.py", *common, "--CBM_type", "clip_cbm",
                    "--weight_mode", "none"], {"adapter": "none", "cal_rank": 0}),
            ("I1", [sys.executable, "main_spda.py", *common, "--CBM_type", "clip_cbm_subspace",
                    "--ch4_mode", "full_align", "--adapter", "none"],
             {"adapter": "none", "cal_rank": 0}),
            ("I2", [sys.executable, "main_spda.py", *common, "--CBM_type", "clip_cbm_subspace",
                    "--ch4_mode", "full_align", "--adapter", "free"],
             {"adapter": "free", "cal_rank": 0}),
            ("I3", [sys.executable, "main_spda.py", *common, "--CBM_type", "clip_cbm_subspace",
                    "--ch4_mode", "full_align", "--adapter", "q_protected"],
             {"adapter": "q_protected", "cal_rank": 0}),
            ("I4", [sys.executable, "main_spda.py", *common, "--CBM_type", "clip_cbm_subspace",
                    "--ch4_mode", "full_align", "--adapter", "dual_protected"],
             {"adapter": "dual_protected", "cal_rank": 0}),
            # §2o 第二阶段 (Adapter×P4 2×2): I5/I6 开 P4 (cal16, 第四章定稿口径 λ_cal=0.01)
            ("I5", [sys.executable, "main_spda.py", *common, "--CBM_type", "clip_cbm_subspace",
                    "--ch4_mode", "full_align", "--adapter", "none",
                    "--cal_rank", "16", "--lambda_cal", "0.01"],
             {"adapter": "none", "cal_rank": 16}),
            ("I6", [sys.executable, "main_spda.py", *common, "--CBM_type", "clip_cbm_subspace",
                    "--ch4_mode", "full_align", "--adapter", "free",
                    "--cal_rank", "16", "--lambda_cal", "0.01"],
             {"adapter": "free", "cal_rank": 16}),
            # §2r I7 (DDO+Free 核心对照): 同一 Adapter 接 DDO 基座 (main_cached 单头管线)
            ("I7", [sys.executable, "main_cached.py", *common, "--CBM_type", "clip_cbm",
                    "--weight_mode", "none", "--adapter", "free"],
             {"adapter": "free", "cal_rank": 0}),
            # §2s DDO+Free 重跑 (v1 I7 类继承缺陷勘误, RESULTS §2s): tag 区分, 旧 I7_r2 保留为普通CBM+Free 对照
            ("I7ddo", [sys.executable, "main_cached.py", *common, "--CBM_type", "clip_cbm",
                       "--weight_mode", "none", "--adapter", "free"],
             {"adapter": "free", "cal_rank": 0}),
        ]
        for tag, cmd, extra in spec:
            for seed in seeds:
                expect = {"dataset": ds, "seed": seed, "epochs": 100,
                          "lambda_aug_ce": lambda_aug_ce, "CBM_type": cmd[cmd.index("--CBM_type") + 1],
                          **extra}
                runs.append((f"{ds}_{tag}_{suffix}_seed{seed}",
                             [*cmd, "--seed", str(seed), "--run_tag", f"{tag}_{suffix}"],
                             expect))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="CUB,PACS")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--lambda_aug_ce", type=float, default=0.5)
    ap.add_argument("--arms", default="I0,I1,I2,I3,I4",
                    help="逗号分隔; 第二阶段用 --arms I5,I6 (P4 cal16)")
    ap.add_argument("--run_suffix", default="aug",
                    help="run_tag 后缀; §2q 公平性重跑用 r2 (新 tag, 不覆盖旧结果)")
    args = ap.parse_args()
    runs = build_runs(args.datasets.split(","), [int(s) for s in args.seeds.split(",")],
                      args.lambda_aug_ce, suffix=args.run_suffix)
    selected = {a.strip() for a in args.arms.split(",")}
    runs = [r for r in runs if r[0].split("_")[1] in selected]
    t0 = time.time()
    n_ok = n_skip = n_fail = 0
    for name, cmd, expect in runs:
        result_path = os.path.join("logs", "results", f"{name}.json")
        if os.path.exists(result_path):
            # §2q (外审): resume 前核对配置 —— 只看文件存在会误读不同配置的旧结果
            try:
                prev = json.load(open(result_path, encoding="utf-8"))
                rc = prev.get("run_config", {})
                bad = {k: (rc.get(k), v) for k, v in expect.items() if rc.get(k) != v}
            except Exception:                                  # noqa: BLE001
                bad = {"json": "unreadable"}
            if bad:
                print(f"[refuse] {name} 配置不一致 {bad} —— 请改 --run_suffix 或删除旧文件", flush=True)
                sys.exit(1)
            print(f"[skip] {name} (结果已存在, 配置核对通过)", flush=True)
            n_skip += 1
            continue
        print(f"[run] {name}", flush=True)
        log_path = os.path.join("logs", f"i_matrix_{name}.log")
        with open(log_path, "w", encoding="utf-8") as lf:
            ret = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=os.getcwd())
        if ret.returncode == 0 and os.path.exists(result_path):
            n_ok += 1
            print(f"  [ok] {name} (累计 {round(time.time()-t0, 0)}s)", flush=True)
        else:
            n_fail += 1
            print(f"  [FAIL] {name} rc={ret.returncode} (日志 {log_path})", flush=True)
    print(f"=== I 矩阵第一阶段完成: ok={n_ok} skip={n_skip} fail={n_fail} "
          f"({round(time.time()-t0, 1)}s) ===", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
