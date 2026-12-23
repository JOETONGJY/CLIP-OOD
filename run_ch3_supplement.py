# -*- coding: utf-8 -*-
"""第三章补充实验驱动 (2026-12-23 计划 §4 首批): A 概念特征 Mixup / B RandConv / C 混合比例 β。

全部为预设单配置 (未做强度搜索, 选参=预设, 见 §6 selection 口径), 与主实验同划分/缓存/预算/种子:
  A. sup_mixup      5 数据集 × 3 seeds = 15   概念特征 Mixup (Beta(0.2,0.2), 干净特征, 无 LD)
  B. sup_randconv   5 数据集 × 3 seeds = 15   RandConv 配对视图 CE (lambda_aug_ce=1, 官方 RC_mix 配置)
  C. sup_beta025/75 5 数据集 × 3 seeds × 2 = 30  hybrid 椭球 β 语言权重 0.25/0.75, 固定 1× 标定强度
  D. HybridRand-LADA 5 强度 × 3 seeds = 15    由 run_hybridrand_isda.py 承接 (--dataset LADA), 不在本驱动

用法:
  python run_ch3_supplement.py --arm A            # 单臂
  python run_ch3_supplement.py --arm A --arm B --arm C
  python run_ch3_supplement.py --arm C --dataset LADA --smoke
产物: logs/results/{ds}_{tag}_seed{s}.json + experiment_results/Ch3-Supplement/presets.json
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from run_matrix import EQUAL, expected  # noqa: E402
from run_status import result_is_complete  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA"]
SEEDS = (1, 2, 3)
LOG_DIR = os.path.join(ROOT, "experiment_results", "Ch3-Supplement", "driver_logs")


def p1(ds):
    cache = os.path.join("cache", f"{ds}_train_aug.pt")
    p = ["--target_eval", "none", "--save_head", "--no_save_model",
         "--train_subset_cache", cache, "--source_val_cache", cache]
    if ds == "PACS":
        p = ["--batch_size", "128"] + p
    return p


def beta_lam(ds, beta):
    cal = os.path.join("experiment_results", "Hybrid-ISDA", f"calibration_{ds}_beta{str(beta).replace('.', '')}.json")
    with open(cal, encoding="utf-8") as f:
        lam = float(json.load(f)["lam_pen_hybrid"])
    return cal, repr(lam)


def jobs_for(arm, beta=None, only_ds=None, smoke=False):
    out = []
    for ds in (DSS if only_ds is None else [only_ds]):
        for s in SEEDS:
            if arm == "A":
                # 与 CE-Only 等价臂同口径: EQUAL + 显式 alpha=0 (纯 CE + 概念 Mixup, 无 LD/正则)
                tag, argv = "sup_mixup", EQUAL + ["--alpha", "0", "--train_mixup",
                                                  "--mixup_alpha", "0.2"] + p1(ds)
            elif arm == "B":
                aug = os.path.join("cache", f"{ds}_train_aug_randconv.pt")
                tag, argv = "sup_randconv", EQUAL + ["--alpha", "0", "--lambda_aug_ce", "1.0",
                                                     "--aug_cache_path", aug] + p1(ds)
            elif arm == "C":
                cal, lam = beta_lam(ds, beta)
                tag = f"sup_hybrid_beta{str(beta).replace('.', '')}"
                argv = EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "hybrid",
                                "--ld_eta", repr(float(beta)),
                                "--ld_lam", lam, "--ld_calib", cal] + p1(ds)
            else:
                raise ValueError(arm)
            if smoke:
                argv += ["--epochs", "1"]
            out.append({"ds": ds, "seed": s, "tag": tag, "argv": argv,
                        "run": f"{ds}_{tag}_seed{s}"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, choices=("A", "B", "C"))
    ap.add_argument("--beta", type=float, action="append", default=None,
                    help="C 臂的 β 值 (默认 0.25 与 0.75 各跑一遍)")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--smoke", action="store_true", help="1 epoch 冒烟 (不写正式 presets)")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    betas = a.beta if a.beta else ([0.25, 0.75] if "C" in a.arm else [])
    os.makedirs(LOG_DIR, exist_ok=True)

    all_jobs = []
    for arm in a.arm:
        if arm == "C":
            for b in betas:
                all_jobs += [(f"C_beta{b}", j) for j in jobs_for("C", beta=b, only_ds=a.dataset or None)]
        else:
            all_jobs += [(arm, j) for j in jobs_for(arm, only_ds=a.dataset or None)]
    presets = {}
    pj = os.path.join(ROOT, "experiment_results", "Ch3-Supplement", "presets.json")
    if os.path.exists(pj) and not a.smoke:
        with open(pj, encoding="utf-8") as f:
            presets = json.load(f)

    n_done = n_new = 0
    for armkey, j in all_jobs:
        rp = os.path.join("logs", "results", f"{j['run']}.json")
        hp = os.path.join("logs", "heads", f"{j['run']}.pt")
        exp = expected(["--dataset", j["ds"], "--seed", str(j["seed"]), "--run_tag", j["tag"]] + j["argv"],
                       j["ds"], j["seed"], j["tag"])
        if os.path.exists(rp) and os.path.exists(hp) and result_is_complete(rp, exp):
            n_done += 1
            continue
        if a.dry_run:
            print(f"[dry] {j['run']}: {' '.join(exp.keys())[:110]}")
            continue
        cmd = [PY, "-u", "main_cached.py", "--dataset", j["ds"], "--seed", str(j["seed"]),
               "--run_tag", j["tag"]] + j["argv"]
        log = os.path.join(LOG_DIR, f"{j['run']}.log")
        # 预登记: 开跑前先落 presets (中断不丢登记; 预注册纪律)
        presets[j["run"]] = {"arm": armkey, "tag": j["tag"], "seed": j["seed"], "dataset": j["ds"],
                             "selection": "preset (单配置, 未做强度搜索)",
                             "argv": j["argv"], "log": os.path.relpath(log, ROOT)}
        if not a.smoke:
            with open(pj, "w", encoding="utf-8") as f:
                json.dump(presets, f, ensure_ascii=False, indent=1)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        if rc != 0 or not (os.path.exists(rp) and os.path.exists(hp) and result_is_complete(rp, exp)):
            print(f"[FAIL] {j['run']} rc={rc} -> {log}", flush=True)
            return 1
        n_new += 1
        print(f"[ok] {j['run']}  ({time.time() - t0:.0f}s)", flush=True)
    if not a.dry_run and not a.smoke:
        presets["_meta"] = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "note": "Ch3-Supplement 首批: 预设配置登记 (A/B/C 臂; 无源域选参, 训前登记)",
                            "sha256_of_this_run": hashlib.sha256(
                                json.dumps(all_jobs, sort_keys=True, default=str).encode()).hexdigest()[:16]}
        with open(pj, "w", encoding="utf-8") as f:
            json.dump(presets, f, ensure_ascii=False, indent=1)
    print(f"完成: 新跑 {n_new} / 已完成跳过 {n_done} / 总计 {len(all_jobs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
