# -*- coding: utf-8 -*-
"""第三章补充实验驱动 (2026-12-23 计划 §4 首批): A 概念特征 Mixup / B RandConv / C 混合比例 β。

全部为预设单配置 (未做强度搜索, 选参=预设, 见 §6 selection 口径), 与主实验同划分/缓存/预算/种子:
  A. sup_mixup      5 数据集 × 3 seeds = 15   概念特征 Mixup (Beta(0.2,0.2), 干净特征, 无 LD)
  B. sup_randconv   5 数据集 × 3 seeds = 15   RandConv 配对视图 CE (lambda_aug_ce=1, 官方 RC_mix 配置)
  C. sup_beta025/75 5 数据集 × 3 seeds × 2 = 30  hybrid 椭球 β 语言权重 0.25/0.75, 固定 1× 标定强度
  D. HybridRand-LADA 5 强度 × 3 seeds = 15    由 run_hybridrand_isda.py 承接 (--dataset LADA), 不在本驱动
  I. sup_ident_x4  LADA × 3 seeds = 3          各向同性椭球对照 (计划 §5 P1): 固定 4× 与语言椭球@4× 同强度配对,
                                              λ 取已有 stage1c 标定的 isda_identity 臂 (未搜索), 数据集固定 LADA

用法:
  python run_ch3_supplement.py --arm A            # 单臂
  python run_ch3_supplement.py --arm A --arm B --arm C
  python run_ch3_supplement.py --arm C --dataset LADA --smoke
  python run_ch3_supplement.py --arm I --smoke    # 各向同性对照冒烟 (--dataset 对 I 臂无效, 固定 LADA)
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


def ident_lam():
    """LADA 各向同性椭球在 4× 的 λ: 取已有 stage1c 标定的 isda_identity 臂 (与语言/随机臂同一标定规则)。"""
    cal = os.path.join(ROOT, "experiment_results", "Stage1C-Radius", "stage1c_calibration_LADA.json")
    with open(cal, encoding="utf-8") as f:
        c = json.load(f)
    assert c["dataset"] == "LADA" and c["all_checks_passed"] is True, "LADA 的 stage1c 标定不符或未通过自检"
    return cal, repr(float(c["arms"]["isda_identity"]["scan"]["4"]))


def jobs_for(arm, beta=None, only_ds=None, smoke=False):
    out = []
    if arm == "I":                              # 各向同性对照只在 LADA 上做 (计划 §5 P1)
        only_ds = "LADA"
    for ds in (DSS if only_ds is None else [only_ds]):
        for s in (SEEDS[:1] if smoke else SEEDS):     # 冒烟只跑 seed 1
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
            elif arm == "I":
                # 与 P4 矩阵 ident 臂同构 (EQUAL + alpha 0 + ld isda/identity + λ + 标定), 仅强度固定为 4×
                cal, lam = ident_lam()
                tag, argv = "sup_ident_x4", EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "identity",
                                                     "--ld_lam", lam, "--ld_calib", cal] + p1(ds)
            else:
                raise ValueError(arm)
            if smoke:                                # 冒烟: 1 epoch、独立 run 名 (不与正式 run 同名)
                tag, argv = f"{tag}_smoke", argv + ["--epochs", "1"]
            out.append({"ds": ds, "seed": s, "tag": tag, "argv": argv,
                        "run": f"{ds}_{tag}_seed{s}"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, choices=("A", "B", "C", "I"))
    ap.add_argument("--beta", type=float, action="append", default=None,
                    help="C 臂的 β 值 (默认 0.25 与 0.75 各跑一遍)")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--smoke", action="store_true", help="冒烟 (1 epoch、只跑 seed 1、run 名带 _smoke; 不登记)")
    ap.add_argument("--register_only", action="store_true",
                    help="只把本批配置登记进 presets.json, 不启动训练。用法: 登记 → git 提交 → 再正式运行, "
                         "训练记录即为干净代码态下的预登记配置")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    betas = a.beta if a.beta else ([0.25, 0.75] if "C" in a.arm else [])
    os.makedirs(LOG_DIR, exist_ok=True)

    all_jobs = []
    for arm in a.arm:
        if arm == "C":
            for b in betas:
                all_jobs += [(f"C_beta{b}", j) for j in jobs_for("C", beta=b, only_ds=a.dataset or None,
                                                                 smoke=a.smoke)]
        else:
            all_jobs += [(arm, j) for j in jobs_for(arm, only_ds=a.dataset or None, smoke=a.smoke)]
    presets = {}
    pj = os.path.join(ROOT, "experiment_results", "Ch3-Supplement", "presets.json")
    if os.path.exists(pj) and not a.smoke:
        with open(pj, encoding="utf-8") as f:
            presets = json.load(f)

    n_done = n_new = n_reg = 0
    for armkey, j in all_jobs:
        rp = os.path.join("logs", "results", f"{j['run']}.json")
        hp = os.path.join("logs", "heads", f"{j['run']}.pt")
        exp = expected(["--dataset", j["ds"], "--seed", str(j["seed"]), "--run_tag", j["tag"]] + j["argv"],
                       j["ds"], j["seed"], j["tag"])
        complete = bool(os.path.exists(rp) and os.path.exists(hp) and result_is_complete(rp, exp))
        if complete:
            n_done += 1
        if a.dry_run:
            print(f"[dry] {j['run']}: {' '.join(exp.keys())[:110]}")
            continue
        cmd = [PY, "-u", "main_cached.py", "--dataset", j["ds"], "--seed", str(j["seed"]),
               "--run_tag", j["tag"]] + j["argv"]
        log = os.path.join(LOG_DIR, f"{j['run']}.log")
        if not a.smoke:
            # 登记: 开跑前先落 presets (中断不丢登记); 已完成但尚未登记的 run 在这里补登记
            if j["run"] not in presets:
                n_reg += 1
                if n_reg == 1:          # 本批次首次登记时盖批次指纹 (先于任何训练; 只登记未跑的续跑不会重复盖)
                    arms_key = "+".join(sorted({ak.split("_beta")[0] for ak, _ in all_jobs}))
                    meta = presets.setdefault("_meta", {})
                    if "sha256_of_this_run" in meta and "batches" not in meta:
                        # 旧版扁平 _meta (首批 A/B/C) 原样保留, 迁入 batches 一份
                        meta["batches"] = [{"arms": "A+B+C", "created": meta.get("created"),
                                            "sha256_of_jobs": meta["sha256_of_this_run"], "legacy_flat_meta": True}]
                    meta.setdefault("batches", []).append({
                        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": arms_key, "n_jobs": len(all_jobs),
                        "sha256_of_jobs": hashlib.sha256(
                            json.dumps(all_jobs, sort_keys=True, default=str).encode()).hexdigest()[:16]})
            presets[j["run"]] = {"arm": armkey, "tag": j["tag"], "seed": j["seed"], "dataset": j["ds"],
                                 "selection": "preset (单配置, 未做强度搜索)",
                                 "argv": j["argv"], "log": os.path.relpath(log, ROOT)}
            with open(pj, "w", encoding="utf-8") as f:
                json.dump(presets, f, ensure_ascii=False, indent=1)
        if a.register_only:
            continue
        if complete:
            continue
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        if rc != 0 or not (os.path.exists(rp) and os.path.exists(hp) and result_is_complete(rp, exp)):
            print(f"[FAIL] {j['run']} rc={rc} -> {log}", flush=True)
            return 1
        n_new += 1
        print(f"[ok] {j['run']}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"完成: 新跑 {n_new} / 已完成跳过 {n_done} / 总计 {len(all_jobs)}"
          + (f" / 新登记 {n_reg}" if n_reg else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
