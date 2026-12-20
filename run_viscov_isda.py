# -*- coding: utf-8 -*-
"""视觉协方差对照 (VisCov-ISDA) 的批量跑: 视觉协方差椭球上的 ISDA, {0.5, 1, 2, 4, 8} 倍 × 3 个种子 = 15 run / 数据集。

协议与第十二轮的跨数据集 ISDA (run_matrix.py 的 p4_* 矩阵) 逐项相同 (COMMON + EQUAL + P1 的四个开关),
只换三样: 椭球 (--ld_ell vis_full)、λ (viscov_calibrate.py 的输出)、标定文件 (--ld_calib)。
训练期间不评估目标域 (--target_eval none), 保存分类头 (--save_head); 目标域结果在源域选参文件提交之后,
用 viscov_report.py --stage final 事后评估。

用法 (在仓库根目录、trl4060 环境下):
  python run_viscov_isda.py --dataset PACS --smoke          1 个 epoch 的冒烟 (1 倍强度, seed 1), 打印检查结果
  python run_viscov_isda.py --dataset PACS --dry_run        只打印每个 run 的完成状态
  python run_viscov_isda.py --dataset PACS [--max_runs N]   正式跑: 已完成的自动跳过; 同一数据集同时只允许一个实例
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from run_matrix import COMMON, EQUAL, expected
from run_status import RunLock, result_is_complete

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
DATASETS = ("CUB", "PACS", "LADV", "AWA2", "LADA")
SEEDS = (1, 2, 3)
MULT = (("0.5", "x0p5"), ("1", "x1"), ("2", "x2"), ("4", "x4"), ("8", "x8"))
OUT_DIR = os.path.join(ROOT, "experiment_results", "VisCov-ISDA")
SMOKE_TAG = "viscov_smoke"


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def calib_path(ds):
    return os.path.join(OUT_DIR, f"calibration_{ds}.json")


def load_calib(ds):
    p = calib_path(ds)
    assert os.path.exists(p), f"缺少标定文件 {p} —— 先运行: python viscov_calibrate.py --dataset {ds}"
    with open(p, encoding="utf-8") as f:
        cal = json.load(f)
    assert cal["dataset"] == ds and cal["all_checks_passed"] is True, f"{p}: 数据集不符或标定检查未通过"
    return cal, p


def args_by_strength(ds):
    """COMMON 之外的全部参数, 按强度标签索引 (不含 dataset / seed / run_tag)。"""
    cal, p = load_calib(ds)
    cache = os.path.join("cache", f"{ds}_train_aug.pt")
    p1 = ["--target_eval", "none", "--save_head", "--train_subset_cache", cache, "--source_val_cache", cache]
    if ds == "PACS":                                  # 小数据集沿用历史协议 (batch 128); 其余 batch 256
        p1 = ["--batch_size", "128"] + p1
    out = {}
    for m, tag in MULT:
        out[tag] = EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "vis_full",
                            "--ld_lam", repr(float(cal["arms"]["isda_vis"]["scan"][m])), "--ld_calib", p] + p1
    return out


def jobs_for(ds):
    jobs = []
    ab = args_by_strength(ds)
    for m, tag in MULT:
        name_tag = f"viscov_isda_{tag}"
        argv = COMMON + ab[tag]
        for s in SEEDS:
            name = f"{ds}_{name_tag}_seed{s}"
            jobs.append({"run": name, "tag": name_tag, "seed": s, "strength": m, "argv": argv,
                         "path": os.path.join(ROOT, "logs", "results", name + ".json"),
                         "head": os.path.join(ROOT, "logs", "heads", name + ".pt"),
                         "expect": expected(argv, ds, s, name_tag)})
    return jobs


def launch(ds, tag, seed, argv, log_name):
    os.makedirs(os.path.join(OUT_DIR, "driver_logs"), exist_ok=True)
    log = os.path.join(OUT_DIR, "driver_logs", log_name + ".log")
    cmd = [PY, "-u", "main_cached.py", "--dataset", ds, "--seed", str(seed), "--run_tag", tag] + argv
    print("  命令: " + " ".join(cmd), flush=True)
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, log


def smoke(ds):
    """1 个 epoch: 只验证新代码路径能跑通并正确记录; 不产生任何结论。"""
    args_by_strength(ds)                               # 先核对标定文件
    name = f"{ds}_{SMOKE_TAG}_seed1"
    path = os.path.join(ROOT, "logs", "results", name + ".json")
    head = os.path.join(ROOT, "logs", "heads", name + ".pt")
    for p in (path, head):
        assert not os.path.exists(p), f"冒烟产物已存在, 先处理后再跑: {p}"
    argv = COMMON + args_by_strength(ds)["x1"] + ["--epochs", "1"]     # 末尾的 --epochs 覆盖 COMMON 里的 100
    rc, log = launch(ds, SMOKE_TAG, 1, argv, name)
    if rc != 0 or not os.path.exists(path):
        print(f"SMOKE: FAIL  退出码 {rc}; 日志 {log}")
        return 1
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    with open(calib_path(ds), encoding="utf-8") as f:
        cal = json.load(f)
    ok = True

    def check(label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD ") + label + ("  [%s]" % detail if detail else ""))

    ldc = res.get("ld_config") or {}
    gen = ldc.get("generator") or {}
    check("status == completed 且完成 1 个 epoch", res.get("status") == "completed" and res.get("completed_epochs") == 1,
          f"status={res.get('status')}, epochs={res.get('completed_epochs')}")
    check("椭球为 vis_full", gen.get("ell") == "vis_full", f"ell={gen.get('ell')}, r={gen.get('r')}")
    vc = ldc.get("visual_cov") or {}
    check("记录了视觉协方差, 样本数等于训练子集样本数",
          vc.get("n_samples") == res["train_subset"]["n_train"] and bool(ldc.get("G_vis_sha256")),
          f"n_samples={vc.get('n_samples')}, n_train={res['train_subset']['n_train']}, 有效秩={vc.get('effective_rank')}")
    check("λ 等于标定文件的 1 倍强度",
          float(res["run_config"]["ld_lam"]) == float(cal["arms"]["isda_vis"]["scan"]["1"]),
          f"{res['run_config']['ld_lam']!r}")
    check("标定文件的 sha256 与记录一致", (ldc.get("calibration") or {}).get("sha256") == sha256_file(calib_path(ds)))
    check("结果里没有任何目标域数字", res.get("target_acc") is None
          and (res.get("final_diag") or {}).get("target_acc") is None
          and all(e.get("target_acc") is None for e in res["epoch_metrics"]))
    check("分类头已保存", os.path.exists(head))
    check("源域验证评估已写入 (7 种扰动)", sorted((res.get("source_val") or {}).get("aug", {})) == sorted(
        ["solarize", "equalize", "posterize", "autocontrast", "grayscale", "blur", "colorjitter"]))
    print(f"  (git 记录: {res.get('git')}; 用时 {res.get('elapsed_seconds')} s)")
    print(f"SMOKE: {'PASS' if ok else 'FAIL'}   冒烟产物 (检查通过后删除): {path} ; {head}")
    return 0 if ok else 1


def drive(ds, max_runs):
    jobs = jobs_for(ds)
    print(f"[VisCov-ISDA {ds}] {len(jobs)} 个 run", flush=True)
    lock = RunLock(os.path.join(ROOT, "logs", "locks", f"viscov_{ds}.lock"), what=f"VisCov-ISDA 对照 {ds}")
    try:
        with lock:
            t0 = time.time()
            done = skipped = failed = 0
            failures = []
            for i, j in enumerate(jobs):
                lock.heartbeat()
                if result_is_complete(j["path"], j["expect"]):
                    skipped += 1
                    print(f"[skip {i + 1}/{len(jobs)}] {j['run']}", flush=True)
                    continue
                print(f"[run  {i + 1}/{len(jobs)}] {j['run']}  {time.strftime('%H:%M:%S')}", flush=True)
                rc, log = launch(ds, j["tag"], j["seed"], j["argv"], j["run"])
                ok = rc == 0 and result_is_complete(j["path"], j["expect"])
                done += int(ok)
                failed += int(not ok)
                if not ok:
                    failures.append(j["run"])
                print(f"       -> {'OK' if ok else 'FAIL (exit %s)' % rc}  (日志 {os.path.relpath(log, ROOT)})", flush=True)
                if max_runs and (done + failed) >= max_runs:
                    print(f"[--max_runs {max_runs}] 已达到本次上限, 停止 (下次调用自动续跑)", flush=True)
                    break
            print(f"\n新完成 {done} | 跳过 {skipped} | 失败 {failed} | 耗时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)
            if failures:
                print("失败: " + ", ".join(failures), flush=True)
                return 1
    except RuntimeError as e:
        print(f"{e}", flush=True)
        return 2
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max_runs", type=int, default=0)
    opt = ap.parse_args()
    os.chdir(ROOT)
    if opt.smoke:
        return smoke(opt.dataset)
    jobs = jobs_for(opt.dataset)
    if opt.dry_run:
        n_done = 0
        for j in jobs:
            done = result_is_complete(j["path"], j["expect"])
            n_done += int(done)
            print(f"  {'[完成] ' if done else '[待跑] '}{j['run']}: {' '.join(j['argv'])}")
        print(f"已完成 {n_done} / {len(jobs)}")
        return 0
    return drive(opt.dataset, opt.max_runs)


if __name__ == "__main__":
    sys.exit(main())
