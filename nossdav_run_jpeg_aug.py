"""P2-A: JPEG-Aug 三臂训练驱动 (CE / DDO / DuPo × 真实 JPEG 视图增强, protocol.md v1.2)。

臂 (λ_aug_ce=1, 视图 cache/{ds}_train_aug_jpeg.pt, 5 质量 {30,45,60,75,90} 均匀随机):
  ce      CE-Only + JPEGAug            α=0
  ddo     DDO + JPEGAug                α = DDO 论文口径 (selection json 解析: PACS 1 / CUB 2)
  hybrid  DuPo + JPEGAug               hybrid, λ = DuPo 论文口径强度 (calibration json: PACS 2× / CUB 4×)
其余训练条件与 run_matrix COMMON / run_hybrid_isda.py p1 逐项一致 (100 ep, final 选模,
不读目标域, 头存 logs/heads)。run 名 {ds}_jpeg_aug_{arm}_seed{s}。

预注册纪律: presets 登记先于训练, 首次登记盖批次指纹; RunLock 单实例; 断点续跑跳过已完成。

用法:
  python nossdav_run_jpeg_aug.py --dataset CUB --register_only   # 只登记 (先 git 提交)
  python nossdav_run_jpeg_aug.py --dataset CUB --smoke           # 1 epoch 冒烟
  python nossdav_run_jpeg_aug.py --dataset CUB [--max_runs N]    # 正式 (断点续跑)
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

from nossdav_common import resolve_heads  # noqa: E402
from run_matrix import COMMON, EQUAL, expected  # noqa: E402
from run_status import result_is_complete, RunLock, git_info  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
OUT_DIR = os.path.join(ROOT, "experiment_results", "NOSSDAV2027")
PRESETS = os.path.join(OUT_DIR, "presets_jpeg_aug.json")
ARMS = ("ce", "ddo", "hybrid")
SEEDS = (1, 2, 3)


def paper_config(ds):
    """从论文口径头映射解析 DDO 的 α 与 DuPo 的强度倍数。"""
    hm = resolve_heads(ds)
    alpha = int(hm["DDO"]["strength"].split("=")[1])
    mult = float(hm["DuPo"]["strength"].split("×")[0])
    return alpha, mult


def hybrid_lam_repr(ds, mult):
    p = os.path.join(ROOT, "experiment_results", "Hybrid-ISDA", f"calibration_{ds}.json")
    assert os.path.exists(p), f"缺少标定文件 {p}"
    with open(p, encoding="utf-8") as f:
        cal = json.load(f)
    assert cal["dataset"] == ds and cal["all_checks_passed"] is True
    return repr(float(cal["arms"]["isda_hybrid"]["scan"][f"{mult:g}"])), p


def arm_argv(ds, arm):
    alpha, mult = paper_config(ds)
    aug_cache = os.path.join("cache", f"{ds}_train_aug_jpeg.pt")
    p1 = ["--target_eval", "none", "--save_head",
          "--train_subset_cache", os.path.join("cache", f"{ds}_train_aug.pt"),
          "--source_val_cache", os.path.join("cache", f"{ds}_train_aug.pt")]
    if ds == "PACS":
        p1 = ["--batch_size", "128"] + p1
    aug = ["--lambda_aug_ce", "1", "--aug_cache_path", aug_cache]
    if arm == "ce":
        extra = ["--alpha", "0"]
    elif arm == "ddo":
        extra = ["--alpha", str(alpha)]
    else:
        lam, calpath = hybrid_lam_repr(ds, mult)
        extra = ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "hybrid",
                 "--ld_lam", lam, "--ld_calib", calpath]
    return EQUAL + extra + p1 + aug


def jobs_for(ds):
    out = []
    for arm in ARMS:
        argv = COMMON + arm_argv(ds, arm)
        tag = f"jpeg_aug_{arm}"
        for s in SEEDS:
            name = f"{ds}_{tag}_seed{s}"
            out.append({"run": name, "arm": arm, "tag": tag, "seed": s, "dataset": ds, "argv": argv,
                        "path": os.path.join(ROOT, "logs", "results", name + ".json"),
                        "head": os.path.join(ROOT, "logs", "heads", name + ".pt"),
                        "expect": expected(argv, ds, s, tag)})
    return out


def aug_cache_check(ds):
    """aug 视图缓存必须存在且与 meta 自洽 (qualities + sha256) — 审查 major: 防中途重建混批。"""
    import torch  # noqa: PLC0415
    p = os.path.join("cache", f"{ds}_train_aug_jpeg.pt")
    mp = p.replace(".pt", "_meta.json")
    if not (os.path.exists(p) and os.path.exists(mp)):
        return None, f"缺少 {p} 或 meta — 先运行 nossdav_build_jpeg_views.py"
    with open(mp, encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("qualities") != [30, 45, 60, 75, 90]:
        return None, f"{mp} qualities={meta.get('qualities')} 与预注册不符"
    sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
    if meta.get("cache_sha256") != sha:
        return None, f"{mp} cache_sha256 与实际文件不符 (缓存被改动?)"
    return sha, "ok"


def register(jobs, aug_sha_by_ds):
    os.makedirs(os.path.dirname(PRESETS), exist_ok=True)
    new_rec = {j["run"]: {"run": j["run"], "arm": j["arm"], "seed": j["seed"], "dataset": j["dataset"],
                          "argv": j["argv"]} for j in jobs}
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_info(),
            "protocol": "NOSSDAV2027 protocol.md v1.2 P2-A",
            "fingerprint": hashlib.sha256(
                json.dumps([{k: j[k] for k in ("run", "arm", "seed", "dataset", "argv")}
                            for j in jobs], sort_keys=True).encode()).hexdigest()[:16],
            "n_jobs": len(jobs), "aug_cache_sha256": aug_sha_by_ds}
    if os.path.exists(PRESETS):
        with open(PRESETS, encoding="utf-8") as f:
            old = json.load(f)
        oldp = old.get("presets", {})
        drifted = [r for r, rec in new_rec.items() if r in oldp and oldp[r].get("argv") != rec["argv"]]
        if drifted:
            print(f"[拒绝] 以下 run 的 argv 与已登记 presets 不一致 (预注册漂移): {', '.join(drifted)}\n"
                  "若确需修改配置: 撤销修改或人工重建 presets_jpeg_aug.json 并重新 git 登记。")
            return 1
        oldp.update({r: rec for r, rec in new_rec.items() if r not in oldp})
        old["presets"] = oldp
        # _meta 合并: 按数据集更新 aug_cache_sha256, 不丢后登记数据集 (审查 major)
        oldm = old.get("_meta", {})
        merged_sha = dict(oldm.get("aug_cache_sha256", {}))
        merged_sha.update(meta.get("aug_cache_sha256", {}))
        oldm["aug_cache_sha256"] = merged_sha
        oldm["fingerprint"] = oldm.get("fingerprint", meta["fingerprint"])
        oldm.setdefault("fingerprints", {})["batch_" + time.strftime("%Y%m%d%H%M%S")] = meta["fingerprint"]
        old["_meta"] = oldm
        payload = old
    else:
        payload = {"_meta": meta, "presets": new_rec}
    tmp = PRESETS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    os.replace(tmp, PRESETS)
    print(f"[register] presets -> {PRESETS} ({len(payload['presets'])} 个 run); "
          "请先 git 提交本文件与 protocol.md 再开训")
    return 0


def launch(j, log_name):
    os.makedirs(os.path.join(OUT_DIR, "driver_logs"), exist_ok=True)
    log = os.path.join(OUT_DIR, "driver_logs", log_name + ".log")
    cmd = [PY, "-u", "main_cached.py", "--dataset", j["dataset"], "--seed", str(j["seed"]),
           "--run_tag", j["tag"]] + j["argv"]
    print("  命令: " + " ".join(cmd[:14]) + " ...", flush=True)
    with open(log, "w", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    return r.returncode, log


def smoke(ds):
    """双臂冒烟 (ce + hybrid — hybrid 首次 exercise LD+aug 组合路径), 1 epoch; 核对结果 json 字段。"""
    results = []
    for arm in ("ce", "hybrid"):
        name = f"{ds}_jpeg_aug_smoke_{arm}_seed1"
        path = os.path.join(ROOT, "logs", "results", name + ".json")
        head = os.path.join(ROOT, "logs", "heads", name + ".pt")
        for p in (path, head):
            assert not os.path.exists(p), f"冒烟产物已存在, 先处理: {p}"
        argv = COMMON + arm_argv(ds, arm) + ["--epochs", "1"]
        rc, log = launch({"dataset": ds, "seed": 1, "tag": f"jpeg_aug_smoke_{arm}", "argv": argv}, name)
        ok = rc == 0 and os.path.exists(path) and os.path.exists(head)
        if ok:
            with open(path, encoding="utf-8") as f:
                res = json.load(f)
            rcfg = res.get("run_config", {})
            checks = {
                "lambda_aug_ce == 1": float(rcfg.get("lambda_aug_ce", 0)) == 1.0,
                "aug_cache_path 正确": str(rcfg.get("aug_cache_path", "")).endswith(f"{ds}_train_aug_jpeg.pt"),
                "status completed (1 epoch)": res.get("status") == "completed" and res.get("completed_epochs") == 1,
                "无目标域数字": res.get("target_acc") is None,
            }
            if arm == "hybrid":
                lam, _ = hybrid_lam_repr(ds, paper_config(ds)[1])
                checks["ld_lam == 标定值"] = str(rcfg.get("ld_lam")) == lam
            bad = [k for k, v in checks.items() if not v]
            ok = ok and not bad
            for k, v in checks.items():
                print(f"  {'OK  ' if v else 'BAD '} [{arm}] {k}")
        results.append((arm, ok, log))
        print(f"  [{arm}] -> {'OK' if ok else f'FAIL (exit {rc})'}  (日志 {os.path.relpath(log, ROOT)})")
    fail = [arm for arm, ok, _ in results if not ok]
    if fail:
        print(f"SMOKE: FAIL (臂 {fail})")
        return 1
    print(f"SMOKE: PASS  冒烟产物 (检查通过后删除): logs/results/{ds}_jpeg_aug_smoke_*.json, "
          f"logs/heads/{ds}_jpeg_aug_smoke_*.pt")
    return 0


def drive(ds, max_runs):
    jobs = jobs_for(ds)
    print(f"[JPEG-Aug {ds}] {len(jobs)} 个 run", flush=True)
    lock = RunLock(os.path.join(ROOT, "logs", "locks", f"jpeg_aug_{ds}.lock"), what=f"NOSSDAV JPEG-Aug {ds}")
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
                rc, log = launch(j, j["run"])
                ok = rc == 0 and result_is_complete(j["path"], j["expect"])
                done += int(ok)
                failed += int(not ok)
                if not ok:
                    failures.append(j["run"])
                print(f"       -> {'OK' if ok else f'FAIL (exit {rc})'}  (日志 {os.path.relpath(log, ROOT)})", flush=True)
                if max_runs and (done + failed) >= max_runs:
                    print(f"[--max_runs {max_runs}] 达上限, 停止 (下次自动续跑)", flush=True)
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
    ap.add_argument("--dataset", required=True, choices=["PACS", "CUB"])
    ap.add_argument("--register_only", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max_runs", type=int, default=0)
    ap.add_argument("--allow_any_env", action="store_true",
                    help="豁免 trl4060 环境检查 (协议 v1.1 §6.9 默认强制)")
    a = ap.parse_args()
    if "trl4060" not in sys.executable and not a.allow_any_env:
        print(f"[拒绝] 当前解释器 {sys.executable} 不是 trl4060 环境 (protocol v1.1 §6.9); "
              "如确需豁免加 --allow_any_env")
        return 2
    os.chdir(ROOT)
    jobs = jobs_for(a.dataset)
    alpha, mult = paper_config(a.dataset)
    aug_sha, why = aug_cache_check(a.dataset)
    print(f"[JPEG-Aug {a.dataset}] DDO α={alpha}, DuPo 强度 {mult:g}× (论文口径解析); aug 缓存: {why}")
    if aug_sha is None and not (a.dry_run or a.smoke):
        return 3
    if a.register_only:
        return register(jobs, {a.dataset: aug_sha})
    if a.dry_run:
        for j in jobs:
            print(f"  {j['run']}: {' '.join(j['argv'])}")
        return 0
    if a.smoke:
        return smoke(a.dataset)
    # 正式路径: 三道闸先于任何 register (审查 critical: register 会改写 presets,
    # 之后再查 git 必然自拒)。登记仅属于 --register_only。
    rel = os.path.relpath(PRESETS, ROOT).replace(os.sep, "/")
    if subprocess.run(["git", "ls-files", "--error-unmatch", rel], capture_output=True).returncode != 0:
        print(f"[拒绝] {rel} 未被 git 跟踪 — 先 --register_only 并 git 提交 (protocol P2-A 预注册纪律)")
        return 2
    st = subprocess.run(["git", "status", "--porcelain", "--", rel], capture_output=True).stdout.decode("utf-8").strip()
    if st:
        print(f"[拒绝] {rel} 有未提交修改: {st} — 先提交登记")
        return 2
    committed = subprocess.run(["git", "show", f"HEAD:{rel}"], capture_output=True)
    if committed.returncode != 0:
        print(f"[拒绝] 无法读取已提交的 {rel}")
        return 2
    reg = json.loads(committed.stdout.decode("utf-8"))
    regp = reg.get("presets", {})
    missing = [j["run"] for j in jobs if j["run"] not in regp]
    if missing:
        print(f"[拒绝] {len(missing)} 个 run 未在已提交 presets 中登记 — 先 --register_only 并 git 提交: "
              + ", ".join(missing[:5]) + ("..." if len(missing) > 5 else ""))
        return 2
    drift = [j["run"] for j in jobs if regp[j["run"]].get("argv") != j["argv"]]
    if drift:
        print(f"[拒绝] argv 与已提交 presets 不一致 (预注册漂移): {', '.join(drift[:5])}")
        return 1
    reg_sha = (reg.get("_meta", {}).get("aug_cache_sha256") or {}).get(a.dataset)
    if reg_sha and aug_sha and reg_sha != aug_sha:
        print(f"[拒绝] {a.dataset} 的 aug 视图缓存 sha 与登记时不一致 "
              f"(登记 {reg_sha[:12]}…, 当前 {aug_sha[:12]}…) — 缓存被重建过, 停止 (防混批)")
        return 1
    rc = drive(a.dataset, a.max_runs)
    if rc == 0:
        write_train_lock(jobs, reg.get("_meta", {}).get("fingerprint", ""))
    return rc


def write_train_lock(jobs, presets_fp):
    """训练完成后写 头sha256 锁文件 (选择锁定纪律: 事后评估前须 git 提交本文件)。"""
    from nossdav_common import sha256_file  # noqa: PLC0415
    lock_path = os.path.join(OUT_DIR, "jpeg_aug_train_lock.json")
    lock = {"presets_fingerprint": presets_fp, "runs": {}}
    if os.path.exists(lock_path):
        with open(lock_path, encoding="utf-8") as f:
            lock = json.load(f)
    for j in jobs:
        if os.path.exists(j["head"]) and os.path.exists(j["path"]):
            lock["runs"][j["run"]] = {"head_sha256": sha256_file(j["head"]),
                                      "result_sha256": sha256_file(j["path"])}
    tmp = lock_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(lock, f, ensure_ascii=False, indent=1)
    os.replace(tmp, lock_path)
    print(f"[lock] 头 sha256 锁文件已写 {lock_path} — git 提交后方可运行 nossdav_eval_jpeg_aug.py")


if __name__ == "__main__":
    sys.exit(main())
