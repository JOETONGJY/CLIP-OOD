"""P2-A: JPEG-Aug 三臂新头的事后评估 (与 nossdav_eval_conditions.py 同一条重建+换头链)。

新臂 run 名 {ds}_jpeg_aug_{ce|ddo|hybrid}_seed{s}, 方法名 CE+JPEGAug / DDO+JPEGAug / DuPo+JPEGAug。
训练期 --target_eval none (不读目标域)。选择锁定纪律 (与 eval_heads_targets 同强度):
  1. presets_jpeg_aug.json 已被 git 跟踪且无未提交修改;
  2. jpeg_aug_train_lock.json (训练驱动写, 含逐头 sha256) 已被 git 跟踪且无未提交修改;
  3. 每个被评头的 sha256 与锁文件一致; run 在 presets 中且关键 argv 与头内 run_config 一致。
重复评估合并写入 (split/cond 并集), 不丢弃既有条件覆盖 (审查 major: 防子集覆写缩水)。

注意 (依赖与覆盖): 评估会经 HeadEvaluator 重建训练 loader ( RandPair 读视图缓存),
cache/{ds}_train_aug_jpeg.pt 必须在盘; 密集/联合轴完成后须显式传 --conditions
(与 nossdav_build_conditions.py --phase2_conditions 同清单), 否则只评 Phase 1 的 19 条件。

产物:
  experiment_results/NOSSDAV2027/conditions/{ds}_eval_aug.json  (合并写)
  experiment_results/NOSSDAV2027/conditions/predictions/aug_{ds}_{split}_{cond}.npz

用法: python nossdav_eval_jpeg_aug.py [--dataset PACS] [--conditions ...] [--splits ...]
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from eval_heads_targets import HeadEvaluator  # noqa: E402
from main_cached import FeatureDataset  # noqa: E402
from nossdav_common import (DATASETS, OUT_DIR, SEEDS, condition_names, sha256_file)  # noqa: E402
from nossdav_eval_conditions import eval_head_on, feature_cache_path  # noqa: E402
from run_status import git_info  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
PRED_DIR = os.path.join(OUT_DIR, "conditions", "predictions")
PRESETS = os.path.join(OUT_DIR, "presets_jpeg_aug.json")
LOCK = os.path.join(OUT_DIR, "jpeg_aug_train_lock.json")
AUG_ARMS = [("CE+JPEGAug", "ce"), ("DDO+JPEGAug", "ddo"), ("DuPo+JPEGAug", "hybrid")]


def _git_committed_clean(rel):
    if subprocess.run(["git", "ls-files", "--error-unmatch", rel], capture_output=True).returncode != 0:
        return False, f"{rel} 未被 git 跟踪"
    st = subprocess.run(["git", "status", "--porcelain", "--", rel], capture_output=True).stdout.decode("utf-8").strip()
    if st:
        return False, f"{rel} 有未提交修改"
    return True, "ok"


def gates(ds, seeds):
    """选择锁定三闸: presets 已提交; 训练锁已提交; 逐头 sha 与锁一致 + presets 关键项与头一致。"""
    for rel_check, p in ((None, PRESETS), (None, LOCK)):
        rel = os.path.relpath(p, ROOT).replace(os.sep, "/")
        ok, why = _git_committed_clean(rel)
        if not ok:
            return False, why
    with open(PRESETS, encoding="utf-8") as f:
        reg = json.load(f)
    with open(LOCK, encoding="utf-8") as f:
        lock = json.load(f)
    for m, arm in AUG_ARMS:
        for s in seeds:
            run = f"{ds}_jpeg_aug_{arm}_seed{s}"
            hp = os.path.join("logs", "heads", f"{run}.pt")
            if not os.path.exists(hp):
                return False, f"{hp} 不存在"
            if run not in lock.get("runs", {}):
                return False, f"{run} 不在训练锁文件中"
            if lock["runs"][run]["head_sha256"] != sha256_file(hp):
                return False, f"{run} 头 sha256 与训练锁不一致 (头被改动?)"
            if run not in reg.get("presets", {}):
                return False, f"{run} 不在 presets 中"
            head = torch.load(hp, map_location="cpu", weights_only=False)
            rc = head.get("run_config", {})
            pv = reg["presets"][run].get("argv", [])
            for key in ("lambda_aug_ce", "aug_cache_path", "alpha"):
                if key in rc:
                    want = None
                    for i, tok in enumerate(pv):
                        if tok == f"--{key}":
                            want = pv[i + 1]
                            break
                    if want is None:
                        continue
                    got = rc.get(key)
                    try:  # 数值字段容忍 1 vs 1.0 的字符串差异 (json float 往返)
                        same = abs(float(got) - float(want)) < 1e-12
                    except (TypeError, ValueError):
                        same = str(got).replace("/", "\\") == str(want).replace("/", "\\") \
                            or str(got).endswith(str(want)) or str(want).endswith(str(got))
                    if not same:
                        return False, f"{run} 的 {key} ({got}) 与登记 argv ({want}) 不一致"
    return True, f"presets fingerprint={reg.get('_meta', {}).get('fingerprint', 'NA')[:12]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS + ["LADV", "LADA"])
    ap.add_argument("--conditions", nargs="*", default=condition_names(),
                    help="默认 = Phase 1 的 19 条件; 密集/联合轴完成后显式传全清单")
    ap.add_argument("--splits", nargs="*", default=["target_test", "source_test", "heldout_val"])
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    a = ap.parse_args()
    os.chdir(ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for ds in ([a.dataset] if a.dataset else DATASETS):
        ok, why = gates(ds, a.seeds)
        if not ok:
            print(f"[拒绝] 选择未锁定 —— {why}")
            return 2
        print(f"[gate {ds}] PASS ({why})")
        ev = HeadEvaluator()
        runs = {}
        for m, arm in AUG_ARMS:
            for s in a.seeds:
                runs[f"{ds}_jpeg_aug_{arm}_seed{s}"] = m

        outj = os.path.join(OUT_DIR, "conditions", f"{ds}_eval_aug.json")
        payload = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": ds,
                   "code": git_info(), "methods": [m for m, _ in AUG_ARMS], "results": {}}
        if os.path.exists(outj):
            with open(outj, encoding="utf-8") as f:
                payload = json.load(f)
            print(f"[merge] 既有 {outj}: 合并写入 (不丢弃既有条件)")
        payload["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")

        for split in a.splits:
            for cond in a.conditions:
                cp = feature_cache_path(ds, split, cond)
                if not os.path.exists(cp):
                    print(f"[missing] {cp} — 跳过 (先运行 nossdav_build_conditions.py)", flush=True)
                    continue
                loader = DataLoader(FeatureDataset(cp), batch_size=512, shuffle=False, num_workers=0)
                res, rows, names = {}, [], []
                for run, m in runs.items():
                    head = torch.load(os.path.join("logs", "heads", f"{run}.pt"), map_location="cpu",
                                      weights_only=False)
                    s = ev.session(head["run_config"])
                    s.model.classifier.load_state_dict(head["classifier"], strict=True)
                    o = eval_head_on(s, loader, device)
                    res[run] = {"method": m, "seed": int(run.rsplit("seed", 1)[1]),
                                "acc": o["acc"], "ce": o["ce"]}
                    rows.append(o["correct"].numpy().astype(np.uint8))
                    names.append(run)
                payload["results"].setdefault(split, {})[cond] = res
                meta_p = cp.replace(".pt", "_meta.npz")
                meta = np.load(meta_p)["metas"] if os.path.exists(meta_p) else None
                out = os.path.join(PRED_DIR, f"aug_{ds}_{split}_{cond}.npz")
                np.savez_compressed(
                    out, correct=np.stack(rows), runs=np.array(names),
                    labels=loader.dataset.labels.numpy(),
                    bytes=meta[:, 0] if meta is not None else np.full(len(rows[0]), -1.0),
                    orig_bytes=meta[:, 1] if meta is not None else np.full(len(rows[0]), -1.0),
                    wh=meta[:, 2:6] if meta is not None else np.full((len(rows[0]), 4), -1.0),
                    down=meta[:, 6] if meta is not None else np.full(len(rows[0]), -1.0))
                accs = {m: float(np.mean([res[r]["acc"] for r in runs if runs[r] == m]))
                        for m, _ in AUG_ARMS}
                print(f"[aug-eval {ds}/{split}/{cond}] " +
                      " ".join(f"{m}={v:.2f}" for m, v in accs.items()), flush=True)

        tmp = outj + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1, allow_nan=False)
        os.replace(tmp, outj)
        n_c = sum(len(v) for v in payload["results"].values())
        print(f"[saved] {outj} (覆盖 {payload['results'].keys()} 共 {n_c} 个 (split,cond))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
