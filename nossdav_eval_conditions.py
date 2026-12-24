"""E1/E2 评估: 在条件特征缓存上评估论文口径分类头 (复用 HeadEvaluator 的重建+换头链)。

三重等价性闸门 (protocol.md §6.8, 失败即停):
  a. --gate: 用既有 cache/{ds}_target_test.pt 复算 7 方法×3 seeds, 与既有 target_eval.json
     记录的逐 seed target_acc 比对 (容差 0.01pp, 预期精确为 0);
  b. 用本管线重编码的 clean 条件复算, 与闸门 a 的逐 seed 结果比对 (容差 0.1pp);
  c. 3 seeds 均值与 unified_main.md 对照打印 (仅提示, 不判定)。
闸门 a 通过后才允许评估任何扰动条件。

产物:
  experiment_results/NOSSDAV2027/conditions/{ds}_eval.json
  experiment_results/NOSSDAV2027/conditions/predictions/{ds}_{split}_{cond}.npz
      correct (R=21, N) uint8 + runs + bytes/orig_bytes/尺寸 (方法无关) + labels

用法:
  python nossdav_eval_conditions.py --gate
  python nossdav_eval_conditions.py --dataset PACS --conditions clean --splits target_test
  python nossdav_eval_conditions.py --dataset PACS            # 全条件 × 3 子集
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from eval_heads_targets import HeadEvaluator  # noqa: E402
from main_cached import FeatureDataset  # noqa: E402
from nossdav_common import (CACHE_DIR, CLIP_PATH, OUT_DIR, DATASETS, METHOD_ORDER,  # noqa: E402
                            SEEDS, EXPECTED_UNIFIED, condition_names, cond_kind,
                            load_split_list, recorded_target_accs, resolve_heads, sha256_file)
from run_status import git_info  # noqa: E402

PRED_DIR = os.path.join(OUT_DIR, "conditions", "predictions")


def feature_cache_path(ds, split, cond, smoke=False, existing=False):
    """existing=True 仅用于闸门 a (既有 cache/{ds}_target_test.pt);
    正式条件 (含 clean) 一律读本管线重编码的 cache/nossdav2027 缓存。"""
    if existing:
        assert split == "target_test" and cond == "clean" and not smoke
        return os.path.join("cache", f"{ds}_target_test.pt")
    return os.path.join(CACHE_DIR, ds, f"{split}_{cond}{'_smoke' if smoke else ''}.pt")


def eval_head_on(s, loader, device):
    """复刻训练管线 _evaluate 的数学 (同一 forward), 额外保留逐图正确性。"""
    n = len(loader.dataset)
    correct = torch.zeros(n, dtype=torch.bool)
    ce_sum, seen = 0.0, 0
    s.model.eval()
    with torch.no_grad():
        for feats, labels, _attrs in loader:
            feats = feats.to(device)
            labels = labels.to(device)
            logits = s.model(feats)[1]
            pred = logits.argmax(dim=1)
            correct[seen:seen + labels.numel()] = (pred == labels).cpu()
            ce_sum += float(F.cross_entropy(logits.float(), labels, reduction="sum").item())
            seen += labels.numel()
    assert seen == n
    return {"acc": 100.0 * float(correct.sum()) / n, "ce": ce_sum / n, "correct": correct}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS + ["LADV", "LADA"])
    ap.add_argument("--conditions", nargs="*", default=condition_names(),
                    help="默认 = Phase 1 条件; 密集/联合轴完成后用 --phase2_conditions")
    ap.add_argument("--phase2_conditions", action="store_true",
                    help="评估 P2-B 全集 (密集 19 档 + 20 联合; 不含 clean)")
    ap.add_argument("--splits", nargs="*", default=["target_test", "source_test", "heldout_val"])
    ap.add_argument("--gate", action="store_true", help="只跑闸门 a (既有缓存复算)")
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.phase2_conditions:
        from nossdav_common import dense_jpeg_names, joint_names  # noqa: PLC0415
        dense, joint = dense_jpeg_names(), joint_names()
        assert len(dense) == 19 and len(joint) == 20
        a.conditions = dense + joint
        print(f"[phase2] 评估条件全集: {len(dense)} 密集 + {len(joint)} 联合")
    os.makedirs(PRED_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_sha16 = sha256_file(CLIP_PATH)[:16]

    for ds in ([a.dataset] if a.dataset else DATASETS):
        heads_map = resolve_heads(ds)
        rec = recorded_target_accs(ds)
        ev = HeadEvaluator()
        results, gate_rows, worst_a = {}, [], 0.0

        # ---- 闸门 a: 既有 clean 缓存复算 vs 记录值 ----
        cache_a = feature_cache_path(ds, "target_test", "clean", existing=True)
        loader = DataLoader(FeatureDataset(cache_a), batch_size=512, shuffle=False, num_workers=0)
        gate_a = {}
        for m in METHOD_ORDER:
            for run in heads_map[m]["runs"]:
                head = torch.load(os.path.join("logs", "heads", f"{run}.pt"), map_location="cpu",
                                  weights_only=False)
                s = ev.session(head["run_config"])
                s.model.classifier.load_state_dict(head["classifier"], strict=True)
                o = eval_head_on(s, loader, device)
                ref = rec.get(run)
                diff = None if ref is None else abs(o["acc"] - ref)
                if diff is not None:
                    worst_a = max(worst_a, diff)
                gate_a[run] = {"acc": o["acc"], "ce": o["ce"], "recorded": ref,
                               "diff": diff, "pass": bool(diff is not None and diff <= 0.01)}
                gate_rows.append(f"  {run:34s} 复算 {o['acc']:.6f}  记录 {ref if ref is not None else float('nan'):.6f}  差 {diff if diff is not None else float('nan'):.2e}")
        n_pass = sum(1 for v in gate_a.values() if v["pass"])
        print(f"[gate-a {ds}] {n_pass}/{len(gate_a)} 逐 seed 与记录一致 (最大差 {worst_a:.2e} pp)")
        for line in gate_rows:
            print(line)
        if n_pass != len(gate_a):
            print("[gate-a] FAIL — 停止, 不评估任何条件。")
            return 1
        results["gate_a"] = gate_a
        results["gate_a_cache"] = {"path": cache_a, "sha256": sha256_file(cache_a)}

        if a.gate:
            continue

        # ---- 条件循环 (clean 先行, 兼作闸门 b) ----
        for split in a.splits:
            for cond in a.conditions:
                cp = feature_cache_path(ds, split, cond, a.smoke)
                if not os.path.exists(cp):
                    print(f"[missing] {cp} — 先运行 nossdav_build_conditions.py")
                    return 2
                loader = DataLoader(FeatureDataset(cp), batch_size=512, shuffle=False, num_workers=0)
                res = {}
                rows, run_names = [], []
                for m in METHOD_ORDER:
                    for run in heads_map[m]["runs"]:
                        head = torch.load(os.path.join("logs", "heads", f"{run}.pt"), map_location="cpu",
                                          weights_only=False)
                        s = ev.session(head["run_config"])
                        s.model.classifier.load_state_dict(head["classifier"], strict=True)
                        o = eval_head_on(s, loader, device)
                        res[run] = {"method": m, "seed": int(run.rsplit("seed", 1)[1]),
                                    "acc": o["acc"], "ce": o["ce"]}
                        rows.append(o["correct"].numpy().astype(np.uint8))
                        run_names.append(run)
                if split == "target_test" and cond == "clean" and not a.smoke:
                    worst_b = max(abs(res[r]["acc"] - gate_a[r]["acc"]) for r in res)
                    print(f"[gate-b {ds}] 重编码 clean vs 既有缓存: 最大差 {worst_b:.2e} pp "
                          + ("PASS" if worst_b <= 0.1 else "FAIL"))
                    if worst_b > 0.1:
                        return 3
                    results["gate_b_max_diff_pp"] = worst_b
                    # 闸门 c: 均值对照 (提示; LADV/LADA 无 unified 快照则跳过)
                    un = EXPECTED_UNIFIED.get(ds)
                    if un:
                        for m in METHOD_ORDER:
                            accs = [res[r]["acc"] for r in heads_map[m]["runs"]]
                            print(f"[gate-c {ds}] {m:9s} mean {sum(accs)/len(accs):6.2f}  "
                                  f"unified {un[m]:6.2f}")
                results.setdefault(split, {})[cond] = res

                meta_p = cp.replace(".pt", "_meta.npz")
                meta = np.load(meta_p)["metas"] if os.path.exists(meta_p) else None
                out = os.path.join(PRED_DIR, f"{ds}_{split}_{cond}.npz")
                np.savez_compressed(
                    out, correct=np.stack(rows), runs=np.array(run_names),
                    labels=loader.dataset.labels.numpy(),
                    bytes=meta[:, 0] if meta is not None else np.full(len(rows[0]), -1.0),
                    orig_bytes=meta[:, 1] if meta is not None else np.full(len(rows[0]), -1.0),
                    wh=meta[:, 2:6] if meta is not None else np.full((len(rows[0]), 4), -1.0),
                    down=meta[:, 6] if meta is not None else np.full(len(rows[0]), -1.0))
                accs_m = {m: sum(res[r]["acc"] for r in heads_map[m]["runs"]) / 3 for m in METHOD_ORDER}
                print(f"[eval {ds}/{split}/{cond}] " +
                      " ".join(f"{m}={accs_m[m]:.2f}" for m in METHOD_ORDER))

        outj = os.path.join(OUT_DIR, "conditions", f"{ds}_eval.json")
        os.makedirs(os.path.dirname(outj), exist_ok=True)
        payload = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": ds,
                   "code": git_info(), "clip_sha16": clip_sha16, "seeds": a.seeds,
                   "methods": METHOD_ORDER, "heads": {m: heads_map[m]["strength"] for m in METHOD_ORDER},
                   "results": results}
        if os.path.exists(outj):
            # 合并写 (审查教训: 子集覆写会挤掉既有条件覆盖); gate_a/gate_b 为 Phase 1 结果, 保留
            with open(outj, encoding="utf-8") as f:
                old = json.load(f)
            for split, conds in old.get("results", {}).items():
                if split == "gate_a" or isinstance(conds, dict):
                    dst = payload["results"].setdefault(split, {})
                    for c, v in conds.items():
                        dst.setdefault(c, v)
            for k in ("gate_a", "gate_a_cache", "gate_b_max_diff_pp"):
                if k in old:
                    payload.setdefault(k, old[k])
            payload["created"] = old.get("created", payload["created"])
            payload.setdefault("results", results)
        with open(outj, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1, allow_nan=False)
        print(f"[saved] {outj}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
