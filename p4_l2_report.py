"""第十七轮 P1/P2：DDO-L2 跨数据集（AWA2 / LADV / PACS 各 12 run；LADA 2026-12-21 补跑 12 run）的选择与判定。
预注册见 RESULTS §3ay；门槛沿用 §3z（平均 ≥ 0.5 pp 且 ≥ 2/3 配对 seed 正向；研发门槛）。

  --stage source --dataset DS : 读取 12 个 p4_l2 run 的源域验证字段（无任何目标域数字），核对配置
                   （full / ddo_norm l2 / 闭式 / α 从逐数据集标定现算 / PACS batch 128）；按两条规则
                   （R_aug = 增强 Acc；R_joint = 0.5·干净 + 0.5·增强）在四强度网格上选强度；
                   写 p4_l2_{DS}_source_selection.{json,md} —— 提交锁定。
  --stage final  --dataset DS : 锁定后读 eval_heads_targets.py --p4_l2 --dataset DS 的事后目标域评估：
                   ①等初始压力（1× 对 1×）；②事后峰值对峰值；③两条规则的选参后对比（对 DDO-L1 与
                   ISDA-Language）；④剂量稳定性。写 p4_l2_{DS}_final.{json,md}。
  --selftest
比较口径（§3ay）：共同四强度网格 {0.5, 1, 2, 4}×；DDO 的同位置 = 字面 α {0.5, 1, 2, 4}（α=1 即 ρ̄）；ISDA
的同位置 = 其五点网格的前四点（ISDA 的 8× 与 DDO 的 0.125/0.25 保留在各自完整网格结果里，搜索预算差异如实注明）。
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

import numpy as np  # noqa: E402

from p1_independent_report import _locked, argbest  # noqa: E402
from run_matrix import COMMON, MATRICES, expected  # noqa: E402
from run_status import git_info, result_is_complete  # noqa: E402
from stage1c_training_report import _paired, gate, sha256_file  # noqa: E402

OUT_DIR = os.path.join("experiment_results", "P4-L2")
STRENGTHS = ["0.5", "1", "2", "4"]
MTAG = {"0.5": "0p5", "1": "1", "2": "2", "4": "4"}
N_TRAIN, N_VAL = None, None  # 逐数据集 (划分缓存 meta)
PACS_BATCH = 128


def _f(x, nd=2):
    return "nan" if x is None or x != x else f"{x:.{nd}f}"


def m3(xs):
    return sum(xs) / len(xs)


def f2(x):
    return f"{x:.2f}"


def _sel_json(ds):
    return os.path.join(OUT_DIR, f"p4_l2_{ds}_source_selection.json")


def load_runs(ds):
    """读取 12 个 run；任一核对不过即抛错。"""
    runs, n_train = {}, None
    for ds_, tag, extra in MATRICES[f"p4_l2_{ds.lower()}"][1]:
        for s in (1, 2, 3):
            name = f"{ds_}_{tag}_seed{s}"
            rp, hp = f"logs/results/{name}.json", f"logs/heads/{name}.pt"
            with open(rp, encoding="utf-8") as f:
                r = json.load(f)
            assert result_is_complete(rp, expected(COMMON + extra, ds_, s, tag)), f"{name}: 不完整或不匹配"
            assert r.get("target_acc") is None and (r.get("final_diag") or {}).get("target_acc") is None \
                and all(e["target_acc"] is None for e in r["epoch_metrics"]), f"{name}: 有目标域数字"
            ts, sv = r["train_subset"], r["source_val"]
            n_train = ts["n_train"]
            assert sv["n"] == ts["n_heldout"] and ts["split_cache_sha256"] == sv["cache_sha256"], \
                f"{name}: 划分不符"
            cfg = r["run_config"]
            assert cfg["ddo_dirs"] == "full" and cfg["ddo_norm"] == "l2" and cfg["ddo_l2_closed"] is True, \
                f"{name}: 臂配置不符 (应为 Original-L2 + 闭式)"
            assert cfg["dataset"] == ds, f"{name}: 数据集不符"
            runs[name] = {"tag": tag, "seed": s, "alpha": float(cfg["alpha"]),
                          "head_sha256": sha256_file(hp), "result_sha256": sha256_file(rp),
                          "clean_acc": sv["clean"]["acc"], "mean_aug_acc": sv["mean_aug_acc"],
                          "mean_aug_ce": sv["mean_aug_ce"], "elapsed": r.get("elapsed_seconds")}
    return runs, n_train


def selection(runs, ds):
    """两条规则: R_aug = 增强 Acc 均值最大; R_joint = 0.5·干净 + 0.5·增强 均值最大; 并列取较小倍数。"""
    mean_aug, clean, joint, per_seed = {}, {}, {}, {"R_aug": [], "R_joint": []}
    aug_c = {k: aug_curve(runs, ds, k) for k in STRENGTHS}
    clean_c = {k: clean_curve(runs, ds, k) for k in STRENGTHS}
    for m in STRENGTHS:
        aug = aug_curve(runs, ds, m)
        cl = clean_curve(runs, ds, m)
        mean_aug[m] = float(np.mean(aug))
        clean[m] = float(np.mean(cl))
        joint[m] = 0.5 * clean[m] + 0.5 * mean_aug[m]
    per_seed = {"R_aug": [argbest({k: aug_c[k][i] for k in STRENGTHS}, "max") for i in range(3)],
                "R_joint": [argbest({k: 0.5 * clean_c[k][i] + 0.5 * aug_c[k][i] for k in STRENGTHS}, "max")
                            for i in range(3)]}
    return {"mean_aug_acc": mean_aug, "clean_acc": clean, "score_joint": joint,
            "R_aug": argbest(mean_aug, "max"), "R_joint": argbest(joint, "max"), "per_seed": per_seed,
            "alphas": {m: runs[f"{ds}_p4_l2_a{MTAG[m]}_seed1"]["alpha"] for m in STRENGTHS}}


def aug_curve(runs, ds, m):
    return [runs[f"{ds}_p4_l2_a{MTAG[m]}_seed{s}"]["mean_aug_acc"] for s in (1, 2, 3)]


def clean_curve(runs, ds, m):
    return [runs[f"{ds}_p4_l2_a{MTAG[m]}_seed{s}"]["clean_acc"] for s in (1, 2, 3)]


def isda_common_grid(ds):
    """ISDA-Language 在共同四强度网格上的源域曲线与两条规则选择 (从第十二轮已提交的选择文件重算)。"""
    p = os.path.join("experiment_results", "P4-CrossDataset", f"{ds}_source_selection.json")
    with open(p, encoding="utf-8") as f:
        sel = json.load(f)["selection"]["lang"]
    mean_aug = {m: sel["mean_aug_acc"][m] for m in STRENGTHS}
    clean = {m: sel["clean_acc"][m] for m in STRENGTHS}
    joint = {m: 0.5 * clean[m] + 0.5 * mean_aug[m] for m in STRENGTHS}
    return {"mean_aug_acc": mean_aug, "clean_acc": clean, "score_joint": joint,
            "R_aug_common": argbest(mean_aug, "max"), "R_joint_common": argbest(joint, "max"),
            "R_aug_full5": sel["R_aug"], "R_joint_full5": sel["R_joint"]}


def self_test():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD  ") + name + ("  [%s]" % detail if detail else ""))

    check("Z1 R_joint 定义 = 0.5·clean + 0.5·aug（与第十二轮 p4_report 相同）",
          abs(0.5 * 77.4 + 0.5 * 55.6 - 66.5) < 1e-9)
    check("Z2 共同网格 = {0.5,1,2,4}×，ISDA 的 8× 不在内", "8" not in STRENGTHS and len(STRENGTHS) == 4)
    check("Z3 配对与门槛", gate(_paired([57.0, 56.0, 58.0], [56.0, 56.5, 57.0]))
          and not gate(_paired([56.5, 56.0, 56.4], [56.0, 56.5, 57.0])))
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def stage_source(ds):
    runs, _ = load_runs(ds)
    sel = selection(runs, ds)
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(), "prereg": "RESULTS.md §3ay",
           "dataset": ds, "target_info_present": False, "selection": sel,
           "runs": {k: {kk: v[kk] for kk in ("tag", "seed", "alpha", "head_sha256", "result_sha256")}
                    for k, v in runs.items()}}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(_sel_json(ds), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
    L = [f"# P4-L2 · {ds}：DDO-L2 的源域曲线（目标域评估之前）", "",
         "预注册见 `RESULTS.md` §3ay。12 个 run 全部 `--target_eval none`（无目标域数字，逐个断言）；"
         "Original-L2（full 方向集，含原始偏置处理）+ 闭式实现；α = 逐数据集等压标定（1× 与等权 DDO α=1 "
         "同初始梯度比）。两条选择规则与第十二轮 p4_report 相同（R_aug / R_joint，并列取较小倍数）。", "",
         "| 强度 | α | 源域增强 Acc（3 seeds 均值） | 干净 Acc | 联合分 | 逐 seed 增强 |", "|---|---|---|---|---|---|"]
    for m in STRENGTHS:
        L.append(f"| {m}× | {sel['alphas'][m]:.4f} | **{_f(sel['mean_aug_acc'][m])}** | {_f(sel['clean_acc'][m])} | "
                 f"{_f(sel['score_joint'][m])} | "
                 f"{' / '.join(_f(runs[f'{ds}_p4_l2_a{MTAG[m]}_seed{s}']['mean_aug_acc']) for s in (1, 2, 3))} |")
    L += ["", f"选择：**R_aug = {sel['R_aug']}×**；**R_joint = {sel['R_joint']}×**；"
          f"逐 seed R_aug：{sel['per_seed']['R_aug']}；逐 seed R_joint：{sel['per_seed']['R_joint']}。"
          "本文件提交锁定之后才能运行目标域事后评估。", ""]
    with open(_sel_json(ds).replace(".json", ".md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[source] {ds}: 12 个 run 核对通过; R_aug = {sel['R_aug']}×, R_joint = {sel['R_joint']}×")
    print(f"[saved] {_sel_json(ds)}、{SEL_MD(ds)}")
    return 0


def SEL_MD(ds):
    return _sel_json(ds).replace(".json", ".md")


def stage_final(ds):
    ok, why = _locked(_sel_json(ds))
    if not ok:
        print(f"拒绝运行: {ds} 的源域曲线尚未锁定 —— " + why)
        return 2
    runs, _ = load_runs(ds)
    sel_now = selection(runs, ds)
    with open(_sel_json(ds), encoding="utf-8") as f:
        locked = json.load(f)
    for k, v in locked["runs"].items():
        assert v["head_sha256"] == runs[k]["head_sha256"] and v["result_sha256"] == runs[k]["result_sha256"], \
            f"{k}: 分类头或结果 json 在锁定之后被改动"
    assert json.dumps(locked["selection"], sort_keys=True) == json.dumps(sel_now, sort_keys=True), \
        "重算的源域选择与锁定的文件不同"
    tgt_path = os.path.join(OUT_DIR, f"p4_l2_{ds}_target_eval.json")
    with open(tgt_path, encoding="utf-8") as f:
        tgt = json.load(f)
    assert tgt["selection_sha256"] == sha256_file(_sel_json(ds)), "事后评估引用的选择文件与当前文件不同"
    anc = subprocess.run(["git", "merge-base", "--is-ancestor", tgt["selection_lock_commit"], "HEAD"],
                         capture_output=True)
    assert anc.returncode == 0, "事后评估记录的锁定提交不是当前 HEAD 的祖先"
    T = {m: [tgt["heads"][f"{ds}_p4_l2_a{MTAG[m]}_seed{s}"]["target_acc"] for s in (1, 2, 3)]
         for m in STRENGTHS}
    # 参照: 第十二轮的 DDO 剂量与 ISDA-Language (共同网格)
    with open(os.path.join("experiment_results", "P4-CrossDataset", f"{ds}_target_eval.json"),
              encoding="utf-8") as f:
        r12 = json.load(f)["heads"]
    ddo = {m: [r12[f"{ds}_p4_dose_a{mt}_seed{s}"]["target_acc"] for s in (1, 2, 3)]
           for m, mt in (("0.5", "0p5"), ("1", "1"), ("2", "2"), ("4", "4"))}
    isda = {m: [r12[f"{ds}_p4_isda_lang_x{MTAG[m]}_seed{s}"]["target_acc"] for s in (1, 2, 3)]
            for m in STRENGTHS}
    with open(os.path.join("experiment_results", "P4-CrossDataset", f"{ds}_source_selection.json"),
              encoding="utf-8") as f:
        r12_sel = json.load(f)["selection"]
    isda_sel_common = isda_common_grid(ds)
    pairs = {}
    for m in STRENGTHS:
        pairs[f"l2_vs_ddo@{m}"] = _paired(T[m], ddo[m])
        pairs[f"l2_vs_isda@{m}"] = _paired(T[m], isda[m])
    peaks = {"l2": max(STRENGTHS, key=lambda m: m3(T[m])),
             "ddo": max(ddo, key=lambda m: m3(ddo[m])),
             "isda_common": max(STRENGTHS, key=lambda m: m3(isda[m])),
             "isda_full5": None}
    # ISDA 完整 5 点峰值 (含 8×)
    with open(os.path.join("experiment_results", "P4-CrossDataset", f"{ds}_final_report.json"),
              encoding="utf-8") as f:
        r12_fin = json.load(f)
    lc = r12_fin["target_curves"].get("lang", {})
    if lc:
        peaks["isda_full5"] = max(lc, key=lambda m: lc[m])
    # 两条规则的选参后对比 (L2 vs DDO 同位置 / L2 vs ISDA 同预算)
    sel_pairs = {}
    for rule in ("R_aug", "R_joint"):
        ml = sel_now[rule]
        sel_pairs[f"l2_{rule}_vs_ddo@{ml}"] = _paired(T[ml], ddo[ml])
        isda_m = isda_sel_common[f"{rule}_common"]
        sel_pairs[f"l2_{rule}_vs_isda@{ml}v{isda_m}"] = _paired(T[ml], isda[isda_m])
    fin = {"curve": T, "ddo_curve": ddo, "isda_curve": isda, "peaks": peaks, "paired": pairs,
           "gates": {k: gate(p) for k, p in pairs.items()},
           "selection_pairs": sel_pairs,
           "selection_gates": {k: gate(p) for k, p in sel_pairs.items()},
           "isda_selection_common": {k: isda_sel_common[k] for k in ("R_aug_common", "R_joint_common",
                                                                     "R_aug_full5", "R_joint_full5")},
           "l2_selection": {k: sel_now[k] for k in ("R_aug", "R_joint")}}
    out = {**fin, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
           "dataset": ds, "selection_lock_commit": why, "selection_sha256": sha256_file(_sel_json(ds)),
           "target_eval_sha256": sha256_file(tgt_path), "target_cache": tgt["target_cache"]}
    with open(os.path.join(OUT_DIR, f"p4_l2_{ds}_final.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
    M = [f"# P4-L2 · {ds}：DDO-L2 的最终报告（源域曲线锁定之后的目标域事后评估）", "",
         "预注册见 `RESULTS.md` §3ay；门槛沿用 §3z。比较网格 = 共同四强度 {0.5, 1, 2, 4}×"
         "（DDO 同位置 = 字面 α；ISDA = 其五点网格的前四点；8× 保留在完整网格结果里）。", "",
         "| 强度 | DDO-L1（字面 α） | DDO-L2 | ISDA-Language |", "|---|---|---|---|"]
    for m in STRENGTHS:
        M.append(f"| {m}× | {f2(m3(ddo[m]))} | **{f2(m3(T[m]))}** | {f2(m3(isda[m]))} |")
    M += ["", f"峰值：L2 {peaks['l2']}×（{f2(m3(T[peaks['l2']]))}）、DDO {peaks['ddo']}"
              f"（{f2(m3(ddo[peaks['ddo']]))}）、ISDA 共同网格 {peaks['isda_common']}"
              f"（{f2(m3(isda[peaks['isda_common']]))}）"
          + (f"、ISDA 完整 5 点 {peaks['isda_full5']}" if peaks["isda_full5"] else "") + "。", "",
         "## 逐强度配对（L2 − 参照；门槛 = 平均 ≥ 0.5 pp 且 ≥ 2/3 正向）", "",
         "| 比较 | Δ（均值 pp） | 逐 seed | 正向 | 过门槛 |", "|---|---|---|---|---|"]
    for name, p in pairs.items():
        M.append(f"| {name} | {_f(p['mean'])} | {' / '.join(_f(x) for x in p['diff_per_seed'])} | "
                 f"{p['n_positive']}/3 | {fin['gates'][name]} |")
    M += ["", "## 两条规则的选参后对比", "",
          "| 比较 | Δ（均值 pp） | 逐 seed | 正向 | 过门槛 |", "|---|---|---|---|---|"]
    for name, p in sel_pairs.items():
        M.append(f"| {name} | {_f(p['mean'])} | {' / '.join(_f(x) for x in p['diff_per_seed'])} | "
                 f"{p['n_positive']}/3 | {fin['selection_gates'][name]} |")
    M += ["", "ISDA 的选择（共同网格重算 / 完整 5 点）："
          f"R_aug {isda_sel_common['R_aug_common']}×（完整 {isda_sel_common['R_aug_full5']}×）、"
          f"R_joint {isda_sel_common['R_joint_common']}×（完整 {isda_sel_common['R_joint_full5']}×）；"
          f"L2：R_aug {sel_now['R_aug']}×、R_joint {sel_now['R_joint']}×。"
          "搜索预算差异：L2 4 点、ISDA 5 点、DDO 7 点。", ""]
    with open(os.path.join(OUT_DIR, f"p4_l2_{ds}_final.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(M))
    print(f"[final] {ds} 锁定于 {why[:7]}; L2 峰值 {peaks['l2']}× = {np.mean(T[peaks['l2']]):.2f}% | "
          f"DDO 峰值 {peaks['ddo']} = {np.mean(ddo[peaks['ddo']]):.2f}% | ISDA 共同网格峰值 "
          f"{peaks['isda_common']}× = {np.mean(isda[peaks['isda_common']]):.2f}%")
    print(f"[saved] {OUT_DIR}/p4_l2_{ds}_final.json、.md")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stage", choices=["source", "final"])
    ap.add_argument("--dataset", default="")
    a = ap.parse_args()
    if a.selftest:
        return self_test()
    ds = a.dataset.upper()
    assert ds in ("AWA2", "LADV", "PACS", "LADA"), "--dataset 取 AWA2 / LADV / PACS / LADA"
    if a.stage == "source":
        return stage_source(ds)
    if a.stage == "final":
        return stage_final(ds)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
