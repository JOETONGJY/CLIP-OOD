# -*- coding: utf-8 -*-
"""混合椭球 (hybrid, η=0.5) 的源域选参、事后目标域评估与汇总。

顺序不能调换:
  1. python hybrid_report.py --dataset PACS --stage source     训练全部完成后运行; 只用源域验证指标选强度
  2. git add experiment_results/Hybrid-ISDA/source_selection_PACS.json && git commit ...
  3. python hybrid_report.py --dataset PACS --stage final      评估 15 个分类头; 与语言椭球 / 视觉协方差 /
                                                               DDO 的已有结果做逐种子配对比较, 写 report_{ds}.json 与 .md
  4. python hybrid_report.py --stage summary                   四个数据集汇总

已有的语言椭球 / 视觉协方差 / DDO 结果只读取、不重跑。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from run_status import git_info, result_is_complete
from run_hybrid_isda import DATASETS, MULT, SEEDS, OUT_DIR, ROOT, calib_path, jobs_for, sha256_file

AUGS = ["solarize", "equalize", "posterize", "autocontrast", "grayscale", "blur", "colorjitter"]
KEYS = [float(m) for m, _ in MULT]


def _f(x):
    return f"{x:.2f}"


def posthoc_acc():
    """{run 名: 目标域精度} —— 汇集所有已有的事后目标域评估。只读。"""
    out = {}
    for root, _, files in os.walk(os.path.join(ROOT, "experiment_results")):
        for fn in files:
            if "target_eval" in fn and fn.endswith(".json"):
                try:
                    heads = json.load(open(os.path.join(root, fn), encoding="utf-8")).get("heads") or {}
                except (OSError, ValueError):
                    continue
                for name, v in heads.items():
                    if isinstance(v, dict) and v.get("target_acc") is not None:
                        out[name] = float(v["target_acc"])
    return out


def ref_prefix(ds, arm):
    if arm == "vis":
        return f"{ds}_viscov_isda"
    if ds == "CUB":
        return "CUB_s1c_isda" if arm == "lang" else "CUB_p1_dose"
    if arm == "lang":
        return f"{ds}_p4_isda_lang"
    return f"{ds}_p4_dose"


def ref_curve(ds, arm):
    """已有的语言 / 视觉 / DDO 曲线: {强度: {seed: 精度}}。只读; 缺文件时抛错。"""
    pre = ref_prefix(ds, arm)
    strengths = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0] if arm == "ddo" else [k for k in KEYS]
    known = posthoc_acc()
    DDO_TAG = {0.0: "a0", 0.125: "a0p125", 0.25: "a0p25", 0.5: "a0p5", 1.0: "a1", 2.0: "a2", 4.0: "a4"}
    curve = {}
    for m in strengths:
        d = {}
        for s in SEEDS:
            if arm == "ddo":
                if ds == "CUB":
                    name = f"CUB_p1_dose_{DDO_TAG[m]}_seed{s}"
                else:
                    name = f"{ds}_p4_dose_{DDO_TAG[m]}_seed{s}"
            else:
                t = {0.5: "x0p5", 1.0: "x1", 2.0: "x2", 4.0: "x4", 8.0: "x8"}[m]
                name = f"{pre}_{t}_seed{s}"
            assert name in known, f"缺少事后评估: {name}"
            d[s] = known[name]
        curve[m] = d
    return curve


def ref_selection(ds, arm):
    if arm == "vis":
        p = os.path.join(ROOT, "experiment_results", "VisCov-ISDA", f"source_selection_{ds}.json")
        node = json.load(open(p, encoding="utf-8"))["selection"]
        return {"R_aug": float(node["R_aug"]), "R_joint": float(node["R_joint"])}
    p = (os.path.join(ROOT, "experiment_results", "Stage1C-Training", "s12_source_selection.json") if ds == "CUB"
         else os.path.join(ROOT, "experiment_results", "P4-CrossDataset", f"{ds}_source_selection.json"))
    node = json.load(open(p, encoding="utf-8"))["selection"]
    node = node["language" if (ds == "CUB" and arm == "lang") else arm]
    return {"R_aug": float(node["R_aug"]), "R_joint": float(node["R_joint"])}


def paired(a, b):
    d = [a[s] - b[s] for s in SEEDS]
    return {"per_seed": [round(x, 2) for x in d], "mean": round(float(np.mean(d)), 2),
            "n_pos": int(sum(x > 0 for x in d))}


def mean(d):
    return float(np.mean([d[s] for s in SEEDS]))


def argbest(curve):
    best = max(curve.values())
    return min((a for a, v in curve.items() if v == best), key=float)


def fmt(p):
    return f"{p['mean']:+.2f} (" + " / ".join(f"{x:+.2f}" for x in p["per_seed"]) + f"; 正 {p['n_pos']}/3)"


def stage_source(ds):
    with open(calib_path(ds), encoding="utf-8") as f:
        cal = json.load(f)
    csha = sha256_file(calib_path(ds))
    runs = {}
    for j in jobs_for(ds):
        assert result_is_complete(j["path"], j["expect"]), f"{j['run']}: 结果不完整或与配置不符"
        with open(j["path"], encoding="utf-8") as f:
            r = json.load(f)
        assert r.get("target_acc") is None and (r.get("final_diag") or {}).get("target_acc") is None \
            and all(e.get("target_acc") is None for e in r["epoch_metrics"]), f"{j['run']}: 结果里有目标域数字"
        sv, ts = r["source_val"], r["train_subset"]
        assert sorted(sv["aug"]) == sorted(AUGS) and ts["split_cache_sha256"] == sv["cache_sha256"], \
            f"{j['run']}: 增强集不全, 或训练子集与验证集不是同一份划分"
        assert ((r.get("ld_config") or {}).get("calibration") or {}).get("sha256") == csha, f"{j['run']}: 标定文件不符"
        assert float(r["run_config"]["ld_lam"]) == float(cal["arms"]["isda_hybrid"]["scan"][j["strength"]]), \
            f"{j['run']}: λ 与标定值不符"
        runs[j["run"]] = {"strength": float(j["strength"]), "clean_acc": sv["clean"]["acc"],
                          "mean_aug_acc": sv["mean_aug_acc"], "head_sha256": sha256_file(j["head"]),
                          "result_sha256": sha256_file(j["path"]),
                          "git_commit": (r.get("git") or {}).get("commit"), "git_dirty": (r.get("git") or {}).get("dirty")}
    aug = {k: float(np.mean([v["mean_aug_acc"] for v in runs.values() if v["strength"] == k])) for k in KEYS}
    clean = {k: float(np.mean([v["clean_acc"] for v in runs.values() if v["strength"] == k])) for k in KEYS}
    joint = {k: 0.5 * clean[k] + 0.5 * aug[k] for k in KEYS}
    sel = {"R_aug": argbest(aug), "R_joint": argbest(joint), "mean_aug_acc": aug, "clean_acc": clean, "score_joint": joint}
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(), "dataset": ds, "target_info_present": False,
           "calibration_sha256": csha, "selection": sel, "runs": runs,
           "n_dirty_runs": sum(bool(v["git_dirty"]) for v in runs.values())}
    sj = os.path.join(OUT_DIR, f"source_selection_{ds}.json")
    with open(sj, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"[{ds}/source] 核对通过; 选参: 规则一 {sel['R_aug']:g}× / 规则二 {sel['R_joint']:g}×; "
          f"训练时工作区不干净的 run: {out['n_dirty_runs']} / {len(runs)}")
    print(f"[saved] {sj} —— 提交之后才能运行 --stage final")
    return 0


def stage_final(ds):
    sj = os.path.join(OUT_DIR, f"source_selection_{ds}.json")
    with open(sj, encoding="utf-8") as f:
        sel = json.load(f)
    from eval_heads_targets import HeadEvaluator, selection_is_locked
    locked, why = selection_is_locked(sj)
    if not locked:
        print(f"拒绝运行: 选参文件尚未锁定 —— {why}")
        return 2
    jobs = jobs_for(ds)
    ev = HeadEvaluator()
    heads = {}
    for j in jobs:
        heads[j["run"]] = ev.evaluate(j["head"], j["path"])
    bad = [n for n in heads if sel["runs"][n]["head_sha256"] != heads[n]["head_sha256"]
           or sel["runs"][n]["result_sha256"] != heads[n]["result_sha256"]]
    if bad:
        print("拒绝: 被评估的分类头或结果文件在选参之后发生了变化: " + ", ".join(bad[:8]))
        return 3
    tj = os.path.join(OUT_DIR, f"target_eval_{ds}.json")
    with open(tj, "w", encoding="utf-8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
                   "selection_lock_commit": why, "selection_sha256": sha256_file(sj),
                   "heads": heads}, f, ensure_ascii=False, indent=1)

    hyb = {}
    for j in jobs:
        hyb.setdefault(float(j["strength"]), {})[j["seed"]] = heads[j["run"]]["target_acc"]
    lang_curve, vis_curve = ref_curve(ds, "lang"), ref_curve(ds, "vis")
    ddo_curve = ref_curve(ds, "ddo")
    sel_lang, sel_vis, sel_ddo = ref_selection(ds, "lang"), ref_selection(ds, "vis"), ref_selection(ds, "ddo")
    sel_hyb = {"R_aug": float(sel["selection"]["R_aug"]), "R_joint": float(sel["selection"]["R_joint"])}

    def at(curve, key, sel_map):
        return curve[sel_map[key]]

    c = {
        "hybrid_minus_lang_R_joint": paired(hyb[sel_hyb["R_joint"]], at(lang_curve, "R_joint", sel_lang)),
        "hybrid_minus_vis_R_joint": paired(hyb[sel_hyb["R_joint"]], at(vis_curve, "R_joint", sel_vis)),
        "hybrid_minus_ddo_R_joint": paired(hyb[sel_hyb["R_joint"]], at(ddo_curve, "R_joint", sel_ddo)),
        "hybrid_minus_lang_R_aug": paired(hyb[sel_hyb["R_aug"]], at(lang_curve, "R_aug", sel_lang)),
        "hybrid_minus_vis_R_aug": paired(hyb[sel_hyb["R_aug"]], at(vis_curve, "R_aug", sel_vis)),
        "hybrid_minus_ddo_R_aug": paired(hyb[sel_hyb["R_aug"]], at(ddo_curve, "R_aug", sel_ddo)),
        "peak_to_peak_hybrid_minus_vis": paired(hyb[argbest({k: mean(v) for k, v in hyb.items()})],
                                                vis_curve[argbest({k: mean(v) for k, v in vis_curve.items()})]),
        "peak_to_peak_hybrid_minus_lang": paired(hyb[argbest({k: mean(v) for k, v in hyb.items()})],
                                                 lang_curve[argbest({k: mean(v) for k, v in lang_curve.items()})]),
        "same_strength": {f"{float(m):g}": paired(hyb[float(m)], lang_curve[float(m)]) for m, _ in MULT},
    }
    rep = {"dataset": ds, "selection_lock_commit": why,
           "hyb_curve_mean": {f"{k:g}": round(mean(v), 2) for k, v in hyb.items()},
           "lang_curve_mean": {f"{k:g}": round(mean(v), 2) for k, v in lang_curve.items()},
           "vis_curve_mean": {f"{k:g}": round(mean(v), 2) for k, v in vis_curve.items()},
           "vis_selected": sel_vis, "lang_selected": sel_lang, "ddo_selected": sel_ddo, "hyb_selected": sel_hyb,
           "comparisons": c,
           "verdict": {
               "R_joint": ("混合椭球高于视觉协方差" if c["hybrid_minus_vis_R_joint"]["mean"] >= 0.5
                           else ("视觉协方差高于混合椭球" if c["hybrid_minus_vis_R_joint"]["mean"] <= -0.5
                                 else "混合椭球与视觉协方差之差较小")),
               "vs_ddo": ("混合椭球高于源域选参后的 DDO" if c["hybrid_minus_ddo_R_joint"]["mean"] >= 1.0
                          else "混合椭球相对源域选参后的 DDO 平均提升不足 1 个百分点")}}
    rj = os.path.join(OUT_DIR, f"report_{ds}.json")
    with open(rj, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, allow_nan=False)

    L = ["# Hybrid-ISDA / " + ds + ": 混合椭球与语言、视觉椭球的比较", "",
         f"选参锁定于 `{why[:7]}`。配对差为逐种子相减 (单位: 百分点)。", "",
         "| 椭球 | " + " | ".join(f"{k:g}×" for k in KEYS) + " | 规则一选中 | 规则二选中 |", "|---|" + "---|" * (len(KEYS) + 2),
         "| 混合 (hybrid) | " + " | ".join(_f(rep["hyb_curve_mean"][f"{k:g}"]) for k in KEYS)
         + f" | {rep['hyb_selected']['R_aug']:g}× | {rep['hyb_selected']['R_joint']:g}× |",
         "| 语言 | " + " | ".join(_f(rep["lang_curve_mean"][f"{k:g}"]) for k in KEYS)
         + f" | {sel_lang['R_aug']:g}× | {sel_lang['R_joint']:g}× |",
         "| 视觉协方差 | " + " | ".join(_f(rep["vis_curve_mean"][f"{k:g}"]) for k in KEYS)
         + f" | {sel_vis['R_aug']:g}× | {sel_vis['R_joint']:g}× |",
         "", "## 配对差 (按规则二源域选参)", "",
         f"- 混合 − 语言: {fmt(c['hybrid_minus_lang_R_joint'])}",
         f"- 混合 − 视觉协方差: {fmt(c['hybrid_minus_vis_R_joint'])}",
         f"- 混合 − DDO (选参后 {sel_ddo['R_joint']:g}): {fmt(c['hybrid_minus_ddo_R_joint'])}", "",
         "## 配对差 (按规则一源域选参)", "",
         f"- 混合 − 语言: {fmt(c['hybrid_minus_lang_R_aug'])}",
         f"- 混合 − 视觉协方差: {fmt(c['hybrid_minus_vis_R_aug'])}",
         f"- 混合 − DDO (选参后 {sel_ddo['R_aug']:g}): {fmt(c['hybrid_minus_ddo_R_aug'])}", "",
         "## 配对差 (同为各强度, 混合 − 语言)", ""]
    for m, _ in MULT:
        k = f"{float(m):g}"
        L.append(f"- {float(m):g}×: {fmt(c['same_strength'][k])}")
    with open(os.path.join(OUT_DIR, f"report_{ds}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[{ds}/final] 选择锁定于 {why[:7]}; 评估 {len(heads)} 个分类头")
    print("  混合:     " + " / ".join(f"{k:g}× {_f(rep['hyb_curve_mean'][f'{k:g}'])}" for k in KEYS))
    print("  语言:     " + " / ".join(f"{k:g}× {_f(rep['lang_curve_mean'][f'{k:g}'])}" for k in KEYS))
    print("  视觉:     " + " / ".join(f"{k:g}× {_f(rep['vis_curve_mean'][f'{k:g}'])}" for k in KEYS))
    print(f"[saved] {tj} ; {rj} ; report_{ds}.md")
    return 0


def stage_summary():
    reps = {}
    for ds in DATASETS:
        p = os.path.join(OUT_DIR, f"report_{ds}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                reps[ds] = json.load(f)
    assert reps, "没有任何数据集完成 --stage final"
    L = ["# Hybrid-ISDA 汇总: 混合椭球与语言、视觉椭球", "",
         "配对差为逐种子相减 (单位: 百分点)。正式比较按两条源域选参规则。", "",
         "| 数据集 | 混合 − 语言 (规则二) | 混合 − 视觉 (规则二) | 混合 − DDO (规则二) |", "|---|---|---|---|"]
    for ds in DATASETS:
        if ds not in reps:
            L.append(f"| {ds} | 未完成 | 未完成 | 未完成 |")
            continue
        c = reps[ds]["comparisons"]
        L.append(f"| {ds} | {fmt(c['hybrid_minus_lang_R_joint'])} | {fmt(c['hybrid_minus_vis_R_joint'])} | "
                 f"{fmt(c['hybrid_minus_ddo_R_joint'])} |")
    L += ["", "## 配对差 (按规则一源域选参)", "",
          "| 数据集 | 混合 − 语言 | 混合 − 视觉 | 混合 − DDO |", "|---|---|---|---|"]
    for ds in DATASETS:
        if ds not in reps:
            L.append(f"| {ds} | 未完成 | 未完成 | 未完成 |")
            continue
        c = reps[ds]["comparisons"]
        L.append(f"| {ds} | {fmt(c['hybrid_minus_lang_R_aug'])} | {fmt(c['hybrid_minus_vis_R_aug'])} | "
                 f"{fmt(c['hybrid_minus_ddo_R_aug'])} |")
    L += ["", "## 各数据集的读法", ""]
    for ds in DATASETS:
        if ds in reps:
            v = reps[ds]["verdict"]
            L.append(f"- {ds}: 相对视觉协方差 {v['R_joint']}; 相对 DDO {v['vs_ddo']}。")
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n[saved] {os.path.join(OUT_DIR, 'summary.md')}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASETS, default="")
    ap.add_argument("--stage", required=True, choices=("source", "final", "summary"))
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.stage == "summary":
        return stage_summary()
    assert a.dataset, "--stage source / final 需要 --dataset"
    return stage_source(a.dataset) if a.stage == "source" else stage_final(a.dataset)


if __name__ == "__main__":
    sys.exit(main())
