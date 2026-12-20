# -*- coding: utf-8 -*-
"""视觉协方差对照 (VisCov-ISDA) 的源域选参、事后目标域评估与汇总。

顺序不能调换:
  1. python viscov_report.py --dataset PACS --stage source
     训练全部完成后运行。只用源域验证指标选强度, 写 source_selection_{ds}.json 与 .md (不含任何目标域数字)。
  2. git add experiment_results/VisCov-ISDA/source_selection_PACS.json && git commit ...
     选参文件必须被 git 跟踪且没有未提交的修改, 下一步才允许运行。
  3. python viscov_report.py --dataset PACS --stage final
     评估 15 个分类头, 写 target_eval_{ds}.json; 与已有的语言椭球 (lang_full) 和同谱随机椭球 (rand_full)
     的 ISDA 结果做逐种子配对比较, 写 report_{ds}.json 与 .md。
  4. python viscov_report.py --stage summary
     汇总四个数据集, 写 summary.md。

已有的语言 / 随机椭球结果只读取、不重跑: 目标域精度来自 experiment_results 下各 *_target_eval*.json,
源域选参结果来自 P4-CrossDataset/{ds}_source_selection.json (CUB 为 Stage1C-Training/s12_source_selection.json)。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from run_status import git_info, result_is_complete
from run_viscov_isda import DATASETS, MULT, OUT_DIR, ROOT, SEEDS, calib_path, jobs_for, sha256_file

AUGS = ["solarize", "equalize", "posterize", "autocontrast", "grayscale", "blur", "colorjitter"]
TAG_OF = {0.5: "x0p5", 1.0: "x1", 2.0: "x2", 4.0: "x4", 8.0: "x8"}
KEYS = [float(m) for m, _ in MULT]                         # 强度从小到大


def _f(x):
    return f"{x:.2f}"


def argbest(curve):
    """取最大值对应的强度; 并列 (均值完全相等) 取较小的强度 —— 与 p1_independent_report.argbest 相同。"""
    best = max(curve.values())
    return min((a for a, v in curve.items() if v == best), key=float)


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
        assert float(r["run_config"]["ld_lam"]) == float(cal["arms"]["isda_vis"]["scan"][j["strength"]]), \
            f"{j['run']}: λ 与标定值不符"
        runs[j["run"]] = {"strength": float(j["strength"]), "clean_acc": sv["clean"]["acc"],
                          "mean_aug_acc": sv["mean_aug_acc"], "mean_aug_ce": sv["mean_aug_ce"],
                          "head_sha256": sha256_file(j["head"]), "result_sha256": sha256_file(j["path"]),
                          "git_commit": (r.get("git") or {}).get("commit"), "git_dirty": (r.get("git") or {}).get("dirty"),
                          "elapsed": r.get("elapsed_seconds")}

    def curve(field):
        return {k: float(np.mean([v[field] for v in runs.values() if v["strength"] == k])) for k in KEYS}

    aug, clean = curve("mean_aug_acc"), curve("clean_acc")
    joint = {k: 0.5 * clean[k] + 0.5 * aug[k] for k in KEYS}
    sel = {"R_aug": argbest(aug), "R_joint": argbest(joint), "mean_aug_acc": aug, "clean_acc": clean, "score_joint": joint}
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(), "dataset": ds, "target_info_present": False,
           "calibration_sha256": csha, "selection": sel, "runs": runs,
           "n_dirty_runs": sum(bool(v["git_dirty"]) for v in runs.values())}
    os.makedirs(OUT_DIR, exist_ok=True)
    sj = os.path.join(OUT_DIR, f"source_selection_{ds}.json")
    with open(sj, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
    L = [f"# VisCov-ISDA / {ds}: 源域验证与选参 (目标域评估之前)", "",
         f"15 个 run 全部 `--target_eval none`(逐个断言), λ 与标定值逐位核对。训练时工作区不干净的 run 数: {out['n_dirty_runs']}。", "",
         "| 指标 | " + " | ".join(f"{k:g}×" for k in KEYS) + " |", "|---|" + "---|" * len(KEYS),
         "| 增强 Acc (7 种扰动均值) | " + " | ".join(_f(aug[k]) for k in KEYS) + " |",
         "| 干净 Acc | " + " | ".join(_f(clean[k]) for k in KEYS) + " |",
         "| 联合分数 (各占一半) | " + " | ".join(_f(joint[k]) for k in KEYS) + " |",
         "", f"选参: 规则一 (只看增强 Acc) = {sel['R_aug']:g}×; 规则二 (干净与增强各半) = {sel['R_joint']:g}×。"]
    with open(os.path.join(OUT_DIR, f"source_selection_{ds}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[{ds}/source] 核对通过; 选参: 规则一 {sel['R_aug']:g}× / 规则二 {sel['R_joint']:g}×; "
          f"训练时工作区不干净的 run: {out['n_dirty_runs']} / {len(runs)}")
    print(f"[saved] {sj} —— 提交之后才能运行 --stage final")
    return 0


def posthoc_target_acc():
    """已有的事后目标域评估: {run 名: target_acc}。只读。"""
    out = {}
    for root, _, files in os.walk(os.path.join(ROOT, "experiment_results")):
        for fn in files:
            if "target_eval" in fn and fn.endswith(".json"):
                try:
                    with open(os.path.join(root, fn), encoding="utf-8") as f:
                        heads = json.load(f).get("heads")
                except (OSError, ValueError):
                    continue
                for name, v in (heads or {}).items():
                    if isinstance(v, dict) and v.get("target_acc") is not None:
                        out[name] = float(v["target_acc"])
    return out


def ref_prefix(ds, arm):
    """已有的语言 / 同谱随机椭球 ISDA run 的标签前缀 (不含强度与种子)。"""
    if ds == "CUB":
        return "s1c_isda" if arm == "lang" else "s12_isda_rand"
    return f"p4_isda_{arm}"


def ref_selection(ds):
    """已有的语言椭球 ISDA 在两条规则下选中的强度。"""
    p = (os.path.join(ROOT, "experiment_results", "Stage1C-Training", "s12_source_selection.json") if ds == "CUB"
         else os.path.join(ROOT, "experiment_results", "P4-CrossDataset", f"{ds}_source_selection.json"))
    with open(p, encoding="utf-8") as f:
        node = json.load(f)["selection"]["language" if ds == "CUB" else "lang"]
    return {"R_aug": float(node["R_aug"]), "R_joint": float(node["R_joint"])}


def paired(a, b):
    """逐种子配对差 a − b (a、b 都是 {seed: 精度})。"""
    d = [a[s] - b[s] for s in SEEDS]
    return {"per_seed": [round(x, 2) for x in d], "mean": round(float(np.mean(d)), 2), "n_pos": int(sum(x > 0 for x in d))}


def verdict(p):
    """对“语言椭球 − 视觉协方差”的配对结果给出读法 (阈值 0.5 个百分点, 与已有实验的研发门槛一致)。"""
    if p["mean"] >= 0.5 and p["n_pos"] == len(SEEDS):
        return "语言椭球高于视觉协方差"
    if p["mean"] <= -0.5 and p["n_pos"] == 0:
        return "视觉协方差高于语言椭球"
    if abs(p["mean"]) < 0.5:
        return "两者之差的均值小于 0.5 个百分点"
    return "差值的方向或种子一致性不满足上述任一条, 需要人工判读"


def stage_final(ds):
    from eval_heads_targets import HeadEvaluator, selection_is_locked
    sj = os.path.join(OUT_DIR, f"source_selection_{ds}.json")
    locked, why = selection_is_locked(sj)
    if not locked:
        print(f"拒绝运行: 选参文件尚未锁定 —— {why}")
        print(f"先执行: git add {os.path.relpath(sj, ROOT)} && git commit -m \"VisCov-ISDA {ds} 选参\"")
        return 2
    with open(sj, encoding="utf-8") as f:
        sel = json.load(f)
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
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(), "selection_lock_commit": why,
           "selection_sha256": sha256_file(sj), "target_cache": ev.target_meta, "heads": heads}
    with open(tj, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)

    # ---- 曲线: {强度: {seed: 精度}} ----
    vis = {}
    for j in jobs:
        vis.setdefault(float(j["strength"]), {})[j["seed"]] = heads[j["run"]]["target_acc"]
    known = posthoc_target_acc()
    ref, have_rand, ref_arms = {}, True, []
    for arm in ("lang", "rand"):
        probe = [f"{ds}_{ref_prefix(ds, arm)}_{tag}_seed{s}"
                 for m, tag in MULT for s in SEEDS]
        if all(name in known for name in probe):
            ref[arm] = {}
            for m, tag in MULT:
                d = {}
                for s in SEEDS:
                    name = f"{ds}_{ref_prefix(ds, arm)}_{tag}_seed{s}"
                    d[s] = known[name]
                ref[arm][float(m)] = d
            ref_arms.append(arm)
        elif arm == "lang":
            raise AssertionError(f"{ds}: lang 参照 (p4_isda_lang_*) 的事后评估缺失")
        else:
            have_rand = False
            print(f"[warn] {ds}: rand 参照缺失 (LADA 精简矩阵已取消该臂) —— 跳过 rand 对照",
                  flush=True)

    def mean(d):
        return round(float(np.mean([d[s] for s in SEEDS])), 2)

    def best(d):
        return max(d, key=lambda k: (mean(d[k]), -k))          # 均值最高; 并列取较小强度

    rs = ref_selection(ds)
    lang_sel = {"R_aug": ref["lang"][rs["R_aug"]], "R_joint": ref["lang"][rs["R_joint"]]}
    vis_sel = {"R_aug": vis[sel["selection"]["R_aug"]], "R_joint": vis[sel["selection"]["R_joint"]]}
    cmp_ = {
        "same_strength_lang_minus_vis": {f"{m:g}": paired(ref["lang"][m], vis[m]) for m in KEYS},
        "peak_to_peak_lang_minus_vis": paired(ref["lang"][best(ref["lang"])], vis[best(vis)]),
        "source_selected_lang_minus_vis": {rule: paired(lang_sel[rule], vis_sel[rule]) for rule in ("R_aug", "R_joint")},
    }
    if have_rand:
        cmp_["peak_to_peak_vis_minus_rand"] = paired(vis[best(vis)], ref["rand"][best(ref["rand"])])
        cmp_["peak_to_peak_lang_minus_rand"] = paired(ref["lang"][best(ref["lang"])], ref["rand"][best(ref["rand"])])
    rep = {"dataset": ds, "selection_lock_commit": why,
           "vis_curve_mean": {f"{m:g}": mean(vis[m]) for m in KEYS},
           "lang_curve_mean": {f"{m:g}": mean(ref["lang"][m]) for m in KEYS},
           "vis_per_seed": {f"{m:g}": [round(vis[m][s], 2) for s in SEEDS] for m in KEYS},
           "lang_per_seed": {f"{m:g}": [round(ref["lang"][m][s], 2) for s in SEEDS] for m in KEYS},
           "vis_peak_strength": best(vis), "lang_peak_strength": best(ref["lang"]),
           **({"rand_peak_strength": best(ref["rand"]),
               "rand_curve_mean": {f"{m:g}": mean(ref["rand"][m]) for m in KEYS}} if have_rand else {}),
           "vis_selected": {k: float(sel["selection"][k]) for k in ("R_aug", "R_joint")},
           "lang_selected": rs, "comparisons": cmp_,
           "verdict": {"peak_to_peak": verdict(cmp_["peak_to_peak_lang_minus_vis"]),
                       "R_aug": verdict(cmp_["source_selected_lang_minus_vis"]["R_aug"]),
                       "R_joint": verdict(cmp_["source_selected_lang_minus_vis"]["R_joint"])}}
    rj = os.path.join(OUT_DIR, f"report_{ds}.json")
    with open(rj, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1, allow_nan=False)

    def fmt(p):
        return f"{p['mean']:+.2f} (" + " / ".join(f"{x:+.2f}" for x in p["per_seed"]) + f"; 正 {p['n_pos']}/{len(SEEDS)})"

    L = [f"# VisCov-ISDA / {ds}: 视觉协方差椭球与语言椭球的比较", "",
         f"选参锁定于 `{why[:7]}`。目标域精度为 3 个随机种子的均值; 配对差为逐种子相减 (语言 − 视觉协方差, 单位: 百分点)。", "",
         "| 椭球 | " + " | ".join(f"{k:g}×" for k in KEYS) + " | 最优强度 | 规则一选中 | 规则二选中 |", "|---|" + "---|" * (len(KEYS) + 3),
         "| 视觉协方差 | " + " | ".join(_f(rep["vis_curve_mean"][f"{k:g}"]) for k in KEYS)
         + f" | {rep['vis_peak_strength']:g}× | {rep['vis_selected']['R_aug']:g}× | {rep['vis_selected']['R_joint']:g}× |",
         "| 语言 | " + " | ".join(_f(rep["lang_curve_mean"][f"{k:g}"]) for k in KEYS)
         + f" | {rep['lang_peak_strength']:g}× | {rs['R_aug']:g}× | {rs['R_joint']:g}× |"]
    if have_rand:
        L.append("| 同谱随机 | " + " | ".join(_f(rep["rand_curve_mean"][f"{k:g}"]) for k in KEYS)
                 + f" | {rep['rand_peak_strength']:g}× | — | — |")
    L += ["", "## 配对差 (语言椭球 − 视觉协方差)", "",
          "| 比较方式 | 均值 (逐种子; 为正的种子数) | 读法 |", "|---|---|---|"]
    for rule in ("R_aug", "R_joint"):
        L.append(f"| 源域选参, 规则{'一' if rule == 'R_aug' else '二'} | {fmt(cmp_['source_selected_lang_minus_vis'][rule])} | "
                 f"{verdict(cmp_['source_selected_lang_minus_vis'][rule])} |")
    L.append(f"| 各自最优强度 (事后) | {fmt(cmp_['peak_to_peak_lang_minus_vis'])} | {verdict(cmp_['peak_to_peak_lang_minus_vis'])} |")
    for m in KEYS:
        L.append(f"| 同为 {m:g}× | {fmt(cmp_['same_strength_lang_minus_vis'][f'{m:g}'])} | — |")
    if have_rand:
        L += ["", "## 参考: 与同谱随机椭球的差 (各自最优强度, 事后)", "",
              f"- 语言 − 随机: {fmt(cmp_['peak_to_peak_lang_minus_rand'])}",
              f"- 视觉协方差 − 随机: {fmt(cmp_['peak_to_peak_vis_minus_rand'])}"]
    L += ["", "“各自最优强度”用到了目标域结果, 只用于分析; 正式比较以两条源域选参规则为准。"]
    with open(os.path.join(OUT_DIR, f"report_{ds}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[{ds}/final] 选择锁定于 {why[:7]}; 评估 {len(heads)} 个分类头")
    print("  视觉协方差: " + " / ".join(f"{k:g}× {_f(rep['vis_curve_mean'][f'{k:g}'])}" for k in KEYS))
    print("  语言椭球:   " + " / ".join(f"{k:g}× {_f(rep['lang_curve_mean'][f'{k:g}'])}" for k in KEYS))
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
    L = ["# VisCov-ISDA 汇总: 视觉协方差椭球与语言椭球", "",
         "配对差为语言椭球 − 视觉协方差 (百分点; 逐种子; 为正的种子数)。正式比较以两条源域选参规则为准。", "",
         "| 数据集 | 源域选参 规则一 | 源域选参 规则二 | 各自最优强度 (事后) "
         + "| 视觉协方差 − 随机 (各自最优, 事后) |",
         "|---|---|---|---|---|"]

    def fmt(p):
        return f"{p['mean']:+.2f} (" + " / ".join(f"{x:+.2f}" for x in p["per_seed"]) + f"; 正 {p['n_pos']}/{len(SEEDS)})"

    for ds in DATASETS:
        if ds not in reps:
            L.append(f"| {ds} | 未完成 | 未完成 | 未完成 | — |")
            continue
        c = reps[ds]["comparisons"]
        rand_cell = f"{fmt(c['peak_to_peak_vis_minus_rand'])} |" if 'peak_to_peak_vis_minus_rand' in c else "— |"
        L.append(f"| {ds} | {fmt(c['source_selected_lang_minus_vis']['R_aug'])} | {fmt(c['source_selected_lang_minus_vis']['R_joint'])} | "
                 f"{fmt(c['peak_to_peak_lang_minus_vis'])} | {rand_cell}")
    L += ["", "## 各数据集的读法", ""]
    for ds in DATASETS:
        if ds in reps:
            v = reps[ds]["verdict"]
            L.append(f"- {ds}: 规则一 {v['R_aug']}; 规则二 {v['R_joint']}; 各自最优强度 (事后) {v['peak_to_peak']}。")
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
