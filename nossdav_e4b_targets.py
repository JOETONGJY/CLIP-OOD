"""P2-C: E4b 更高等精度目标 (DDO-clean 锚) + 逐图重采样重选 bootstrap (protocol.md v1.2)。

目标准确率锚 (全方法同一绝对目标, 实测配置):
  CE-clean 锚:  clean − {1,2,3,5,10} pp                 (Phase 1 既有, 保留)
  DDO-clean 锚: clean − {0,0.5,1,2,3,5,10} pp           (GPT 外审新增, 高精度区域)
对每个 (目标, 方法): B_min = 达到目标的最低平均字节配置 (附 cond 名与实际精度),
Saving = (B_DDO − B_m)/B_DDO; 另报 vs CE+JPEGAug (最强增强基线, 若已评估);
逐 seed 独立 B (用该 seed 的 acc 判定)。

bootstrap (DDO-clean 锚): 图像级重采样 B 次, 每次重采样后对每个方法重做最低成本
配置选择 (acc = 该方法 3 seeds 在重采样样本上的均值), 得 B_min 分布与 infeasible
比例; DuPo(及增强臂) 相对 DDO 的 saving 取同批重采样的配对分布, CI = 2.5/97.5 分位。

输入: tables/{ds}_e1_summary.json (+ --dense 时 tables/{ds}_e1dense_summary.json),
      conditions/{ds}_eval_aug.json (--aug 时, JPEG-Aug 三臂),
      conditions/predictions/{aug_}{ds}_target_test_{cond}.npz (逐图 correct)。
输出: E4_rate_accuracy/e4b_targets_{ds}.{md,csv}, e4b_bootstrap_{ds}.csv

用法: python nossdav_e4b_targets.py [--datasets PACS CUB] [--boot 2000] [--dense] [--aug]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from nossdav_common import DATASETS, OUT_DIR, resolve_heads  # noqa: E402

TAB = os.path.join(OUT_DIR, "tables")
COND = os.path.join(OUT_DIR, "conditions")
PRED = os.path.join(COND, "predictions")
OUT = os.path.join(OUT_DIR, "E4_rate_accuracy")
CE_DELTAS = [1, 2, 3, 5, 10]
DDO_DELTAS = [0, 0.5, 1, 2, 3, 5, 10]
AUG_RUN_PREFIX = {"CE+JPEGAug": "ce", "DDO+JPEGAug": "ddo", "DuPo+JPEGAug": "hybrid"}


def load_npz(ds, cond, prefix=""):
    p = os.path.join(PRED, f"{prefix}{ds}_target_test_{cond}.npz")
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def collect(ds, use_dense, use_aug, seeds):
    """methods[m][c] = {"mean": float, "seeds": [acc×S]}; kb: {cond: mean_kb}; conds 按字节升序。"""
    methods, kb = {}, {}
    tags = ["e1"] + (["e1dense"] if use_dense else [])
    if use_dense and not os.path.exists(os.path.join(TAB, f"{ds}_e1dense_summary.json")):
        raise FileNotFoundError(f"--dense 指定但 {ds}_e1dense_summary.json 不存在 — 先生成密集/联合轴汇总")
    for tag in tags:
        p = os.path.join(TAB, f"{ds}_{tag}_summary.json")
        if not os.path.exists(p):
            if tag == "e1dense":
                raise FileNotFoundError(p)
            continue
        s = json.load(open(p, encoding="utf-8"))
        for c, v in s["bytes"].items():
            if c in kb and abs(kb[c] - v["mean_kb"]) > 0.01:
                raise AssertionError(f"{ds} {tag} 与既有 summary 的 {c} 字节不一致 "
                                     f"({kb[c]:.2f} vs {v['mean_kb']:.2f}) — 网格冲突")
            kb.setdefault(c, v["mean_kb"])
        for m, accs in s["acc"].items():
            for c, v in accs.items():
                slot = methods.setdefault(m, {})
                if c in slot and abs(slot[c]["mean"] - v) > 0.01:
                    raise AssertionError(f"{ds} {tag} 与既有 summary 的 {m}/{c} acc 不一致 "
                                         f"({slot[c]['mean']:.2f} vs {v:.2f})")
                slot.setdefault(c, {"mean": v, "seeds": s["acc_per_seed"][m][c]})
    if use_aug:
        p = os.path.join(COND, f"{ds}_eval_aug.json")
        if os.path.exists(p):
            ej = json.load(open(p, encoding="utf-8"))
            tt = ej["results"]["target_test"]
            for cond, runs in tt.items():
                kb.setdefault(cond, None)
                per_m = {}
                for r, v in runs.items():
                    per_m.setdefault(v["method"], []).append((int(r.rsplit("seed", 1)[1]), v["acc"]))
                for m, lst in per_m.items():
                    lst.sort()
                    accs = [a for _, a in lst]
                    slot = methods.setdefault(m, {})
                    if cond not in slot:
                        slot[cond] = {"mean": float(np.mean(accs)), "seeds": accs}
    conds = sorted([c for c in kb if kb[c] is not None], key=lambda c: kb[c])
    return methods, kb, conds


def runs_of(m, ds):
    hm = resolve_heads(ds)
    if m in AUG_RUN_PREFIX:
        return [f"{ds}_jpeg_aug_{AUG_RUN_PREFIX[m]}_seed{s}" for s in (1, 2, 3)]
    return hm[m]["runs"] if m in hm else []


def min_kb(method, conds, kb, target):
    """实测最低字节达标配置 (mean acc)。返回 (kb, cond, acc) 或 None。"""
    best = None
    for c in conds:
        slot = method.get(c)
        if slot is not None and slot["mean"] >= target and (best is None or kb[c] < best[0]):
            best = (kb[c], c, slot["mean"])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--boot_methods", nargs="*",
                    default=["DuPo", "DDO", "CE-Only", "DuPo+JPEGAug", "DDO+JPEGAug", "CE+JPEGAug"])
    ap.add_argument("--boot_seed", type=int, default=20261225)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    for ds in a.datasets:
        methods, kb, conds = collect(ds, a.dense, a.aug, a.boot_seed)
        if "DDO" not in methods or "clean" not in methods.get("DDO", {}):
            print(f"[skip] {ds}: 缺 DDO clean")
            continue
        anchor = {m: methods[m]["clean"]["mean"] for m in ("CE-Only", "DDO") if m in methods}
        rows = ["anchor,target_pp,target_acc,method,B_min_kb,B_cond,actual_acc,"
                "saving_vs_ddo_pct,saving_vs_bestaug_pct,B_seed1,B_seed2,B_seed3"]
        md = [f"# E4b 更高等精度目标 — {ds} (protocol v1.2 P2-C; 实测配置, 全方法同一绝对目标)", ""]
        aug_arms = [m for m in AUG_RUN_PREFIX if m in methods]
        for anchor_m, deltas in (("CE-Only", CE_DELTAS), ("DDO", DDO_DELTAS)):
            base = anchor[anchor_m]
            md += [f"## 锚: {anchor_m} clean = {base:.2f}%", "",
                   "vs 最强JPEGAug = 与已评估增强臂中 B_min 最小者比较 (数据驱动, 审查修正; "
                   "臂: " + (", ".join(aug_arms) if aug_arms else "未评估") + ")", "",
                   "| Δ(pp) | 目标acc | Method | B_min KB | 配置 | 实际acc | Saving vs DDO | vs 最强JPEGAug |",
                   "|---|---|---|---|---|---|---|---|"]
            for d in deltas:
                target = base - d
                sols = {m: min_kb(methods[m], conds, kb, target) for m in methods}
                b_ddo = (sols.get("DDO") or (None,))[0]
                b_aug = min((sols[m][0] for m in aug_arms if sols[m] is not None), default=None)
                for m in methods:
                    best = sols[m]
                    if best is None:
                        rows.append(f"{anchor_m},{d},{target:.2f},{m},NA,NA,NA,NA,NA,NA,NA,NA")
                        continue
                    b, c, acc = best
                    seeds_b = []
                    for si in range(len(methods[m][c]["seeds"])):
                        sb = next((kb[c2] for c2 in conds if c2 in methods[m]
                                   and len(methods[m][c2]["seeds"]) > si
                                   and methods[m][c2]["seeds"][si] >= target), None)
                        seeds_b.append("NA" if sb is None else f"{sb:.2f}")
                    sv_ddo = f"{100.0 * (b_ddo - b) / b_ddo:.1f}" if b_ddo else "NA"
                    sv_aug = f"{100.0 * (b_aug - b) / b_aug:.1f}" if b_aug else "NA"
                    rows.append(f"{anchor_m},{d},{target:.2f},{m},{b:.2f},{c},{acc:.2f},{sv_ddo},{sv_aug},"
                                + ",".join(seeds_b))
                for m in ("DuPo", "DDO", "CE-Only") + tuple(aug_arms):
                    if m not in sols:
                        continue
                    best = sols[m]
                    if best is None:
                        md.append(f"| {d} | {target:.2f} | {m} | N/A | — | N/A | N/A | N/A |")
                    else:
                        b, c, acc = best
                        sv = f"{100.0 * (b_ddo - b) / b_ddo:+.1f}%" if b_ddo else "N/A"
                        sv2 = (f"{100.0 * (b_aug - b) / b_aug:+.1f}%" if b_aug else "N/A")
                        md.append(f"| {d} | {target:.2f} | {m} | {b:.2f} | {c} | {acc:.2f} | {sv} | {sv2} |")
            md.append("")

        # ---- bootstrap: DDO-clean 锚两种口径 (protocol v1.2 P2-C; GPT 外审修订) ----
        # fixed: 目标 = DDO clean 点估计 − Δ (原口径; Δ=0 处 DDO 自身有 survivor 不可行偏倚)
        # pair:  目标_j = DDO 第 j 次重采样的 clean 均值 − Δ (每次重采样重算锚点; DDO 在自身
        #        锚处恒可行, 节省 CI 不被 survivor 偏倚污染 —— 外审建议口径)
        brows = ["anchor_mode,target_pp,method,B_min_median_kb,B_min_lo,B_min_hi,"
                 "saving_vs_ddo_mean_pct,saving_lo,saving_hi,infeasible_frac,note"]
        if a.boot > 0:
            rng = np.random.default_rng(a.boot_seed)
            mats = {}      # (m, c) -> (S, N) float32
            missing = []
            for m in [x for x in a.boot_methods if x in methods]:
                prefix = "aug_" if m in AUG_RUN_PREFIX else ""
                rn = runs_of(m, ds)
                for c in conds:
                    z = load_npz(ds, c, prefix)
                    if z is None:
                        missing.append(f"{m}/{c}: npz 缺失")
                        continue
                    names = [str(x) for x in z["runs"]]
                    rows_i = [i for i, r in enumerate(names) if r in rn]
                    if len(rows_i) != len(rn) or not rows_i:
                        missing.append(f"{m}/{c}: run 不齐 ({len(rows_i)}/{len(rn)})")
                        continue
                    mats[(m, c)] = z["correct"][rows_i].astype(np.float32)
            if missing:
                print(f"[e4b] [WARN] bootstrap 覆盖缺失 {len(missing)} 项 (这些 cond 从该方法的重采样搜索中剔除): "
                      + "; ".join(missing[:8]) + ("..." if len(missing) > 8 else ""))
            base_key = (a.boot_methods[0], "clean")
            if base_key not in mats:
                print(f"[e4b] [拒绝] {base_key[0]} 的 clean npz 缺失, 无法确定样本数")
                continue
            bmethods = [m for m in a.boot_methods if (m, "clean") in mats]
            n = mats[base_key].shape[1]
            # 第一遍: 逐 chunk 累积每方法每条件的重采样精度向量 (B,) —— 之后所有模式共享同一批 idx
            acc_res = {m: {} for m in bmethods}
            for chunk in range(0, a.boot, 250):
                bsz = min(250, a.boot - chunk)
                idx = rng.integers(0, n, size=(bsz, n))
                for m in bmethods:
                    for c in conds:
                        g = mats.get((m, c))
                        if g is None:
                            continue
                        # (S,N) × idx (bsz,N) → (S,bsz,N): 先图像维 axis=2 得 (S,bsz), 再 seeds 维 axis=0 得 (bsz,);
                        # ×100 与 summary json 百分数口径对齐 (单位一致性审查修正)
                        v = 100.0 * g[:, idx].mean(axis=2).mean(axis=0)
                        assert v.shape == (bsz,), f"bootstrap 形状回归: {m}/{c}"
                        assert 0.0 <= v.max() <= 100.0, f"bootstrap acc 越界: {m}/{c}"
                        acc_res[m].setdefault(c, []).append(v)
            accm, kbm, cnd = {}, {}, {}
            for m in bmethods:
                acc_res[m] = {c: np.concatenate(v) for c, v in acc_res[m].items()}  # 摊平 chunk 列表 → (B,)
                assert all(len(v) == a.boot for v in acc_res[m].values()), f"{m} 重采样长度不一致"
                cnd[m] = [c for c in conds if c in acc_res[m]]
                accm[m] = np.stack([acc_res[m][c] for c in cnd[m]])      # (C, B)
                kbm[m] = np.array([kb[c] for c in cnd[m]])

            def bmin_dist(m, tgt_vec):
                """逐重采样最低字节达标配置; 不可行=NaN。返回 (bmin (B,), infeasible 数)。"""
                feas = (accm[m] >= tgt_vec[None, :]).any(axis=0)
                kbmat = np.where((accm[m] >= tgt_vec[None, :]), kbm[m][:, None], np.inf)
                b = kbmat.min(axis=0)
                b[~np.isfinite(b)] = np.nan
                return b, int((~feas).sum())

            clean_i = cnd["DDO"].index("clean")
            anchor_vec = accm["DDO"][clean_i]                             # 逐重采样 DDO clean
            for mode in ("fixed", "pair"):
                for dlt in DDO_DELTAS:
                    tgt_vec = np.full(a.boot, anchor["DDO"] - dlt) if mode == "fixed" else anchor_vec - dlt
                    dd_b, dd_inf = bmin_dist("DDO", tgt_vec)
                    for m in bmethods:
                        b, inf = bmin_dist(m, tgt_vec)
                        inf_frac = inf / float(a.boot)
                        note = " (survivor-conditional)" if inf_frac > 0.2 else ""
                        if m == "DDO":
                            sv = ("0.0", "0.0", "0.0")
                        else:
                            pair = 100.0 * (dd_b - b) / dd_b
                            pair = pair[~np.isnan(pair)]
                            if len(pair):
                                lo, hi = np.percentile(pair, [2.5, 97.5])
                                sv = (f"{np.mean(pair):.1f}", f"{lo:.1f}", f"{hi:.1f}")
                            else:
                                sv = ("NA", "NA", "NA")
                        fin = b[~np.isnan(b)]
                        med = np.nanmedian(fin) if len(fin) else np.nan
                        plo, phi = (np.nanpercentile(fin, [2.5, 97.5]) if len(fin) else (np.nan, np.nan))
                        brows.append(f"{mode},{dlt:g},{m},{med:.2f},{plo:.2f},{phi:.2f},"
                                     f"{sv[0]},{sv[1]},{sv[2]},{inf_frac:.4f},{note}")
        with open(os.path.join(OUT, f"e4b_targets_{ds}.csv"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")
        with open(os.path.join(OUT, f"e4b_targets_{ds}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")
        if a.boot > 0:
            with open(os.path.join(OUT, f"e4b_bootstrap_{ds}.csv"), "w", encoding="utf-8") as f:
                f.write("\n".join(brows) + "\n")
        print(f"[e4b] {ds} 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
