"""E1/E2 汇总表格: 从 conditions/{ds}_eval.json + predictions npz 生成主表 / 退化表 / bootstrap CI。

输入: experiment_results/NOSSDAV2027/conditions/{ds}_eval.json
      experiment_results/NOSSDAV2027/conditions/predictions/{ds}_target_test_{cond}.npz
输出: E1_jpeg/{e1_main.md, e1_drop.md, e1_retention.csv, e1_bytes.csv, e1_paired.csv, e1_bootstrap.md}
      E2_resolution/{e2_main.md, e2_drop.md, e2_downsample.csv}
      tables/{ds}_{e1|e2}_summary.json  (E4/E5 复用)

用法: python nossdav_e1_tables.py [--datasets PACS CUB]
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

from nossdav_common import DATASETS, METHOD_ORDER, JPEG_QUALITIES, RES_SHORTS, OUT_DIR  # noqa: E402

COND_DIR = os.path.join(OUT_DIR, "conditions")
PRED_DIR = os.path.join(COND_DIR, "predictions")
BOOT_N = 10000
BOOT_SEED = 20261224


def load_npz(ds, split, cond):
    p = os.path.join(PRED_DIR, f"{ds}_{split}_{cond}.npz")
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def paired_bootstrap(z, runs_a, runs_b, rng):
    """逐图配对 bootstrap 95% CI (pp)。每次重采样内先按种子平均再求均值。
    返回 (mean_diff, lo, hi, n_pos_seeds, per_seed)。"""
    name_to_i = {r: i for i, r in enumerate([str(x) for x in z["runs"]])}
    ca = np.stack([z["correct"][name_to_i[r]] for r in runs_a]).astype(np.int16)  # (R, N)
    cb = np.stack([z["correct"][name_to_i[r]] for r in runs_b]).astype(np.int16)
    diffs = ca - cb
    n = diffs.shape[1]
    mean = 100.0 * float(diffs.mean())
    idx = rng.integers(0, n, size=(BOOT_N, n))
    # (R,N) × idx (B,N) → (R,B,N): 先图像维 axis=2 求每重采样均值 (R,B), 再种子维 axis=0 (B,)
    boot = 100.0 * diffs[:, idx].mean(axis=2).mean(axis=0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    per_seed = [100.0 * float(d.mean()) for d in diffs]
    return mean, float(lo), float(hi), int(sum(1 for d in per_seed if d > 0)), per_seed


def write_tables(ds, conds, low_set, out_dir, tag):
    ej = json.load(open(os.path.join(COND_DIR, f"{ds}_eval.json"), encoding="utf-8"))
    tt = ej["results"]["target_test"]
    npzs = {}
    for cond in conds:
        z = load_npz(ds, "target_test", cond)
        if z is None:
            print(f"[missing] {ds} target_test {cond} — 跳过该条件")
            continue
        npzs[cond] = z
    conds = [c for c in conds if c in npzs]
    core_conds = [c for c in conds if c != "clean"]

    run_acc = {cond: {str(r): 100.0 * float(z["correct"][i].sum()) / z["correct"].shape[1]
                      for i, r in enumerate(z["runs"])}
               for cond, z in npzs.items()}
    seed_of = lambda r: int(r.rsplit("seed", 1)[1])
    runs_m = {m: sorted([r for r in tt["clean"] if tt["clean"][r]["method"] == m], key=seed_of)
              for m in METHOD_ORDER}

    def mm_acc(m, cond):
        return float(np.mean([run_acc[cond][r] for r in runs_m[m]]))

    os.makedirs(out_dir, exist_ok=True)

    # ---- 主表 ----
    L = [f"# {tag.upper()} 主表 — {ds} 目标域 (3 seeds 均值, %; clean = 本管线重编码)", "",
         "| Method | clean | " + " | ".join(conds[1:]) + " | Avg | Low Avg |",
         "|---|" + "---|" * (len(conds) + 1) + "|"]
    avg_tbl, low_tbl = {}, {}
    for m in METHOD_ORDER:
        vals = [mm_acc(m, c) for c in conds]
        avg = float(np.mean([mm_acc(m, c) for c in core_conds]))
        low_list = [mm_acc(m, c) for c in core_conds if c in low_set]
        low = float(np.mean(low_list)) if low_list else float("nan")
        avg_tbl[m], low_tbl[m] = avg, (None if np.isnan(low) else low)
        low_cell = "NA" if np.isnan(low) else f"**{low:.2f}**"
        L.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in vals) + f" | **{avg:.2f}** | {low_cell} |")
    with open(os.path.join(out_dir, f"{tag}_main_{ds}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    # ---- 退化表 (相对本方法 clean, pp) ----
    L = [f"# {tag.upper()} 准确率退化 (本方法 clean − acc(条件), pp; 3 seeds 均值) — {ds}", "",
         "| Method | " + " | ".join(conds[1:]) + " | Avg drop | Low drop |",
         "|---|" + "---|" * (len(conds) + 1) + "|"]
    drops_tbl = {}
    for m in METHOD_ORDER:
        cl = mm_acc(m, "clean")
        drops = [cl - mm_acc(m, c) for c in conds[1:]]
        core = [cl - mm_acc(m, c) for c in core_conds]
        lowd = [cl - mm_acc(m, c) for c in core_conds if c in low_set]
        drops_tbl[m] = {c: cl - mm_acc(m, c) for c in conds}
        L.append(f"| {m} | " + " | ".join(f"{d:+.2f}" for d in drops)
                 + f" | **{np.mean(core):+.2f}** | **{np.mean(lowd):+.2f}** |")
    with open(os.path.join(out_dir, f"{tag}_drop_{ds}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    detail = {}
    if tag == "e1":
        with open(os.path.join(out_dir, f"e1_retention_{ds}.csv"), "w", encoding="utf-8") as f:
            f.write("method," + ",".join(conds[1:]) + "\n")
            for m in METHOD_ORDER:
                cl = mm_acc(m, "clean")
                f.write(m + "," + ",".join(f"{mm_acc(m, c) / cl:.4f}" for c in conds[1:]) + "\n")
        with open(os.path.join(out_dir, f"e1_bytes_{ds}.csv"), "w", encoding="utf-8") as f:
            f.write("cond,mean_kb,median_kb,p95_kb,orig_mean_kb,bpp_mean\n")
            for c in conds:
                b, wh = npzs[c]["bytes"], npzs[c]["wh"]
                bpp = float(np.mean(b * 8.0 / np.maximum(wh[:, 2] * wh[:, 3], 1)))
                f.write(f"{c},{b.mean() / 1024:.2f},{np.median(b) / 1024:.2f},"
                        f"{np.percentile(b, 95) / 1024:.2f},{npzs[c]['orig_bytes'].mean() / 1024:.2f},{bpp:.4f}\n")

        rng = np.random.default_rng(BOOT_SEED)
        rows = ["pair,cond,diff_mean_pp,ci95_lo,ci95_hi,n_pos_seeds"]
        md = ["# E1 逐图配对 bootstrap 95% CI (DuPo − 基线, pp) — " + ds, "",
              "| Pair | " + " | ".join(conds[1:]) + " |", "|---|" + "---|" * (len(conds) - 1) + "|"]
        for base in ("DDO", "DuPo-V", "DuPo-L", "CE-Only", "DDO-L2"):
            cells = []
            for c in conds[1:]:
                mean, lo, hi, npos, per_seed = paired_bootstrap(npzs[c], runs_m["DuPo"], runs_m[base], rng)
                rows.append(f"DuPo-{base},{c},{mean:.3f},{lo:.3f},{hi:.3f},{npos}/3")
                cells.append(f"{mean:+.2f} [{lo:+.2f},{hi:+.2f}] ({npos}/3)")
                detail[f"DuPo-{base}/{c}"] = {"mean": mean, "lo": lo, "hi": hi,
                                              "n_pos": npos, "per_seed": per_seed}
            md.append(f"| DuPo − {base} | " + " | ".join(cells) + " |")
        with open(os.path.join(out_dir, f"e1_paired_{ds}.csv"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")
        with open(os.path.join(out_dir, f"e1_bootstrap_{ds}.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")
    else:
        rows = ["cond,n_downsampled,frac,orig_min_side_mean,final_min_side_mean"]
        for c in conds[1:]:
            z = npzs[c]
            down = z["down"]
            mins = np.minimum(z["wh"][:, 0], z["wh"][:, 1])
            fmins = np.minimum(z["wh"][:, 2], z["wh"][:, 3])
            rows.append(f"{c},{int(down.sum())},{down.mean():.3f},{mins.mean():.1f},{fmins.mean():.1f}")
        with open(os.path.join(out_dir, f"e2_downsample_{ds}.csv"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")

    os.makedirs(os.path.join(OUT_DIR, "tables"), exist_ok=True)
    summary = {"dataset": ds, "tag": tag, "conds": conds,
               "acc": {m: {c: mm_acc(m, c) for c in conds} for m in METHOD_ORDER},
               "acc_per_seed": {m: {c: [run_acc[c][r] for r in runs_m[m]] for c in conds}
                                for m in METHOD_ORDER},
               "drops": drops_tbl,
               "bytes": {c: {"mean_kb": float(npzs[c]["bytes"].mean() / 1024),
                             "median_kb": float(np.median(npzs[c]["bytes"]) / 1024),
                             "p95_kb": float(np.percentile(npzs[c]["bytes"], 95) / 1024)}
                         for c in conds},
               "paired": detail, "strengths": ej["heads"], "avg": avg_tbl, "low_avg": low_tbl}
    with open(os.path.join(OUT_DIR, "tables", f"{ds}_{tag}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"[tables] {ds} {tag}: -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--dense", action="store_true",
                    help="额外产出 tables/{ds}_e1dense_summary.json (clean+密集质量轴+联合配置, 供 E4b/E5)")
    a = ap.parse_args()
    e1_conds = ["clean"] + [f"q{q}" for q in JPEG_QUALITIES]
    e2_conds = ["clean"] + [f"r{s}" for s in RES_SHORTS]
    for ds in a.datasets:
        if not os.path.exists(os.path.join(COND_DIR, f"{ds}_eval.json")):
            print(f"[skip] {ds}_eval.json 不存在")
            continue
        write_tables(ds, e1_conds, {"q40", "q30", "q20", "q10"},
                     os.path.join(OUT_DIR, "E1_jpeg"), "e1")
        write_tables(ds, e2_conds, {"r128", "r96", "r64", "r48"},
                     os.path.join(OUT_DIR, "E2_resolution"), "e2")
        if a.dense:
            from nossdav_common import dense_jpeg_names, joint_names  # noqa: PLC0415
            dense_conds = ["clean"] + dense_jpeg_names() + joint_names()
            write_tables(ds, dense_conds, set(), os.path.join(OUT_DIR, "tables"), "e1dense")
    return 0


if __name__ == "__main__":
    sys.exit(main())
