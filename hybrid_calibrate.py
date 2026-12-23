# -*- coding: utf-8 -*-
"""混合椭球 (hybrid, η=0.5) 的强度标定 (2026-12-03)。

前置: 仓库已应用 vis_full 与 hybrid 两个椭球补丁 (ld_training.py / args.py / main.py)。
方程与 stage1c_calibration_any.py 相同: lam_pen(hybrid) = 2 P* / r_max_sq_mean_tc(hybrid);
P* 取本数据集已有标定文件的 p_star。复现检查: 同一流程重算 lang_full 的 lam_pen, 必须与
已有标定一致 (相对误差 < 1e-4), 否则 all_checks_passed = false、退出码 1。

用法: python hybrid_calibrate.py --dataset {CUB,PACS,LADV,AWA2,LADA}
产物: experiment_results/Hybrid-ISDA/calibration_{dataset}.json
"""
import hashlib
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

from language_ellipsoid import domain_directions, second_moments  # noqa: E402
from ld_dro import effective_response  # noqa: E402
from ld_training import build_ld_generator  # noqa: E402
from run_status import git_info  # noqa: E402
from stage1c_calibration_any import r_max_stats  # noqa: E402
from stage1c_radius_diagnose import build_session  # noqa: E402
from viscov_ellipsoid import visual_second_moment  # noqa: E402

OUT_DIR = os.path.join("experiment_results", "Hybrid-ISDA")
BASE_RUN = os.path.join("logs", "results", "CUB_p1_dose_a1_seed1.json")
SEEDS = (1, 2, 3)
DATASETS = ("CUB", "PACS", "LADV", "AWA2", "LADA")
TOL_REL = 1e-4


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def ref_calib_path(ds):
    if ds == "CUB":
        return os.path.join("experiment_results", "Stage1C-Radius", "stage1c_calibration_traincore.json")
    return os.path.join("experiment_results", "Stage1C-Radius", f"stage1c_calibration_{ds}.json")


def main():
    assert "--dataset" in sys.argv, "用法: python hybrid_calibrate.py --dataset {CUB,PACS,LADV,AWA2,LADA} [--eta 0.25]"
    ds = sys.argv[sys.argv.index("--dataset") + 1]
    assert ds in DATASETS, f"数据集只能是 {DATASETS}, 得到 {ds}"
    # Ch3-Supplement β 消融: --eta 覆盖混合比例 (默认 0.5 = 历史 hybrid, 输出文件名带 β 后缀, 不覆盖旧标定)
    eta = float(sys.argv[sys.argv.index("--eta") + 1]) if "--eta" in sys.argv else 0.5
    suffix = "" if abs(eta - 0.5) < 1e-12 else f"_beta{str(eta).replace('.', '')}"
    cache = os.path.join("cache", f"{ds}_train_aug.pt")
    assert os.path.exists(cache), f"缺少 {cache}"
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD ") + name + ("  [%s]" % detail if detail else ""), flush=True)

    with open(ref_calib_path(ds), encoding="utf-8") as f:
        ref = json.load(f)
    p_star = float(ref["p_star"])
    lam_lang_ref = float(ref["calibration"]["lang_full"]["lam_pen"])
    with open(BASE_RUN, encoding="utf-8") as f:
        cfg0 = json.load(f)["run_config"]

    sess = {}
    for s in SEEDS:
        c = dict(cfg0)
        c.update(dataset=ds, train_subset_cache=cache, source_val_cache=cache,
                 run_tag=f"calibhy_{ds.lower()}_seed{s}", seed=s)
        sess[s] = build_session(c, s)
    E = sess[SEEDS[0]].model.concept_embeddings.detach().double().cpu()
    tds = sess[SEEDS[0]].train_loader.dataset
    n_train = int(sess[SEEDS[0]].train_subset_info["n_train"])
    G_vis, vis_info = visual_second_moment(tds.feats, tds.labels, E)
    G_lang = second_moments(domain_directions(sess[SEEDS[0]].train_dataset.domain_diffs.double().cpu(), E))[0]
    print(f"[{ds}] n_train={n_train} | 视觉协方差: 有效秩={vis_info['effective_rank']:.2f}", flush=True)

    L, meta = {}, {}
    for s in SEEDS:
        L[s, "hybrid"], meta[s, "hybrid"] = build_ld_generator(G_lang, "hybrid", s, G_vis=G_vis, eta=eta)
        L[s, "lang_full"], meta[s, "lang_full"] = build_ld_generator(G_lang, "lang_full", s)

    r_sq = {"hybrid": [], "lang_full": []}
    for s in SEEDS:
        x, y = sess[s]._diag_batch()
        with torch.no_grad():
            A = effective_response(sess[s].model.classifier)[0]
            for e in r_sq:
                _, rs = r_max_stats(A @ L[s, e].float().to(device), y)
                r_sq[e].append(rs)
    r_sq = {e: float(np.mean(v)) for e, v in r_sq.items()}
    lam_hyb = 2 * p_star / r_sq["hybrid"]
    lam_lang = 2 * p_star / r_sq["lang_full"]
    rel_lang = abs(lam_lang - lam_lang_ref) / lam_lang_ref

    check("训练子集样本数与划分记录一致", int(tds.labels.numel()) == n_train, f"{int(tds.labels.numel())} / {n_train}")
    # LADA 适配 (2026-12-16): 语言二阶矩在 LADA 上秩亏 2 维 (rank 238/240, 204 描述符
    # 在 240 维概念空间的方向矩阵固有性质), hybrid 宽度 = 2×实际保留秩而非 2×(K−1)。
    # 期望宽度从拟合产物的 components (lang_rank_kept + vis_rank_kept) 现算。
    _comp = meta[1, "hybrid"].get("components")
    _expect_r = (sum(_comp.values()) if _comp
                 else 2 * (int(E.size(0)) - 1))
    check("混合生成元宽度 = lang 秩 + vis 秩",
          int(meta[1, "hybrid"]["r"]) == _expect_r,
          f"r={int(meta[1, 'hybrid']['r'])}, 期望 {_expect_r}")
    check("混合生成元对三个种子一致", all(
        torch.equal(L[SEEDS[0], "hybrid"], L[s, "hybrid"]) for s in SEEDS))
    check("lam_pen(hybrid) 为正且有限", np.isfinite(lam_hyb) and lam_hyb > 0, f"{lam_hyb!r}")
    check("复现: lang_full 的 lam_pen 与已有标定一致 (相对误差 < 1e-4)", rel_lang < TOL_REL,
          f"重算 {lam_lang!r} / 已有 {lam_lang_ref!r} / 相对误差 {rel_lang:.2e}")
    print(f"  λ_pen(hybrid) = {lam_hyb!r}; P* = {p_star!r}", flush=True)

    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(), "device": device, "dataset": ds,
           "eta": eta,
           "note": f"混合椭球 (hybrid, β语言={eta:g}) 的强度标定; 方程同 stage1c_calibration_any.py; P* 取自已有标定",
           "ref_calibration": {"path": ref_calib_path(ds), "sha256": sha256_file(ref_calib_path(ds)),
                               "p_star": p_star, "lam_pen_lang_full": lam_lang_ref},
           "base_run_config": BASE_RUN, "split_cache": cache, "split_cache_sha256": sha256_file(cache),
           "K": int(E.size(0)), "n_train": n_train, "visual_cov": vis_info,
           "r_max_sq_mean_tc": r_sq, "lam_pen_hybrid": lam_hyb, "lam_pen_lang_full_recomputed": lam_lang,
           "arms": {"isda_hybrid": {"anchor": lam_hyb, "scan": {f"{m:g}": lam_hyb * m for m in
                    (0.5, 1.0, 2.0, 4.0, 8.0)}, "equation": "lam_pen (混合椭球, train_core 固定批次)"}},
           "generator_sha256": {f"{s}|{e}": meta[s, e]["sha256"] for s in SEEDS for e in ("hybrid", "lang_full")},
           "reproduce_rel_err_lang_full": rel_lang, "all_checks_passed": ok,
           "elapsed_seconds": round(time.time() - t0, 1)}
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"calibration_{ds}{suffix}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"[saved] {path}  ({out['elapsed_seconds']}s)")
    print("CALIBRATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
