# -*- coding: utf-8 -*-
"""视觉协方差对照 (VisCov-ISDA) 的强度标定 (2026-12-02)。

方程与 stage1c_calibration_any.py 相同:  lam_pen(e) = 2 · P* / r_max_sq_mean_tc(e)
  P*                    取本数据集已有标定文件的 p_star (不重算, 不覆盖已有标定文件)
  r_max_sq_mean_tc(e)   在同一固定批次 (train_core 前 batch_size 个样本)、同一初始化分类头 (seed 1/2/3) 上,
                        对椭球 e 的最大类别对半径平方取均值

复现检查: 用同一流程重算 lang_full 的 lam_pen, 必须与已有标定文件中的值一致 (相对误差 < 1e-4)。
不一致说明本脚本的会话或批次与原标定不同 —— 此时 all_checks_passed = false、退出码为 1。
遇到这种情况应停下来排查, 不要放宽阈值。

用法: python viscov_calibrate.py --dataset {CUB,PACS,LADV,AWA2,LADA}
产物: experiment_results/VisCov-ISDA/calibration_{dataset}.json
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

OUT_DIR = os.path.join("experiment_results", "VisCov-ISDA")
BASE_RUN = os.path.join("logs", "results", "CUB_p1_dose_a1_seed1.json")     # 与 stage1c_calibration_any.py 相同的基础配置
SEEDS = (1, 2, 3)
MULTS = (0.5, 1.0, 2.0, 4.0, 8.0)
DATASETS = ("CUB", "PACS", "LADV", "AWA2", "LADA")
TOL_REL = 1e-4


def ref_calib_path(ds):
    if ds == "CUB":
        return os.path.join("experiment_results", "Stage1C-Radius", "stage1c_calibration_traincore.json")
    return os.path.join("experiment_results", "Stage1C-Radius", f"stage1c_calibration_{ds}.json")


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    assert "--dataset" in sys.argv, "用法: python viscov_calibrate.py --dataset {CUB,PACS,LADV,AWA2,LADA}"
    ds = sys.argv[sys.argv.index("--dataset") + 1]
    assert ds in DATASETS, f"数据集只能是 {DATASETS}, 得到 {ds}"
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
                 run_tag=f"calibvis_{ds.lower()}_seed{s}", seed=s)
        sess[s] = build_session(c, s)
    E = sess[SEEDS[0]].model.concept_embeddings.detach().double().cpu()
    tds = sess[SEEDS[0]].train_loader.dataset
    n_train = int(sess[SEEDS[0]].train_subset_info["n_train"])
    check("训练子集的样本数与划分记录一致", int(tds.labels.numel()) == n_train, f"{int(tds.labels.numel())} / {n_train}")
    G_vis, vis_info = visual_second_moment(tds.feats, tds.labels, E)
    G = second_moments(domain_directions(sess[SEEDS[0]].train_dataset.domain_diffs.double().cpu(), E))[0]
    print(f"[{ds}] K={int(E.size(0))} n_train={n_train} | 视觉协方差: tr={vis_info['tr']:.6g} 有效秩={vis_info['effective_rank']:.2f} "
          f"前8个特征值占比={vis_info['top8_energy']:.3f}", flush=True)

    L, meta = {}, {}
    for s in SEEDS:
        L[s, "vis_full"], meta[s, "vis_full"] = build_ld_generator(G_vis, "vis_full", s, G_vis=G_vis)
        L[s, "lang_full"], meta[s, "lang_full"] = build_ld_generator(G, "lang_full", s)

    r_sq = {"vis_full": [], "lang_full": []}
    for s in SEEDS:
        x, y = sess[s]._diag_batch()
        with torch.no_grad():
            A = effective_response(sess[s].model.classifier)[0]
            for e in r_sq:
                _, rs = r_max_stats(A @ L[s, e].float().to(device), y)
                r_sq[e].append(rs)
    r_sq = {e: float(np.mean(v)) for e, v in r_sq.items()}
    lam_vis = 2 * p_star / r_sq["vis_full"]
    lam_lang = 2 * p_star / r_sq["lang_full"]
    rel_lang = abs(lam_lang - lam_lang_ref) / lam_lang_ref

    S_lang, S_vis = G / torch.trace(G), G_vis / torch.trace(G_vis)
    Vl, Vv = torch.linalg.eigh(S_lang)[1].flip(1)[:, :8], torch.linalg.eigh(S_vis)[1].flip(1)[:, :8]
    overlap = {"tr_lang_lang": float((S_lang * S_lang).sum()), "tr_vis_vis": float((S_vis * S_vis).sum()),
               "tr_lang_vis": float((S_lang * S_vis).sum()),
               "top8_principal_cosines": [round(float(v), 4) for v in torch.linalg.svdvals(Vl.T @ Vv)]}

    check("G_vis 位于零均值超平面 (行和为 0)", float(G_vis.sum(1).abs().max()) < 1e-12)
    check("视觉协方差椭球的生成元对三个种子一致 (不依赖种子)", all(
        torch.equal(L[SEEDS[0], "vis_full"], L[s, "vis_full"]) for s in SEEDS))
    check("lam_pen(vis_full) 为正且有限", np.isfinite(lam_vis) and lam_vis > 0, f"{lam_vis!r}")
    check("复现: lang_full 的 lam_pen 与已有标定一致 (相对误差 < 1e-4)", rel_lang < TOL_REL,
          f"重算 {lam_lang!r} / 已有 {lam_lang_ref!r} / 相对误差 {rel_lang:.2e}")
    print(f"  λ_pen(vis_full) = {lam_vis!r}; P* = {p_star!r}", flush=True)

    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(), "device": device, "dataset": ds,
           "note": "VisCov-ISDA 对照的强度标定 (lam_pen 方程同 stage1c_calibration_any.py; P* 取自本数据集已有标定)",
           "ref_calibration": {"path": ref_calib_path(ds), "sha256": sha256_file(ref_calib_path(ds)),
                               "p_star": p_star, "lam_pen_lang_full": lam_lang_ref},
           "base_run_config": BASE_RUN, "split_cache": cache, "split_cache_sha256": sha256_file(cache),
           "K": int(E.size(0)), "n_train": n_train, "visual_cov": vis_info, "overlap_lang_vs_vis": overlap,
           "r_max_sq_mean_tc": r_sq, "lam_pen_vis_full": lam_vis, "lam_pen_lang_full_recomputed": lam_lang,
           "arms": {"isda_vis": {"anchor": lam_vis, "scan": {f"{m:g}": lam_vis * m for m in MULTS},
                                 "equation": "lam_pen (视觉协方差椭球, train_core 固定批次)"}},
           "mults": list(MULTS),
           "ell_sha256": {f"{s}|{e}": meta[s, e]["sha256"] for s in SEEDS for e in ("vis_full", "lang_full")},
           "reproduce_rel_err_lang_full": rel_lang, "all_checks_passed": ok,
           "elapsed_seconds": round(time.time() - t0, 1)}
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"calibration_{ds}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
    print(f"[saved] {path}  ({out['elapsed_seconds']}s)")
    print("CALIBRATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
