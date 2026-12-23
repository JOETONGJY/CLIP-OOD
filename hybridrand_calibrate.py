# -*- coding: utf-8 -*-
"""混合椭球的随机语言对照 (hybrid_rand, η=0.5) 的强度标定 (2026-12-03)。

对照设计: Σ_ctrl = η·Σ_rand + (1−η)·Σ_vis, 其中 Σ_rand 与语言椭球 Σ_lang 同谱 (同特征值、随机正交基,
种子候选规则与 rand_full 相同), Σ_vis 与 hybrid 实验用的是同一个视觉协方差。若 hybrid (真实语言分量)
相对 hybrid_rand (随机语言分量) 有稳定优势, 则混合椭球相对视觉协方差的增益有一部分来自语言的方向信息,
而不是单纯的"低秩谱混合"。

方程与 hybrid_calibrate.py 相同: lam_pen(hybrid_rand) = 2 P* / r_max_sq_mean_tc(hybrid_rand);
P* 取本数据集已有标定文件的 p_star。复现检查: 同一流程重算 lang_full 的 lam_pen, 必须与已有标定一致
(相对误差 < 1e-4)。同谱检查: Σ_rand 与 Σ_lang 的特征值逐个一致 (容差 1e-9 相对)。

用法: python hybridrand_calibrate.py --dataset {CUB,PACS,LADV,AWA2,LADA}
产物: experiment_results/HybridRand-ISDA/calibration_{dataset}.json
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

from language_ellipsoid import domain_directions, second_moments, build_ellipsoids  # noqa: E402
from ld_dro import effective_response  # noqa: E402
from ld_training import build_ld_generator  # noqa: E402
from run_status import git_info  # noqa: E402
from stage1c_calibration_any import r_max_stats  # noqa: E402
from stage1c_radius_diagnose import build_session  # noqa: E402
from viscov_ellipsoid import visual_second_moment  # noqa: E402

OUT_DIR = os.path.join("experiment_results", "HybridRand-ISDA")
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
    assert "--dataset" in sys.argv, "用法: python hybridrand_calibrate.py --dataset {CUB,PACS,LADV,AWA2,LADA}"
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
                 run_tag=f"calibhr_{ds.lower()}_seed{s}", seed=s)
        sess[s] = build_session(c, s)
    E = sess[SEEDS[0]].model.concept_embeddings.detach().double().cpu()
    tds = sess[SEEDS[0]].train_loader.dataset
    n_train = int(sess[SEEDS[0]].train_subset_info["n_train"])
    G_vis, vis_info = visual_second_moment(tds.feats, tds.labels, E)
    G_lang = second_moments(domain_directions(sess[SEEDS[0]].train_dataset.domain_diffs.double().cpu(), E))[0]
    print(f"[{ds}] n_train={n_train} | 视觉协方差: 有效秩={vis_info['effective_rank']:.2f}", flush=True)

    K = int(E.size(0))
    L, meta = {}, {}
    for s in SEEDS:
        L[s, "hr"], meta[s, "hr"] = build_ld_generator(G_lang, "hybrid_rand", s, G_vis=G_vis)
        L[s, "lang_full"], meta[s, "lang_full"] = build_ld_generator(G_lang, "lang_full", s)

    # 同谱检查: 用 seed 1 实际选中的候选重建随机分量, 特征值必须与语言分量逐个一致
    built_check = build_ellipsoids(G_lang, r=K - 1, seed=meta[SEEDS[0], "hr"]["ell_seed_used"], with_flat=False)
    S_rand = built_check["random"].double() @ built_check["random"].double().T
    S_lang = built_check["language"].double() @ built_check["language"].double().T
    ev_rand = torch.linalg.eigvalsh(S_rand)
    ev_lang = torch.linalg.eigvalsh(S_lang)
    spec_rel = float((ev_rand - ev_lang).abs().max() / ev_lang.abs().max())

    # 随机基的生成元逐种子不同 (与 hybrid 的确定性生成元相反), 这是预期行为, 记录而非断言
    distinct = all(not torch.equal(L[a, "hr"], L[b, "hr"]) for a in SEEDS for b in SEEDS if a < b)

    r_sq = {"hr": [], "lang_full": []}
    for s in SEEDS:
        x, y = sess[s]._diag_batch()
        with torch.no_grad():
            A = effective_response(sess[s].model.classifier)[0]
            for e in r_sq:
                _, rs = r_max_stats(A @ L[s, e].float().to(device), y)
                r_sq[e].append(rs)
    r_sq = {e: float(np.mean(v)) for e, v in r_sq.items()}
    lam_hr = 2 * p_star / r_sq["hr"]
    lam_lang = 2 * p_star / r_sq["lang_full"]
    rel_lang = abs(lam_lang - lam_lang_ref) / lam_lang_ref

    check("训练子集样本数与划分记录一致", int(tds.labels.numel()) == n_train, f"{int(tds.labels.numel())} / {n_train}")
    # LADA 适配 (2026-12-23): 语言/视觉二阶矩在 LADA 上秩亏 (204 描述符 in 240 维), 期望宽度
    # 从生成元 meta 的 components (rand_rank_kept + vis_rank_kept) 现算, 不再硬编码 2×(K−1)。
    _comp = meta[SEEDS[0], "hr"].get("components")
    _expect_r = (sum(_comp.values()) if _comp else 2 * (K - 1))
    check("对照生成元宽度 = rand 秩 + vis 秩 (秩亏数据集从 components 现算)",
          all(int(meta[s, "hr"]["r"]) == _expect_r for s in SEEDS),
          f"{[int(meta[s, 'hr']['r']) for s in SEEDS]} / 期望 {_expect_r}")
    check("对照生成元逐种子互不相同 (随机基的预期行为)", distinct)
    check("对照生成元迹为 1 且在超平面内 (逐种子)", all(
        abs(float((L[s, 'hr'].double() @ L[s, 'hr'].double().T).trace()) - 1.0) < 1e-6
        and float(L[s, "hr"].mean(0).abs().max()) < 1e-6 for s in SEEDS))
    check("同谱: Σ_rand 与 Σ_lang 的特征值逐个一致 (相对误差 < 1e-9)", spec_rel < 1e-9, f"{spec_rel:.2e}")
    check("lam_pen(hybrid_rand) 为正且有限", np.isfinite(lam_hr) and lam_hr > 0, f"{lam_hr!r}")
    check("复现: lang_full 的 lam_pen 与已有标定一致 (相对误差 < 1e-4)", rel_lang < TOL_REL,
          f"重算 {lam_lang!r} / 已有 {lam_lang_ref!r} / 相对误差 {rel_lang:.2e}")
    print(f"  λ_pen(hybrid_rand) = {lam_hr!r}; P* = {p_star!r}", flush=True)

    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(), "device": device, "dataset": ds,
           "note": "混合椭球的随机语言对照 (hybrid_rand, η=0.5) 的强度标定; Σ_rand 与 Σ_lang 同谱, "
                   "种子候选规则与 rand_full 相同; 方程同 stage1c_calibration_any.py; P* 取自已有标定",
           "ref_calibration": {"path": ref_calib_path(ds), "sha256": sha256_file(ref_calib_path(ds)),
                               "p_star": p_star, "lam_pen_lang_full": lam_lang_ref},
           "base_run_config": BASE_RUN, "split_cache": cache, "split_cache_sha256": sha256_file(cache),
           "K": K, "n_train": n_train, "visual_cov": vis_info,
           "r_max_sq_mean_tc": r_sq, "lam_pen_hybrid_rand": lam_hr, "lam_pen_lang_full_recomputed": lam_lang,
           "generator_spectra_equal_rel_err": spec_rel, "generators_distinct_across_seeds": bool(distinct),
           "arms": {"isda_hybrid_rand": {"anchor": lam_hr, "scan": {f"{m:g}": lam_hr * m for m in
                     (0.5, 1.0, 2.0, 4.0, 8.0)}, "equation": "lam_pen (hybrid_rand, train_core 固定批次)"}},
           "generator_sha256": {f"{s}|{e}": meta[s, e]["sha256"] for s in SEEDS for e in ("hr", "lang_full")},
           "ell_seed_used": {str(s): int(meta[s, "hr"]["ell_seed_used"]) for s in SEEDS},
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
