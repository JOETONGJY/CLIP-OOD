# -*- coding: utf-8 -*-
"""第三章 · 语言椭球与视觉协方差的谱与子空间分析 (补充实验计划 §5 P1 "五集几何分析"; 零训练, 只读缓存)。

对五个数据集, 在同一个概念空间 (K 维, 零均值超平面) 上分析训练时实际使用的两个二阶矩矩阵:
  Σ_lang = Uᵀ U / n, U = LN0(E·d)    语言: 目标风格描述方向 (language_ellipsoid.second_moments)
  Σ_vis  = Σ_c (n_c/N)·S_c, 投影到零均值超平面   视觉: train_core 的类内协方差 (viscov_ellipsoid.visual_second_moment)
指标 (谱按迹归一化 p = λ / tr):
  参与比 PR = 1 / Σp²;   最大特征值占迹比例 = p₁;   有效秩 = exp(H(p));   前 k 方向能量 = Σ_{i≤k} pᵢ
  首主轴绝对余弦 = |⟨v₁(Σ_lang), v₁(Σ_vis)⟩|
  覆盖率 cov_k(A→B) = tr(V_k(B)ᵀ Σ_A V_k(B)) / tr(Σ_A): B 的前 k 个主轴张成的子空间承载的 A 的迹比例
  随机基线 (超平面维数 d = K−1): 两个随机单位向量夹角余弦的均方根 = 1/√d; 随机 k 维子空间的覆盖率期望 = k/d

逐位回归: 本脚本重算的 E / Σ_lang / Σ_vis / 混合生成元 (β=0.5, seed 1) 的 sha256 必须与训练时落在
logs/results/{ds}_hybrid_isda_x1_seed1.json 的 ld_config 里的值逐位相同, 否则报错退出、不写任何产物。

用法: PYTHONIOENCODING=utf-8 python ch3_spectrum_analysis.py [--selftest]
      不要加 -X utf8 / PYTHONUTF8=1: 训练进程按系统默认编码读概念文件, UTF-8 模式下重算的 AWA2 概念嵌入
      与训练记录不逐位一致 (main() 内有护栏, 命中即拒绝运行)
产物: experiment_results/Ch3-Supplement/spectrum_analysis.{json,md};
      cache/ch3_spectrum_matrices.pt (两个矩阵的原件, 供独立复算; cache/ 不入库)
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

import torch  # noqa: E402

from language_ellipsoid import domain_directions, second_moments  # noqa: E402
from ld_training import build_ld_generator  # noqa: E402
from run_status import git_info  # noqa: E402
from stage1c_calibration_any import BASE_RUN  # noqa: E402
from stage1c_radius_diagnose import build_session  # noqa: E402
from viscov_ellipsoid import visual_second_moment  # noqa: E402

DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA"]
KS = (1, 2, 4, 8, 16, 32)
REF_TAG = "hybrid_isda_x1"                # seed 1 的 hybrid run: ld_config 记录了训练时的四个 sha256
OUT_DIR = os.path.join("experiment_results", "Ch3-Supplement")
MATRIX_FILE = os.path.join("cache", "ch3_spectrum_matrices.pt")

DEFINITIONS = {
    "participation_ratio": "1 / Σp², p = λ / tr(λ 为该矩阵在零均值超平面内的特征值)",
    "lambda_max_over_trace": "p₁ (最大特征值占迹的比例)",
    "effective_rank_entropy": "exp(H(p)), p = λ / tr",
    "topk_energy": "前 k 个主轴承载的本矩阵迹比例 Σ_{i≤k} pᵢ",
    "top_gap_rel": "(λ₁−λ₂)/λ₁; 接近 0 表示最大特征值简并, 此时首主轴不唯一、首主轴余弦不稳定",
    "first_axis_abs_cos": "|⟨v₁(Σ_lang), v₁(Σ_vis)⟩|; 随机基线 = 均方根 1/√(K−1)",
    "vis_topk_covers_lang_trace": "tr(V_k(Σ_vis)ᵀ Σ_lang V_k(Σ_vis)) / tr(Σ_lang); 随机子空间基线 = k/(K−1)",
    "lang_topk_covers_vis_trace": "tr(V_k(Σ_lang)ᵀ Σ_vis V_k(Σ_lang)) / tr(Σ_vis); 随机子空间基线 = k/(K−1)",
    "class_aggregation": "Σ_vis 沿用训练时的类内协方差聚合 (权重 n_c/N, 类内无偏); Σ_lang 为描述方向的非中心化二阶矩",
}


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def spectrum(G):
    """迹归一化谱统计。返回 (dict, V), V 的列按特征值降序。"""
    ev, V = torch.linalg.eigh(G.double().cpu())
    ev, V = ev.flip(0), V.flip(1)
    pos = ev.clamp_min(0)
    tr = float(pos.sum())
    p = pos / tr
    out = {"trace": tr,
           "participation_ratio": float(1.0 / (p * p).sum()),
           "lambda_max_over_trace": float(p[0]),
           "effective_rank_entropy": float(torch.exp(-(p * (p + 1e-300).log()).sum())),
           "numerical_rank": int((ev > float(ev.max()) * 1e-12).sum()),
           "top_gap_rel": float((pos[0] - pos[1]) / pos[0]) if float(pos[0]) > 0 else None,
           "eigvals": [float(x) for x in ev]}
    for k in KS:
        out[f"top{k}_energy"] = float(p[:k].sum())
    return out, V


def coverage(G_a, V_b, tr_a, kmax):
    """B 的前 kmax 个主轴各自承载的 A 的迹比例 (逐方向; 累计即前 k 方向覆盖率)。"""
    proj = (G_a @ V_b[:, :kmax]) * V_b[:, :kmax]
    return [float(x) / tr_a for x in proj.sum(0)]


def analyse(G_lang, G_vis):
    d = G_lang.size(0) - 1
    lang, V_lang = spectrum(G_lang)
    vis, V_vis = spectrum(G_vis)
    kmax = min(max(KS), d)
    c_lv = coverage(G_lang, V_vis, lang["trace"], kmax)
    c_vl = coverage(G_vis, V_lang, vis["trace"], kmax)
    out = {"K": int(G_lang.size(0)), "hyperplane_dim": d,
           "lang": {k: v for k, v in lang.items() if k != "eigvals"},
           "vis": {k: v for k, v in vis.items() if k != "eigvals"},
           "first_axis_abs_cos": float(abs(V_lang[:, 0] @ V_vis[:, 0])),
           "random_baseline_abs_cos_rms": float(d) ** -0.5,
           "vis_axes_lang_trace_per_axis": c_lv,
           "lang_axes_vis_trace_per_axis": c_vl,
           "eigvals_lang": lang["eigvals"], "eigvals_vis": vis["eigvals"]}
    for k in KS:
        if k <= kmax:
            out[f"vis_top{k}_covers_lang_trace"] = float(sum(c_lv[:k]))
            out[f"lang_top{k}_covers_vis_trace"] = float(sum(c_vl[:k]))
            out[f"random_subspace_baseline_{k}"] = k / d
    return out


def self_test():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD  ") + name + ("  [%s]" % detail if detail else ""))

    K = 40
    d = K - 1
    H = torch.eye(K, dtype=torch.float64) - torch.ones(K, K, dtype=torch.float64) / K
    out = analyse(H, H)
    check("各向同性: PR = K−1, λmax/tr = 1/(K−1)",
          abs(out["lang"]["participation_ratio"] - d) < 1e-6 and abs(out["lang"]["lambda_max_over_trace"] - 1 / d) < 1e-12)
    check("各向同性: 同矩阵首主轴余弦 = 1, 前 8 方向覆盖率 = 8/(K−1)",
          abs(out["first_axis_abs_cos"] - 1) < 1e-6
          and abs(out["vis_top8_covers_lang_trace"] - 8 / d) < 1e-6)
    # 非简并构造: 超平面的两组已知正交基 Q (视觉) 与 P (语言), 特征值严格递减 → 前 k 主轴恰为基的前 k 列,
    # 全部指标有精确闭式
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(H @ torch.randn(K, d, dtype=torch.float64))
    P, _ = torch.linalg.qr(H @ torch.randn(K, d, dtype=torch.float64))
    eps = torch.tensor([1.0 / (i + 1) for i in range(d)], dtype=torch.float64)
    delta = torch.tensor([2.0 / (i + 2) for i in range(d)], dtype=torch.float64)
    out = analyse((P * delta) @ P.T, (Q * eps) @ Q.T)
    pe, pd = eps / eps.sum(), delta / delta.sum()
    check("已知谱: PR / λmax 占迹 / 有效秩 / 数值秩 (视觉与语言)",
          abs(out["vis"]["participation_ratio"] - 1.0 / (pe * pe).sum()) < 1e-9
          and abs(out["lang"]["participation_ratio"] - 1.0 / (pd * pd).sum()) < 1e-9
          and abs(out["vis"]["lambda_max_over_trace"] - float(pe[0])) < 1e-12
          and abs(out["lang"]["lambda_max_over_trace"] - float(pd[0])) < 1e-12
          and abs(out["vis"]["effective_rank_entropy"] - float(torch.exp(-(pe * pe.log()).sum()))) < 1e-9
          and out["vis"]["numerical_rank"] == d and out["lang"]["numerical_rank"] == d
          and abs(out["vis"]["top_gap_rel"] - float((eps[0] - eps[1]) / eps[0])) < 1e-12
          and abs(out["lang"]["top_gap_rel"] - float((delta[0] - delta[1]) / delta[0])) < 1e-12)
    cross = P.T @ Q                                  # cross[j, i] = ⟨p_j, u_i⟩ (j 语言基下标, i 视觉基下标)
    check("首主轴余弦 = |⟨p₁, u₁⟩|", abs(out["first_axis_abs_cos"] - abs(float(cross[0, 0]))) < 1e-9)
    check("覆盖率闭式 (除以被覆盖矩阵的迹): 视觉前 k 主轴 Σ_i<k Σ_j δ_j⟨p_j,u_i⟩² / Σδ ; 语言前 k 主轴 Σ_j<k Σ_i ε_i⟨p_j,u_i⟩² / Σε",
          all(abs(out[f"vis_top{k}_covers_lang_trace"]
                  - float((cross[:, :k] ** 2 * delta[:, None]).sum()) / float(delta.sum())) < 1e-9
              and abs(out[f"lang_top{k}_covers_vis_trace"]
                      - float((cross[:k, :] ** 2 * eps[None, :]).sum()) / float(eps.sum())) < 1e-9
              for k in KS))
    check("覆盖率 ∈ [0, 1] 且随 k 单调不减",
          all(0 <= out[f"vis_top{k}_covers_lang_trace"] <= 1 + 1e-12 for k in KS)
          and all(out[f"vis_top{a}_covers_lang_trace"] <= out[f"vis_top{b}_covers_lang_trace"] + 1e-12
                  for a, b in ((1, 2), (2, 4), (4, 8), (8, 16), (16, 32))))
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    if "--selftest" in sys.argv[1:]:
        return self_test()
    if sys.flags.utf8_mode == 1:
        # 训练进程按系统默认编码读概念文件 (data/AWA2/awa2_data.py 的 open() 未指定编码); AWA2 概念表含一条
        # 非 ASCII 概念 (第 72 行 "an animal has ciudad ju��rez", 两个 U+FFFD), UTF-8 模式下它被解成 "ju��rez",
        # 本机默认 cp936 下被解成 "ju锟斤拷rez" —— 概念嵌入矩阵因此不与训练记录逐位一致 (2026-12-23 实测)。
        raise SystemExit("请勿以 -X utf8 / PYTHONUTF8=1 运行: 会改变概念文件的解码, 重算的 AWA2 概念嵌入与训练记录不一致。\n"
                         "请与训练进程相同: 不加 -X utf8 (stdio 编码用 PYTHONIOENCODING=utf-8 即可)。")
    t0 = time.time()
    with open(BASE_RUN, encoding="utf-8") as f:
        cfg0 = json.load(f)["run_config"]
    if "--CLIP_type" not in sys.argv:       # 与训练命令行同一 CLIP 身份 → 命中同一份文本侧缓存
        sys.argv += ["--CLIP_type", str(cfg0["CLIP_type"])]
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
           "note": "五个数据集的语言二阶矩与视觉类内协方差 (与训练逐位相同, 见 integrity_sha256_vs_training) 的谱与子空间关系; "
                   "零训练, 只读 train_core 缓存; 不涉及目标域",
           "definitions": DEFINITIONS, "reference_run_suffix": f"{REF_TAG}_seed1", "datasets": {}}
    mats, bad = {}, []
    for ds in DSS:
        cache = os.path.join("cache", f"{ds}_train_aug.pt")
        assert os.path.exists(cache), f"缺少 {cache}"
        c = dict(cfg0)
        c.update(dataset=ds, train_subset_cache=cache, source_val_cache=cache,
                 run_tag=f"spec_{ds.lower()}_seed1", seed=1)
        sess = build_session(c, 1)
        E = sess.model.concept_embeddings.detach().double().cpu()
        tds = sess.train_loader.dataset
        G_vis, vis_info = visual_second_moment(tds.feats, tds.labels, E)
        G_lang = second_moments(domain_directions(sess.train_dataset.domain_diffs.double().cpu(), E))[0]
        _, gmeta = build_ld_generator(G_lang, "hybrid", 1, G_vis=G_vis)
        with open(f"logs/results/{ds}_{REF_TAG}_seed1.json", encoding="utf-8") as f:
            ref = json.load(f)["ld_config"]
        got = {"E": sha(E), "G_lang": sha(G_lang), "G_vis": vis_info["sha256"], "generator": gmeta["sha256"]}
        want = {"E": ref["E_sha256"], "G_lang": ref["G_sha256"],
                "G_vis": ref["G_vis_sha256"], "generator": ref["generator"]["sha256"]}
        integ = {k: bool(got[k] == want[k]) for k in want}
        if not all(integ.values()):
            bad.append((ds, integ))
        res = analyse(G_lang, G_vis)
        res.update({"n_train": int(tds.labels.numel()), "n_classes": int(vis_info["n_classes"]),
                    "integrity_sha256_vs_training": integ,
                    "reference_run": f"{ds}_{REF_TAG}_seed1"})
        out["datasets"][ds] = res
        mats[ds] = {"G_lang": G_lang, "G_vis": G_vis}
        print(f"[{ds}] K={res['K']} n={res['n_train']} | 语言 PR={res['lang']['participation_ratio']:.2f} "
              f"λmax/tr={res['lang']['lambda_max_over_trace']:.4f} | 视觉 PR={res['vis']['participation_ratio']:.2f} "
              f"λmax/tr={res['vis']['lambda_max_over_trace']:.4f} | 首主轴|cos|={res['first_axis_abs_cos']:.4f} "
              f"(基线 {res['random_baseline_abs_cos_rms']:.4f}) | 视觉前8覆盖语言迹="
              f"{res['vis_top8_covers_lang_trace']:.4f} (基线 {res['random_subspace_baseline_8']:.4f}) | 逐位一致={all(integ.values())}",
              flush=True)
        del sess
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if bad:
        for ds, integ in bad:
            print(f"[FAIL] {ds}: 重算矩阵与训练记录不一致 {integ}", flush=True)
        return 1

    L = ["# 语言椭球与视觉协方差: 谱与子空间分析 (五个数据集)", "",
         "两个矩阵与训练时逐位相同 (E / Σ_lang / Σ_vis / 混合生成元的 sha256 均与 `{ds}_hybrid_isda_x1_seed1` 的训练记录一致)。"
         "谱按迹归一化; 维度 d = K−1 (零均值超平面)。", "",
         "| 数据集 | K | 训练样本 | 语言 PR | 视觉 PR | 语言 λmax/迹 | 视觉 λmax/迹 | 首主轴 \\|cos\\| | 随机基线 1/√d | "
         "视觉前 8 主轴覆盖的语言迹 | 随机基线 8/d | 语言前 8 主轴覆盖的视觉迹 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in DSS:
        r = out["datasets"][ds]
        L.append(f"| {ds} | {r['K']} | {r['n_train']} | {r['lang']['participation_ratio']:.2f} | {r['vis']['participation_ratio']:.2f} | "
                 f"{r['lang']['lambda_max_over_trace']:.4f} | {r['vis']['lambda_max_over_trace']:.4f} | "
                 f"{r['first_axis_abs_cos']:.4f} | {r['random_baseline_abs_cos_rms']:.4f} | "
                 f"{r['vis_top8_covers_lang_trace']:.4f} | {r['random_subspace_baseline_8']:.4f} | "
                 f"{r['lang_top8_covers_vis_trace']:.4f} |")
    L += ["", "## 累计覆盖率 (k = 1 / 2 / 4 / 8 / 16 / 32)", "",
          "| 数据集 | 视觉前 k 主轴覆盖的语言迹 | 语言前 k 主轴覆盖的视觉迹 | 随机基线 k/d |", "|---|---|---|---|"]
    for ds in DSS:
        r = out["datasets"][ds]
        ks = [k for k in KS if f"vis_top{k}_covers_lang_trace" in r]
        L.append(f"| {ds} | " + " / ".join(f"{r[f'vis_top{k}_covers_lang_trace']:.3f}" for k in ks)
                 + " | " + " / ".join(f"{r[f'lang_top{k}_covers_vis_trace']:.3f}" for k in ks)
                 + " | " + " / ".join(f"{r[f'random_subspace_baseline_{k}']:.3f}" for k in ks) + " |")
    L += ["", "## 其它谱统计", "",
          "| 数据集 | 语言 有效秩 | 语言 数值秩 | 视觉 有效秩 | 视觉 数值秩 | 语言 前 8 能量 | 视觉 前 8 能量 | "
          "语言 谱间隙 (λ₁−λ₂)/λ₁ | 视觉 谱间隙 (λ₁−λ₂)/λ₁ |", "|---|---|---|---|---|---|---|---|---|"]
    for ds in DSS:
        r = out["datasets"][ds]
        L.append(f"| {ds} | {r['lang']['effective_rank_entropy']:.2f} | {r['lang']['numerical_rank']} | "
                 f"{r['vis']['effective_rank_entropy']:.2f} | {r['vis']['numerical_rank']} | "
                 f"{r['lang']['top8_energy']:.3f} | {r['vis']['top8_energy']:.3f} | "
                 f"{r['lang']['top_gap_rel']:.4f} | {r['vis']['top_gap_rel']:.4f} |")
    L += ["", "## 指标定义", ""]
    for k, v in DEFINITIONS.items():
        L.append(f"- `{k}`: {v}")
    L += ["", f"矩阵原件: `{MATRIX_FILE.replace(os.sep, '/')}` (cache/, 不入库)。"]
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.save(mats, MATRIX_FILE)
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT_DIR, "spectrum_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)
    with open(os.path.join(OUT_DIR, "spectrum_analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[saved] spectrum_analysis.json/.md  ({out['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
