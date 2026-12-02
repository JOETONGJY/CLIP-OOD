"""D1: 概念可靠性权重 ω 计算 (train_core 可计算统计量, 外审批准的第一版两统计量分立对照)。

ω_stability (跨增强响应稳定性): 概念 k 的相对变异 = mean_i std_views(c_ik) / (mean_i |c_ik|+eps);
  稳定性 ω ∝ 1/(相对变异 + 0.5×中位数) —— 对域扰动越稳定的概念锚定越强。
ω_disc (类间判别能力): 单因素 ANOVA F 统计量 (组间/组内方差比, clean 视图) —— 判别力越强锚定越强。
两者各自归一化到均值 1 后保存; 训练侧硬校验均值=1。风险已知 (外审): 稳定的错误概念也可能高分,
判别力可能依赖背景捷径 —— 故两统计量分立对照, 不融合。

用法: python compute_concept_weights.py --dataset CUB
产物: cache/{ds}_cal_weights.pt {omega_stability, omega_disc, meta}
"""
import argparse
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


def norm_mean1(w, eps=1e-12):
    return w / (w.mean() + eps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()

    views_path = os.path.join("cache", f"{a.dataset}_traincore_views.pt")
    assert os.path.exists(views_path), f"需要视图缓存 {views_path} (先跑 build_traincore_views_cache.py)"
    t0 = time.time()
    d = torch.load(views_path, map_location="cpu", weights_only=False)
    views = d["views"].float()                       # (V, N, 768) L2 归一化
    V, N, D = views.shape

    sys.argv = [sys.argv[0], "--dataset", a.dataset, "--CLIP_type",
                os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), "--epochs", "1"]
    import clip  # noqa: E402
    from args import get_args as _get_args
    from data import get_dataset_classes
    args = _get_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = get_dataset_classes(args)[0]
    sys.argv = [sys.argv[0]]

    with torch.no_grad():
        clip_model, _ = clip.load(os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")),
                                  device=args.device)
        texts = clip.tokenize(list(ds.concept2id.keys())).to(args.device)
        E = clip_model.encode_text(texts).float().cpu()
        del clip_model
        torch.cuda.empty_cache()
    E = E / E.norm(dim=-1, keepdim=True)
    K = E.size(0)

    # 概念响应 c^v_{ik} = z^v_i · e_k → (V, N, K) 分块计算
    resp = torch.empty(V, N, K)
    per = 512
    for s in range(0, N, per):
        resp[:, s:s + per] = torch.einsum("vnd,kd->vnk", views[:, s:s + per], E)
    labels = d["labels"].long()

    # ω_stability: 跨视图相对变异 (V 视图视为同一图像的域变化观测)
    std_v = resp.std(dim=0)                          # (N, K) 逐样本逐概念跨视图 std
    abs_mean = resp.abs().mean(dim=0)                # (N, K)
    rel_var_k = (std_v.mean(0)) / (abs_mean.mean(0) + 1e-6)     # (K,)
    med = float(rel_var_k.median())
    omega_stab = norm_mean1(1.0 / (rel_var_k + 0.5 * med))

    # ω_disc: 单因素 ANOVA F (clean 视图, 逐概念组间/组内方差比)
    clean = resp[0]                                  # (N, K)
    classes = labels.unique()
    n_groups = classes.numel()
    g_mean = clean.mean(0)                           # (K,) 总均值
    ss_between = torch.zeros(K)
    ss_within = torch.zeros(K)
    for c in classes:
        m = clean[labels == c]
        ss_between += m.size(0) * (m.mean(0) - g_mean) ** 2
        ss_within += ((m - m.mean(0)) ** 2).sum(0)
    df_b, df_w = n_groups - 1, N - n_groups
    F_k = (ss_between / df_b) / (ss_within / df_w + 1e-12)
    omega_disc = norm_mean1(F_k.clamp_min(0))

    out_path = os.path.join("cache", f"{a.dataset}_cal_weights.pt")
    torch.save({"omega_stability": omega_stab, "omega_disc": omega_disc,
                "meta": {"dataset": a.dataset, "K": K, "N": N, "n_views": V,
                         "stability_def": "ω ∝ 1/(跨视图相对变异+0.5×中位数), 均值归一",
                         "disc_def": "ω ∝ 单因素 ANOVA F (clean 视图), 均值归一",
                         "rel_var_stats": {"min": float(rel_var_k.min()), "median": med,
                                           "max": float(rel_var_k.max())},
                         "F_stats": {"min": float(F_k.min()), "median": float(F_k.median()),
                                     "max": float(F_k.max())},
                         "views_cache_sha256": hashlib.sha256(
                             open(views_path, "rb").read()).hexdigest()}}, out_path)
    print(f"[{a.dataset}] K={K} N={N} V={V}")
    print(f"  ω_stability: mean={float(omega_stab.mean()):.4f} "
          f"range [{float(omega_stab.min()):.3f}, {float(omega_stab.max()):.3f}]")
    print(f"  ω_disc:      mean={float(omega_disc.mean()):.4f} "
          f"range [{float(omega_disc.min()):.3f}, {float(omega_disc.max()):.3f}]")
    with open(os.path.join("cache", f"{a.dataset}_cal_weights_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": a.dataset, "K": K, "N": N, "n_views": V,
                   "elapsed_seconds": round(time.time() - t0, 1)}, f, ensure_ascii=False, indent=1)
    print(f"[saved] {out_path}  ({round(time.time() - t0, 1)}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
