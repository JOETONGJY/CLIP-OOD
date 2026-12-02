# -*- coding: utf-8 -*-
"""视觉协方差对照 (VisCov-ISDA, 2026-12-02): 用训练子集 (train_core) 的缓存特征估计分类器输入的类内协方差,
作为 ISDA 的扰动椭球, 与语言椭球 (--ld_ell lang_full) 对照。只用源域训练子集; 不读目标域, 不读 heldout_val。

  z      = 缓存特征 / ||缓存特征||      与模型 forward 的 L2 归一化一致
  u      = LN0(E z)                     分类器输入; 与 language_ellipsoid.ln0 同一公式 (eps = 1e-5)
  G_vis  = Σ_c (n_c / N) · S_c          类内协方差 (pooled within-class), S_c 为类别 c 的无偏样本协方差
  生成元 L = build_ellipsoids(G_vis, r = K-1)["language"]: 迹归一化、取前 K-1 个特征对;
            与 lang_full 的构造只差输入矩阵 (见 ld_training.build_ld_generator 的 vis_full 分支)

用法 (自检): python viscov_ellipsoid.py
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402

from language_ellipsoid import ln0  # noqa: E402

EPS_LN = 1e-5      # nn.LayerNorm 的默认 eps; language_ellipsoid.EPS_LN 同值


def visual_classifier_inputs(feats, E, batch=2048):
    """feats: (N, D) 缓存特征 (任意数值类型, 未归一化); E: (K, D) 已归一化的概念文本嵌入。返回 (N, K) float64。"""
    E = E.double().cpu()
    out = []
    for i in range(0, feats.size(0), batch):
        z = feats[i:i + batch].double().cpu()
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out.append(ln0(z @ E.T, eps=EPS_LN))
    return torch.cat(out, 0)


def visual_second_moment(feats, labels, E, num_classes=None):
    """类内协方差 G_vis = Σ_c (n_c/N) S_c, 再投影到零均值超平面。返回 (G_vis (K, K) float64, info); info 可直接写入结果 json。"""
    U = visual_classifier_inputs(feats, E)
    labels = labels.long().cpu()
    N, K = U.size(0), U.size(1)
    C = int(labels.max().item()) + 1 if num_classes is None else int(num_classes)
    H = torch.eye(K, dtype=torch.float64) - torch.ones(K, K, dtype=torch.float64) / K
    G = torch.zeros(K, K, dtype=torch.float64)
    skipped = []
    for c in range(C):
        Uc = U[labels == c]
        n = Uc.size(0)
        if n < 2:
            skipped.append(c)
            continue
        d = Uc - Uc.mean(0, keepdim=True)
        G = G + (n / N) * (d.T @ d) / (n - 1)
    G = H @ G @ H
    G = (G + G.T) / 2
    ev = torch.linalg.eigvalsh(G).flip(0).clamp_min(0)
    p = ev / ev.sum()
    info = {"estimator": "pooled within-class covariance (weights n_c/N, unbiased per class), projected to the zero-mean hyperplane",
            "n_samples": int(N), "n_classes": int(C), "classes_skipped_n_lt_2": skipped,
            "tr": float(G.diagonal().sum()),
            "effective_rank": float(torch.exp(-(p * (p + 1e-300).log()).sum())),
            "top8_energy": float(p[:8].sum()),
            "sha256": hashlib.sha256(G.numpy().tobytes()).hexdigest()}
    return G, info


def self_test():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD ") + name + ("  [%s]" % detail if detail else ""))

    torch.manual_seed(0)
    N, D, K, C = 600, 24, 12, 4
    E = torch.randn(K, D, dtype=torch.float64)
    E = E / E.norm(dim=-1, keepdim=True)
    cls = torch.randn(C, D, dtype=torch.float64)
    labels = torch.arange(N) % C
    feats = (0.3 * torch.randn(N, D, dtype=torch.float64) + 2.0 * cls[labels]).half()      # 模拟 fp16 缓存
    U = visual_classifier_inputs(feats, E)
    check("V1 u 位于零均值超平面", float(U.mean(1).abs().max()) < 1e-10)
    a = (feats.double() / feats.double().norm(dim=-1, keepdim=True)) @ E.T
    import torch.nn.functional as F
    check("V2 与分类器所用 nn.LayerNorm (无仿射参数, eps=1e-5) 逐元素一致",
          torch.allclose(U, F.layer_norm(a, (K,), eps=EPS_LN), atol=1e-12, rtol=0.0),
          f"max|diff| = {float((U - F.layer_norm(a, (K,), eps=EPS_LN)).abs().max()):.2e}")
    G, info = visual_second_moment(feats, labels, E)
    check("V3 G_vis 对称、半正定、行和为 0", float((G - G.T).abs().max()) < 1e-12
          and float(torch.linalg.eigvalsh(G).min()) > -1e-12 and float(G.sum(1).abs().max()) < 1e-12)
    Gm = torch.zeros(K, K, dtype=torch.float64)
    for c in range(C):
        Uc = U[labels == c]
        n = Uc.size(0)
        d = Uc - Uc.mean(0, keepdim=True)
        Gm += (n / N) * d.T @ d / (n - 1)
    check("V4 与逐类手算一致", float((G - Gm).abs().max()) < 1e-12, f"max|diff| = {float((G - Gm).abs().max()):.2e}")
    d = U - U.mean(0, keepdim=True)
    G_total = d.T @ d / (N - 1)
    check("V5 类间差异存在时, 类内协方差的迹小于总协方差的迹", float(G.diagonal().sum()) < float(G_total.diagonal().sum()),
          f"tr(within) = {float(G.diagonal().sum()):.4f}, tr(total) = {float(G_total.diagonal().sum()):.4f}")
    from language_ellipsoid import build_ellipsoids
    L = build_ellipsoids(G, r=K - 1, seed=0, with_flat=False)["language"]
    check("V6 build_ellipsoids 接受 G_vis: 生成元的迹为 1 且位于超平面内", abs(float(torch.trace(L @ L.T)) - 1.0) < 1e-9
          and float(L.mean(0).abs().max()) < 1e-8)
    check("V7 可复现 (同输入同摘要)", visual_second_moment(feats, labels, E)[1]["sha256"] == info["sha256"])
    check("V8 info 的样本数与类别数正确", info["n_samples"] == N and info["n_classes"] == C and info["classes_skipped_n_lt_2"] == [])
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(self_test())
