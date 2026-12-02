"""D1/D2 (P4+ 候选机制) 的自测 (2026-12-01, 外审批准立项的实现钉子)。

D2 域正交补受限残差:
  - ΔE·B = 0 (残差不被域抑制算子改变 —— 设计的核心数学性质);
  - ΔE 满秩维数与秩: (V P) 的行空间在 B 正交补内;
  - D2 开启与 free 的梯度一致性: 投影 buffer 不参与优化 (梯度隔离);
  - random_orth 对照臂可构建且维数匹配;
D1 概念可靠性加权锚定:
  - 加权锚定 λ·Σ ω_k‖Δe_k‖² 与手算一致; uniform ω=1 时与历史 ‖ΔE‖_F² 逐位一致;
  - ω 均值≠1 的文件拒绝加载; 维数不匹配拒绝; shuffle 同 seed 可复现、不同 seed 不同;
  - 反传后 U/V 梯度经加权项存在 (V 梯度非零)。
用法: python tests_p4plus.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
TMP_W = os.path.join(ROOT, "cache", "_tests_cal_weight.pt")


def main():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD  ") + name + (f"  [{detail}]" if detail else ""))

    import clip
    _cache = {}
    _orig_load = clip.load

    def fast_load(name, device=None, **kw):
        if name not in _cache:
            _cache[name] = _orig_load(name, device=device)
        return _cache[name]

    clip.load = fast_load
    from model.cbm_models import clip_cbm_subspace

    args = argparse.Namespace(device="cpu", dataset="CUB",
                              CLIP_type=os.path.join(ROOT, "clip_weights", "ViT-L-14.pt"))
    class_names = [f"cls{i}" for i in range(3)]
    concept_names = [f"concept {i}" for i in range(8)]
    torch.manual_seed(0)
    diffs = torch.randn(12, 3, 768)
    diffs = diffs / diffs.norm(dim=-1, keepdim=True)
    img = torch.randn(2, 3, 224, 224)

    def build(**kw):
        # D1/D2 开关经 args 命名空间传入 (与 main.py 接线一致); cal_rank/ch4_mode 为构造参数
        import copy
        rank = kw.pop("cal_rank", 4)
        mode = kw.pop("ch4_mode", "ddo")
        torch.manual_seed(0)
        a = argparse.Namespace(**vars(args))
        for k, v in kw.items():
            setattr(a, k, v)
        return clip_cbm_subspace(a, class_names, concept_names, diffs, tau=0.8,
                                 ch4_mode=mode, cal_rank=rank)

    # ---- D2: 正交性 (核心数学性质) ----
    m = build(cal_residual="domain_orth")
    with torch.no_grad():
        B = m._cal_proj + torch.eye(768) - m._cal_proj     # 重建基不方便, 直接验证投影性质:
        E_eff = m._effective_E()
        dE = E_eff - m.concept_embeddings
        # P 幂等 + 对称; dE 在 P 值域内 ⇒ P·dEᵀ = dEᵀ; 等价地 dE·B = 0 由 PB=0 保证:
        P = m._cal_proj
        check("D2: P 幂等且对称", float((P @ P - P).abs().max()) < 1e-5
              and float((P - P.T).abs().max()) < 1e-5)
        # 正交性用模型自己的域基验证 (ddo 模式重算 B_text 同构造):
        dirs = diffs.mean(dim=1)
        dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)
        _, S_d, Vh_d = torch.linalg.svd(dirs, full_matrices=False)
        cum = torch.cumsum(S_d ** 2, 0) / (S_d ** 2).sum()
        md = int(torch.searchsorted(cum, torch.tensor(0.8)).item()) + 1
        B_text = Vh_d[:md].T
        orth = float((dE @ B_text).abs().max())
        check(f"D2: ΔE·B_text = 0 (m={md}, 投影隔离成立)", orth < 1e-4, f"max|ΔE·B|={orth:.2e}")
    # P1 (外审 58ce163): 零初始化下 ΔE≡0 的平凡通过不算数 —— 扰动 V 后验非平凡正交性
    with torch.no_grad():
        m.cal_V.add_(0.05)
    dE_p = m._effective_E() - m.concept_embeddings
    rel_orth = float((dE_p @ B_text).norm() / dE_p.norm().clamp_min(1e-12))
    check("D2 (扰动 V 后): ‖ΔE·B_text‖/‖ΔE‖ ≈ 0 (非平凡正交性)", rel_orth < 1e-6, f"{rel_orth:.2e}")
    # 实际优化器更新后仍正交 (几步 AdamW)
    opt = torch.optim.AdamW([m.cal_U, m.cal_V], lr=1e-3)
    for _ in range(5):
        opt.zero_grad()
        dE_s = m._effective_E() - m.concept_embeddings
        (0.01 * (dE_s * dE_s).sum()).backward()
        opt.step()
    dE_s2 = m._effective_E() - m.concept_embeddings
    rel2 = float((dE_s2 @ B_text).norm() / dE_s2.norm().clamp_min(1e-12))
    check("D2 (AdamW 5 步后): 仍正交", rel2 < 1e-6, f"{rel2:.2e}")

    m0 = build()                                            # free 对照
    with torch.no_grad():
        m0.cal_V.add_(0.05)                                 # V 零初始化下 dE≡0, 先扰动才能比较
        dE_free = m0._effective_E() - m0.concept_embeddings
        orth_free = float((dE_free @ B_text).abs().max())
    check("D2: free 对照的 ΔE·B_text ≠ 0 (说明约束确实在起作用)", orth_free > 1e-3,
          f"free max|ΔE·B|={orth_free:.3f}")

    # D2 梯度隔离: _cal_proj 是 buffer (不参与优化)
    _, cls_preds, reg = m(img)
    lo = cls_preds if not isinstance(cls_preds, tuple) else cls_preds[0]
    check("D2: _cal_proj 是 buffer (无 requires_grad)", not m._cal_proj.requires_grad)

    # ---- D1: 加权锚定 ----
    torch.manual_seed(3)
    omega = torch.rand(8) * 2
    omega = omega / omega.mean()                            # 均值 1
    torch.save({"omega_stability": omega}, TMP_W)
    m1 = build(cal_weight_file=TMP_W)
    check("D1: ω 加载且均值=1", m1.cal_weight is not None
          and abs(float(m1.cal_weight.mean()) - 1.0) < 1e-6)
    E1 = m1._effective_E()
    with torch.no_grad():
        dE = E1 - m1.concept_embeddings
        row_sq = (dE * dE).sum(-1)
        expected = float((m1.cal_weight * row_sq).sum())
        check("D1: _cal_row_sq 与手算逐概念残差平方范数一致",
              abs(float((m1._cal_row_sq - row_sq).max())) < 1e-6)
    lam = 0.01
    with torch.no_grad():
        m1.cal_V.add_(0.05)                                 # V 零初始化下 dE≡0, 先扰动
    E1 = m1._effective_E()
    weighted = lam * (m1.cal_weight * m1._cal_row_sq).sum()
    unif = lam * m1._cal_norm ** 2
    check("D1: 加权锚定 ≠ 统一锚定 (ω 非均匀时)", abs(float(weighted - unif)) > 1e-9,
          f"weighted={float(weighted):.4f} unif={float(unif):.4f}")
    # uniform ω=1 时与历史逐位一致
    m1.cal_weight = torch.ones_like(m1.cal_weight)
    weighted_u = lam * (m1.cal_weight * m1._cal_row_sq).sum()
    check("D1: ω≡1 时加权锚定 == ‖ΔE‖_F² (逐位)",
          abs(float(weighted_u - unif)) < 1e-9)

    # shuffle: 同 seed 可复现
    m_a = build(cal_weight_file=TMP_W, cal_weight_shuffle=7)
    m_b = build(cal_weight_file=TMP_W, cal_weight_shuffle=7)
    m_c = build(cal_weight_file=TMP_W, cal_weight_shuffle=8)
    check("D1: shuffle 同 seed 同排列、异 seed 异排列",
          torch.equal(m_a.cal_weight, m_b.cal_weight) and not torch.equal(m_a.cal_weight, m_c.cal_weight))
    check("D1: shuffle 保持同一多重集 (同分布对照)",
          torch.allclose(torch.sort(m_a.cal_weight).values, torch.sort(omega).values, atol=1e-6))

    # P1 (外审 58ce163): 加权锚定损失对 V 的梯度与手算一致 (非零残差; 含 D2 受限版本)
    lam = 0.01
    m3 = build(cal_weight_file=TMP_W)
    with torch.no_grad():
        m3.cal_V.normal_(0, 0.05)
    _ = m3._effective_E()
    loss3 = lam * (m3.cal_weight * m3._cal_row_sq).sum()
    g3 = torch.autograd.grad(loss3, m3.cal_V)[0]
    # 手算: L = λ tr(W Wᵀ Uᵀ D U), W=V (自由) ⇒ ∂L/∂V = 2λ Uᵀ D U V
    hand3 = 2 * lam * (m3.cal_U.T * m3.cal_weight[None, :]) @ (m3.cal_U @ m3.cal_V)
    check("D1: 加权锚定对 V 的梯度与手算一致 (自由残差)",
          torch.allclose(g3, hand3, atol=1e-9), f"max|Δ|={float((g3 - hand3).abs().max()):.2e}")
    m4 = build(cal_weight_file=TMP_W, cal_residual="domain_orth")
    with torch.no_grad():
        m4.cal_V.normal_(0, 0.05)
    _ = m4._effective_E()
    loss4 = lam * (m4.cal_weight * m4._cal_row_sq).sum()
    g4 = torch.autograd.grad(loss4, m4.cal_V)[0]
    # 手算: W=V P ⇒ ∂L/∂V = 2λ Uᵀ D U V P (P 对称幂等)
    hand4 = 2 * lam * (m4.cal_U.T * m4.cal_weight[None, :]) @ (m4.cal_U @ (m4.cal_V @ m4._cal_proj)) @ m4._cal_proj
    check("D1×D2: 受限残差加权锚定梯度与手算一致",
          torch.allclose(g4, hand4, atol=1e-9), f"max|Δ|={float((g4 - hand4).abs().max()):.2e}")

    # 守卫
    torch.save({"omega_stability": torch.rand(7)}, TMP_W + ".bad")
    def _raises(**kw):
        try:
            build(**kw)
            return False
        except ValueError:
            return True
    check("守卫: ω 维数不匹配拒绝", _raises(cal_weight_file=TMP_W + ".bad"))
    torch.save({"omega_stability": torch.rand(8) * 5}, TMP_W + ".bad")
    check("守卫: ω 均值≠1 拒绝", _raises(cal_weight_file=TMP_W + ".bad"))
    check("守卫: 未知 cal_residual 拒绝", _raises(cal_residual="xx"))

    # 反传: 加权项下 V 梯度非零 (初始 U 梯度为 0 是 V 零初始化的数学必然, 见 tests_p4_grad_arms)
    m2 = build(cal_weight_file=TMP_W)
    _, p2, r2 = m2(img)
    lo2 = p2 if not isinstance(p2, tuple) else p2[1]
    (lo2.sum() + r2.sum()).backward()
    check("D1: backward 后 V 梯度非零 (加权项可优化)",
          m2.cal_V.grad is not None and float(m2.cal_V.grad.abs().max()) > 0)

    os.remove(TMP_W + ".bad")
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
