"""SRDA+ 正式集成验收测试 (§2o, 外审 cfcf21a 七项要求)。

测试对象: main_spda.clip_cbm_srda_plus / clip_cbm_spda / model.adapter.ProtectedLowRankAdapter。
迷你模型接线 (不加载 CLIP): __new__ + 属性注入, 两个变体共享同一套模块引用以支持逐位等价断言。

  T1 Adapter 禁用时原始 SRDA 回归等价
  T2 零初始化时两个分类头 logits 与匹配基线一致
  T3 Adapter 参数进入 optimizer
  T4 实际 backward/step 后残差开始学习
  T5 非零 Dual 残差满足保护空间正交性
  T6 保存与恢复完整模型后 logits 一致
  T7 源域验证和事后目标域评价使用相同完整前向 (双重前向确定性)

用法: python tests_srda_plus_integration.py
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from main_spda import clip_cbm_spda, clip_cbm_srda_plus  # noqa: E402


def _wire(obj, K=16, n_cls=3, m_dim=6, k_q=4, seed=0):
    """迷你 SPDA 模型接线: 只注入 forward 所需属性 (register_buffer/Parameter 保证进 state_dict)。"""
    nn.Module.__init__(obj)                                  # __new__ 跳过了 Module.__init__
    obj.device = 'cpu'                                       # 正式模型由 clip_cbm_subspace.__init__ 设置
    g = torch.Generator().manual_seed(seed)

    def qr(M):
        return torch.linalg.qr(M)[0]

    obj.register_buffer("domain_basis", qr(torch.randn(768, m_dim, generator=g)).float())
    obj.delta_B = nn.Parameter(torch.zeros(768, m_dim))
    obj.register_buffer("aug_basis", qr(torch.randn(768, m_dim, generator=g)).float())
    protos = torch.nn.functional.normalize(torch.randn(k_q, 768, generator=g), dim=-1)
    M = protos - protos.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(M, full_matrices=False)
    obj.register_buffer("cls_basis", Vh[:k_q].T.contiguous().float())
    obj.gamma_logit = nn.Parameter(torch.zeros(1))
    obj.get_gamma = lambda: torch.sigmoid(obj.gamma_logit)                      # noqa: E731
    obj.register_buffer("concept_embeddings",
                        torch.nn.functional.normalize(torch.randn(K, 768, generator=g), dim=-1))
    obj.cal_rank = 0
    obj._effective_E = lambda: obj.concept_embeddings                           # noqa: E731
    obj.classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
    obj.inv_classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
    obj.p4_grad_mode = 'shared'
    obj.eta_ddo_inv = 1.0
    obj.ddo_proj_suppressed = False
    obj.register_buffer("diffs", torch.nn.functional.normalize(
        torch.randn(6, n_cls, 768, generator=g), dim=-1))
    obj._domain_projection = lambda E: obj.diffs.reshape(-1, 768) @ E.T         # noqa: E731
    obj._ddo_proj_for_inv = lambda E: obj.diffs.reshape(-1, 768) @ E.T          # noqa: E731
    obj.get_domain_weights = lambda: (None, None)                               # noqa: E731
    obj.clip_model = types.SimpleNamespace(encode_image=lambda x: x)
    return obj


def self_test():
    ok = True
    torch.manual_seed(0)

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD  ") + name + (f"  [{detail}]" if detail else ""))

    # ---- 共享模块引用: 两个变体持有同一套权重 ⇒ 等价断言有效 ----
    spda = _wire(clip_cbm_spda.__new__(clip_cbm_spda), seed=0)
    plus = _wire(clip_cbm_srda_plus.__new__(clip_cbm_srda_plus), seed=0)
    # 追加共享引用 (模块/参数同一对象)
    for attr in ("domain_basis", "aug_basis", "cls_basis", "concept_embeddings", "diffs",
                 "classifier", "inv_classifier", "clip_model"):
        setattr(plus, attr, getattr(spda, attr))
    plus.delta_B = spda.delta_B
    plus.gamma_logit = spda.gamma_logit
    plus.get_gamma = spda.get_gamma
    plus._effective_E = spda._effective_E
    plus._domain_projection = spda._domain_projection
    plus._ddo_proj_for_inv = spda._ddo_proj_for_inv
    plus.get_domain_weights = spda.get_domain_weights

    z = torch.nn.functional.normalize(torch.randn(4, 768), dim=-1)

    # ---- T1: Adapter 禁用时原始 SRDA 回归等价 ----
    c1, l1, r1 = spda.forward(z)
    c2, l2, r2 = plus.forward(z)
    d_t1 = max(float((a - b).abs().max()) for a, b in
               zip((c1, l1[0], l1[1], r1), (c2, l2[0], l2[1], r2)))
    check("T1: Adapter 禁用时与原始 SRDA 逐位等价", d_t1 == 0.0, f"max|Δ|={d_t1:.2e}")

    # ---- T2: 零初始化 Adapter ⇒ 两个分类头 logits 与基线一致 ----
    plus.adapter_setup("dual_protected", rank=8, seed=0, detach_basis=True)
    c3, l3, r3 = plus.forward(z)
    d_t2 = max(float((a - b).abs().max()) for a, b in zip((l1[0], l1[1]), (l3[0], l3[1])))
    check("T2: 零初始化 Adapter logits 与基线一致", d_t2 == 0.0, f"max|Δ|={d_t2:.2e}")

    # ---- T3: Adapter 参数进入 optimizer ----
    opt = torch.optim.AdamW(plus.parameters(), lr=1e-3)
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    adapter_ids = {id(p) for p in plus.adapter.parameters()}
    check("T3: Adapter 参数进入 optimizer", adapter_ids <= opt_ids,
          f"{len(adapter_ids)}/{len(adapter_ids & opt_ids)}")

    # ---- T5: 非零 Dual 残差满足保护空间正交性 (在 T4 之前做, 用当前已置随机的 up) ----
    with torch.no_grad():
        plus.adapter.up.weight.copy_(torch.randn(plus.adapter.up.weight.shape) * 0.1)
    c5, l5, _ = plus.forward(z)
    # 复现 forward 内部路径: 当前前向 B_safe → z_inv → adapter 返回的已投影残差
    B_adapt = torch.linalg.qr(plus.domain_basis + plus.delta_B)[0]
    B_filt = B_adapt - plus.cls_basis @ (plus.cls_basis.T @ B_adapt)
    B_safe = torch.linalg.qr(B_filt)[0]
    z_inv = z - plus.get_gamma() * (z @ B_safe) @ B_safe.T
    _, r5 = plus.adapter(z_inv, B_safe=B_safe)
    q_err = float((plus.cls_basis.T @ r5.T).abs().max())
    bs_err = float((B_safe.T @ r5.T).abs().max())
    check("T5: 非零 Dual 残差 Q/B_safe 分量 = 0 (当前前向 B_safe)", q_err < 1e-4 and bs_err < 1e-4,
          f"q={q_err:.1e} bs={bs_err:.1e}")

    # ---- T4: 实际 backward/step 后残差开始学习 ----
    up_before = plus.adapter.up.weight.detach().clone()
    loss = l5[1].sum()                                       # 不变头 CE 的代理
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    moved = float((plus.adapter.up.weight - up_before).abs().max())
    check("T4: backward/step 后 Adapter 参数更新", moved > 0, f"|Δ|={moved:.2e}")

    # ---- T6: 保存与恢复完整模型后 logits 一致 ----
    sd = plus.state_dict()                                   # T4 step 后的权重
    _, l_ref, _ = plus.forward(z)                            # 同一权重的参照前向
    plus2 = _wire(clip_cbm_srda_plus.__new__(clip_cbm_srda_plus), seed=1)   # 不同 seed ⇒ 权重必被覆盖
    plus2.adapter_setup("dual_protected", rank=8, seed=1, detach_basis=True)
    plus2.load_state_dict(sd)
    c6, l6, _ = plus2.forward(z)
    d_t6 = float((l6[1] - l_ref[1]).abs().max())
    check("T6: 完整 state_dict 保存/恢复后 logits 一致", d_t6 == 0.0, f"max|Δ|={d_t6:.2e}")

    # ---- T7: 评价用同一前向, 双重前向确定性 (源域/目标域评价共用 model(images)) ----
    plus.eval()
    with torch.no_grad():
        _, l7a, _ = plus.forward(z)
        _, l7b, _ = plus.forward(z)
    d_t7 = float((l7a[1] - l7b[1]).abs().max())
    check("T7: eval 模式双重前向逐位确定 (评价与训练同前向)", d_t7 == 0.0, f"max|Δ|={d_t7:.2e}")

    # ---- T8 (§2q, 外审 aab0086 P0): Adapter 构造零消耗全局随机数 ----
    from model.adapter import ProtectedLowRankAdapter  # noqa: E402
    g_t8 = torch.Generator().manual_seed(9)              # Q 的生成放窗口外 (测试自身的 randn 不计入)
    Q_t8 = torch.linalg.qr(torch.randn(768, 5, generator=g_t8))[0]
    state_before = torch.random.get_rng_state()
    ad_t8 = ProtectedLowRankAdapter(768, rank=8, variant="dual_protected", seed=3,
                                    detach_basis=True).set_protected_bases(Q_t8)
    state_after = torch.random.get_rng_state()
    check("T8: Adapter 构造不消耗全局 RNG (fork_rng 隔离)",
          bool(torch.equal(state_before, state_after)))

    # ---- T9 (§2r, §2s 修正): DDO+Free 零残差与 clip_cbm_orth 逐位等价 ----
    # (v1 曾对普通 clip_cbm 接线等价 —— 但 I0 实际走 clip_cbm_orth (真 DDO), 对照基座搞错, 外审发现)
    from model.cbm_models import clip_cbm_orth  # noqa: E402
    from main_cached import clip_cbm_ddo_adapter  # noqa: E402

    def _wire_cbm(obj):
        nn.Module.__init__(obj)
        obj.device = 'cpu'
        g2 = torch.Generator().manual_seed(5)
        obj.register_buffer("concept_embeddings",
                            torch.nn.functional.normalize(torch.randn(16, 768, generator=g2), dim=-1))
        obj.register_buffer("domain_concept_projection", torch.randn(24, 16, generator=g2) * 0.1)
        obj.classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(16), nn.Linear(16, 3))
        obj.weight_mode = "none"
        obj.reliability_prior = None
        obj.clip_model = types.SimpleNamespace(encode_image=lambda x: x)
        return obj

    cbm0 = _wire_cbm(clip_cbm_orth.__new__(clip_cbm_orth))
    cbm7 = _wire_cbm(clip_cbm_ddo_adapter.__new__(clip_cbm_ddo_adapter))
    for a in ("concept_embeddings", "domain_concept_projection", "classifier", "clip_model"):
        setattr(cbm7, a, getattr(cbm0, a))                   # 共享同一权重 ⇒ 等价断言有效
    cbm7.adapter_setup("free", rank=8, seed=0)               # W_up 零初始化 ⇒ 残差恒 0
    cbm0.eval()
    cbm7.eval()
    with torch.no_grad():
        o0 = cbm0(z)
        o7 = cbm7(z)
    d_t9 = max(float((a - b).abs().max()) for a, b in zip(o0, o7))
    check("T9: DDO+Free 零残差与 clip_cbm_orth 逐位等价 (真 DDO 基座, I7 前置校验)", d_t9 == 0.0, f"max|Δ|={d_t9:.2e}")

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(self_test())
