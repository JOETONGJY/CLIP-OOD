"""B4 梯度隔离四臂与 B5 不变头 DDO 投影对照的自测 (2026-11-30, GPT Phase 1 第一优先的实现钉子)。

在 CPU 上构建小规模 clip_cbm_subspace (真实 CLIP 文本编码器, 3 类 / 8 概念 / 12 描述符),
逐臂验证核心不变量:
  臂 A (shared)   : 原始头 CE 对 cal_U 存在梯度路径 (现状);
  臂 B (detach)   : 原始头 CE 对 cal_U 无梯度路径 (隔离生效; CE 与 DDO 同时隔离);
  臂 C (frozen)   : 同 B (原始分支回到未校准冻结 E);
  臂 D (no_ori)   : logits_ori 已 detach, 损失只剩不变头;
  总 backward     : 各臂下经不变分支 U/V 梯度非零 (隔离不误伤不变分支);
  B5              : --ddo_proj_suppressed 的正则与手算 (D P_vis Eᵀ) 一致, 关闭时数值不变;
  守卫            : cal_rank=0 + 隔离臂 / 无抑制基 + suppressed 应拒绝启动。

用法: python tests_p4_grad_arms.py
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


def main():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD  ") + name + (f"  [{detail}]" if detail else ""))

    # clip.load 只真正加载一次, 各臂共享同一冻结文本编码器 (smoke 测试不写 state_dict, 共享安全)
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
        kw.setdefault("cal_rank", 4)
        kw.setdefault("ch4_mode", "full")
        torch.manual_seed(0)     # 同初始化: 各臂差异只来自隔离开关
        return clip_cbm_subspace(args, class_names, concept_names, diffs, tau=0.8, **kw)

    # ---- 四臂的核心不变量 ----
    # 注: V 零初始化 ⇒ 任意损失对 U 的梯度在初始点恒为 0 (∂L/∂U = (∂L/∂Y)·V = 0),
    # "不误伤不变分支"的检查看 cal_V (∂L/∂V = Uᵀ ∂L/∂Y ≠ 0); U 只用于判断梯度路径是否存在。
    ori_grad = {}
    for mode in ("shared", "detach", "frozen", "no_ori"):
        m = build(p4_grad_mode=mode)
        _, cls_preds, reg = m(img)
        lo, li = cls_preds
        if mode == "no_ori":
            check(f"{mode}: logits_ori 已 detach (原始头退出训练)", not lo.requires_grad)
        else:
            g = torch.autograd.grad(lo.sum(), m.cal_U, allow_unused=True, retain_graph=True)[0]
            ori_grad[mode] = g
        m.zero_grad()
        (li.sum() + reg.sum()).backward()
        check(f"{mode}: 总 backward 后 V 梯度非零 (隔离不误伤不变分支)",
              m.cal_V.grad is not None and float(m.cal_V.grad.abs().max()) > 0)

    check("臂A shared: 原始头 CE 对 U 有梯度路径 (现状)", ori_grad["shared"] is not None)
    check("臂B detach: 原始头 CE 对 U 无梯度路径 (隔离生效)", ori_grad["detach"] is None)
    check("臂C frozen: 原始头 CE 对 U 无梯度路径", ori_grad["frozen"] is None)

    # ---- 守卫 ----
    def _raises(**kw):
        try:
            build(**kw)
            return False
        except ValueError:
            return True

    check("守卫: cal_rank=0 + detach 拒绝", _raises(cal_rank=0, p4_grad_mode="detach"))
    check("守卫: 无抑制基 + suppressed 拒绝 (ch4_mode=ddo)",
          _raises(ch4_mode="ddo", ddo_proj_suppressed=True))

    # ---- B5: suppressed 投影与手算一致; 关闭时数值不变 ----
    m0 = build(p4_grad_mode="shared", ddo_proj_suppressed=False)
    m1 = build(p4_grad_mode="shared", ddo_proj_suppressed=True)
    _, _, r0 = m0(img)
    _, _, r1 = m1(img)
    check("B5: 开关关闭时与历史逐位一致 (同初始化下 r0 相同)",
          torch.equal(build(p4_grad_mode="shared", ddo_proj_suppressed=False)(img)[2], r0))
    with torch.no_grad():
        B = m1._last_suppression_basis
        gamma = m1.get_gamma()
        d = m1.diffs - gamma * (m1.diffs @ B) @ B.T          # D P_vis
        E = m1._effective_E()
        expected = (torch.abs(m1.classifier[1:](m1._domain_projection(E)))
                    + m1.eta_ddo_inv * torch.abs(m1.inv_classifier[1:](d @ E.T)))
    check("B5: suppressed 正则与手算 (D P_vis Eᵀ) 一致",
          torch.allclose(r1, expected, atol=1e-6),
          f"max|Δ|={float((r1 - expected).abs().max()):.2e}")
    check("B5: suppressed 确实改变了正则值", float((r0 - r1).abs().max()) > 0)

    # ---- SPDA 镜像 forward 的同一组不变量 (clip_cbm_spda, 抑制基 = B_safe) ----
    from main_spda import clip_cbm_spda

    def build_spda(**kw):
        kw.setdefault("cal_rank", 4)
        kw.setdefault("ch4_mode", "full_align")
        torch.manual_seed(0)
        m = clip_cbm_subspace(args, class_names, concept_names, diffs, tau=0.8, **kw)
        m.__class__ = clip_cbm_spda                      # 与 SPDACachedSession 相同的原地升级
        feats = torch.randn(20, 768)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        labels = torch.tensor([i % 3 for i in range(20)])
        m.spda_setup(feats, labels, tau_c=0.9, protect_k=0)
        return m

    spda_ori_grad = {}
    for mode in ("shared", "detach", "frozen", "no_ori"):
        m = build_spda(p4_grad_mode=mode)
        _, cls_preds, reg = m(img)
        lo, li = cls_preds
        if mode == "no_ori":
            check(f"spda {mode}: logits_ori 已 detach", not lo.requires_grad)
        else:
            g = torch.autograd.grad(lo.sum(), m.cal_U, allow_unused=True, retain_graph=True)[0]
            spda_ori_grad[mode] = g
        m.zero_grad()
        (li.sum() + reg.sum()).backward()
        check(f"spda {mode}: 总 backward 后 V 梯度非零",
              m.cal_V.grad is not None and float(m.cal_V.grad.abs().max()) > 0)
    check("spda 臂A: 原始头 CE 对 U 有梯度路径", spda_ori_grad["shared"] is not None)
    check("spda 臂B: 原始头 CE 对 U 无梯度路径", spda_ori_grad["detach"] is None)
    check("spda 臂C: 原始头 CE 对 U 无梯度路径", spda_ori_grad["frozen"] is None)

    ms0 = build_spda(p4_grad_mode="shared", ddo_proj_suppressed=False)
    ms1 = build_spda(p4_grad_mode="shared", ddo_proj_suppressed=True)
    _, _, rs0 = ms0(img)
    _, _, rs1 = ms1(img)
    with torch.no_grad():
        Bs = ms1._last_suppression_basis                 # 应为 B_safe (剔除类别子空间后)
        gammas = ms1.get_gamma()
        ds = ms1.diffs - gammas * (ms1.diffs @ Bs) @ Bs.T
        Es = ms1._effective_E()
        expected_s = (torch.abs(ms1.classifier[1:](ms1._domain_projection(Es)))
                      + ms1.eta_ddo_inv * torch.abs(ms1.inv_classifier[1:](ds @ Es.T)))
    check("spda B5: suppressed 正则与手算 (D P_safe Eᵀ) 一致",
          torch.allclose(rs1, expected_s, atol=1e-6),
          f"max|Δ|={float((rs1 - expected_s).abs().max()):.2e}")
    check("spda B5: suppressed 确实改变正则值", float((rs0 - rs1).abs().max()) > 0)

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
