"""SRDA+ (§2m 立项, 外审 0d8b572 批准): 语义保护的跨视图残差表征适配器。

在冻结 CLIP + 概念瓶颈 + DDO 正交骨架 (clip_cbm_orth) 上叠加两个可训练模块:
  1. SRDA 域抑制:  z_inv = z − γ·B_t·B_tᵀ·z   (γ = σ(a) 可学习; B_t = 语言域方向 SVD 前 m(τ) 列)
  2. 受保护低秩适配器: f_θ(z) = W_up·GELU(W_down·z)  (r=32 首选, W_up 零初始化 ⇒ 初始=原始 SRDA)
     残差三变体 (--srda_residual):
       free            z̃ = z_inv + f_θ(z_inv)
       q_protected     z̃ = z_inv + (I−QQᵀ)·f_θ(z_inv)             (不破坏类别保护子空间)
       dual_protected  z̃ = z_inv + (I−QQᵀ−B_s·B_sᵀ)·f_θ(z_inv)    (也不经残差重新引入已抑制域分量)
     性质 (外审 d1a67d7 修正): 残差保护 ⇒ Qᵀ(z̃−z_inv)=0 且 B_sᵀ(z̃−z_inv)=0;
     当抑制与保护共用同一安全域基时 B_sᵀz̃ = B_sᵀz_inv = (1−γ)B_sᵀz 成立。
     已知边界: 本模块抑制基为冻结 B_t ≠ B_s, 前置抑制不保证 Qᵀz̃=Qᵀz (可能改类分量);
     完整语义保护链须抑制基=B_safe —— 正式版继承完整 SRDA (B_adapt 可学习校准) 后自然成立。
  3. 跨视图概念一致性 (§2m): L_view = ‖c(z̃) − c(z̃_aug)‖² (概念响应空间, 冻结字典)。

筛选期排除 (外审 §四): P4 (cal_rank=0)、第三章 Hybrid-ISDA、描述符加权。
已知边界: B_text 为冻结语言子空间, 非 SRDA 训练后 B_safe; Adapter/正交投影/跨视图
一致性为基础思想, 创新性在受保护结构组合与域泛化机制, 需查新。

与 clip_cbm_orth 接口对齐: forward(images) → (concept_preds, cls_preds, reg_loss);
reg_loss = ‖W_cls·domain_concept_projection‖_F (与 clip_cbm 的 DDO 同构)。
自测: python model/srda_plus.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def orth_cols(M):
    """列正交基 (SVD, 相对奇异值阈值)。"""
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    tol = float(S.max()) * 1e-6 if S.numel() else 0.0
    return U[:, S > tol]


class SRDAPlusCBM(nn.Module):
    """SRDA+ 语义保护跨视图残差表征适配器 (筛选版: 冻结概念字典 + 普通 DDO 正交骨架)。

    组成:
      概念瓶颈: 冻结概念字典 E (LayerNorm+Linear 头) —— 筛选期 cal_rank=0
      DDO 正交: reg_loss = ‖W_cls·domain_concept_projection‖_F (与 clip_cbm 同构)
      SRDA 抑制: z_inv = z − γ·B_t·B_tᵀ·z (γ=σ(a) 可学习; B_t = 类平均域方向 SVD 前 m(τ) 列)
      受保护适配器: z̃ = z_inv + P·f_θ(z_inv), P 隔离梯度 (buffer; free 时 P=I)
      跨视图一致性: view_consistency_loss(z_clean, z_aug) 返回概念响应 L2

    筛选期排除: P4 (cal_rank=0)、第三章 Hybrid-ISDA、描述符加权。
    """

    def __init__(self, args, class_names, concept_names, domain_diffs,
                 tau=0.8, srda_residual="free", srda_rank=32,
                 adapter_seed=0, gamma_init=0.0):
        super().__init__()
        import clip  # noqa: E402

        if srda_residual not in ("free", "q_protected", "dual_protected"):
            raise ValueError(f"未知 srda_residual '{srda_residual}'")
        if srda_rank <= 0:
            raise ValueError("srda_rank 必须 > 0")

        self.srda_residual = srda_residual
        self.srda_rank = int(srda_rank)
        self.adapter_seed = int(adapter_seed)
        self.device = args.device
        device = self.device
        self.class_names = list(class_names)
        self.concept_names = list(concept_names)
        self.tau = tau

        # ---- 冻结 CLIP (编码器只用, 权重冻结) ----
        clip_model, _ = clip.load(args.CLIP_type, device=device)
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False
        self.clip_model = clip_model

        # ---- 概念字典 (冻结, 与 clip_cbm_orth 同构造) ----
        attr_texts = clip.tokenize(concept_names).to(device)
        with torch.no_grad():
            E = clip_model.encode_text(attr_texts).float()
        E = E / E.norm(dim=-1, keepdim=True)
        self.register_buffer("concept_embeddings", E)             # (K, 768)
        K = E.size(0)
        n_cls = len(class_names)

        # ---- 分类头 (LayerNorm + Linear, 与 clip_cbm_orth 同构) ----
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(K),
            nn.Linear(K, n_cls),
        )

        # ---- DDO 正交: 域描述符概念投影 (与 clip_cbm_orth 同构造) ----
        dd = domain_diffs.to(device).float()                      # (N, C, 768)
        dd_flat = dd.reshape(-1, dd.size(-1))
        self.register_buffer("domain_concept_projection",
                             dd_flat @ E.T)                       # (N*C, K)

        # ---- SRDA 域子空间: 类平均域方向 SVD → B_text (768, m) ----
        with torch.no_grad():
            dirs = dd.double().mean(1)
            dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)
            _, S_d, Vh_d = torch.linalg.svd(dirs, full_matrices=False)
            cum = torch.cumsum(S_d ** 2, 0) / (S_d ** 2).sum()
            m_t = int(torch.searchsorted(
                cum, torch.tensor(float(tau), device=cum.device)).item()) + 1
        B_text = Vh_d[:m_t].T.contiguous().float()                # (768, m_t)
        self.register_buffer("b_text", B_text)
        self.m_text = m_t

        # ---- SRDA 抑制 γ (可学习) ----
        self.gamma_logit = nn.Parameter(torch.tensor(float(gamma_init), device=device))

        # ---- 受保护低秩适配器 (可训练; W_up 零初始化 ⇒ 初始=原始 SRDA) ----
        # 初始化在 CPU 完成 (torch.Generator 默认 CPU 设备, 与 CUDA 张量混用会报错), 再搬移
        # (外审 d1a67d7: v1 直接 device=device 建层 + CPU generator, CUDA 路径存在设备不匹配)
        g_init = torch.Generator().manual_seed(self.adapter_seed)
        self.adapter_down = nn.Linear(768, srda_rank, bias=False)
        self.adapter_up = nn.Linear(srda_rank, 768, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.adapter_down.weight, std=0.01, generator=g_init)
            self.adapter_up.weight.zero_()
        self.adapter_down.to(device)
        self.adapter_up.to(device)
        self.adapter_act = nn.GELU()

    @torch.no_grad()
    def set_protected_bases(self, Q):
        """注入类别保护子空间 Q (768, k) 并构造残差投影 (投影基隔离梯度)。
        q_protected:  P = I − QQᵀ                              (只保类别原型)
        dual_protected: P = I − QQᵀ − B_s·B_sᵀ                 (B_s = B_t 施密特剔 Q 后的安全域基, Q⊥B_s)
        (外审 d1a67d7: v1 对两种模式都构造联合投影, Q-Protected 名实不符 —— 已分支修复。)
        Q 来源: SPDA spda_setup 同构造 (源域类原型 SVD, τ_c=0.9)。
        """
        Q_ = orth_cols(Q.detach().double())
        D = self.b_text.size(0)
        if self.srda_residual == "q_protected":
            P = torch.eye(D, dtype=Q_.dtype, device=Q_.device) - Q_ @ Q_.T
            self.dual_dims = {"q": int(Q_.size(1)), "b_safe": 0}
            print(f"[SRDA+ q] Q {Q_.size(1)} 维 投影已注册 (梯度隔离)")
        else:
            B_ = self.b_text.double()
            B_f = B_ - Q_ @ (Q_.T @ B_)
            B_s = orth_cols(B_f)
            P = (torch.eye(D, dtype=Q_.dtype, device=Q_.device)
                 - Q_ @ Q_.T - B_s @ B_s.T)
            self.register_buffer("_q_basis", Q_.float())
            self.register_buffer("_bsafe_basis", B_s.float())
            self.dual_dims = {"q": int(Q_.size(1)), "b_safe": int(B_s.size(1))}
            print(f"[SRDA+ dual] Q {Q_.size(1)} 维 + B_safe {B_s.size(1)} 维 联合投影已注册 (梯度隔离)")
        self.register_buffer("_res_proj", P.float())

    def needs_protected_bases(self):
        return self.srda_residual in ("q_protected", "dual_protected")

    def suppress(self, z):
        gamma = torch.sigmoid(self.gamma_logit)
        return z - gamma * (z @ self.b_text) @ self.b_text.T

    def adapter(self, z_inv):
        return self.adapter_up(self.adapter_act(self.adapter_down(z_inv)))

    def apply_residual(self, z_inv):
        """残差三变体 (外审 bbcb660: q_protected/dual 需 P 投影, 投影基隔离梯度)。"""
        f = self.adapter(z_inv)
        if self.srda_residual == "free":
            return z_inv + f
        P = getattr(self, "_res_proj", None)
        if P is None:
            raise RuntimeError(f"srda_residual={self.srda_residual} 但未调用 set_protected_bases")
        return z_inv + f @ P.T                                   # (z + fP)·Pᵀ → f 在补空间全保留

    def forward(self, images):
        z = self.clip_model.encode_image(images).float()
        z = z / z.norm(dim=-1, keepdim=True)
        z_inv = self.suppress(z)
        z_tilde = self.apply_residual(z_inv)
        concept_preds = z_tilde @ self.concept_embeddings.T
        cls_preds = self.classifier(concept_preds)
        # DDO 正交损失: 与 clip_cbm 同构 (方向过分类头 LN+Linear, |响应|.mean())
        reg = self.classifier[1:](self.domain_concept_projection.reshape(
            -1, self.domain_concept_projection.size(-1)))
        reg_loss = torch.abs(reg).mean()
        return concept_preds, cls_preds, reg_loss

    def view_consistency_loss(self, z_clean, z_aug):
        """跨视图概念一致性: ‖c(z̃_clean) − c(z̃_aug)‖² (概念响应空间, 冻结字典)。"""
        zc = self.apply_residual(self.suppress(z_clean))
        za = self.apply_residual(self.suppress(z_aug))
        c_c = zc @ self.concept_embeddings.T
        c_a = za @ self.concept_embeddings.T
        return (c_c - c_a).pow(2).sum(-1).mean()



def self_test():
    """CPU 自测: Dual 保护投影数学性质 (float64, 与模型构造同精度) + 真实 CLIP 前向冒烟。"""
    ok = True
    torch.manual_seed(0)

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD  ") + name + (f"  [{detail}]" if detail else ""))

    D, k_q, k_b = 64, 6, 14
    # 投影基构造路径用 float64 (模型 orth_cols/set_protected_bases 同精度);
    # float32 数值误差 ~1e-7, 配 1e-10 判据必然误报 FAIL (v1 教训)。
    torch.manual_seed(0)
    Q = torch.linalg.qr(torch.randn(D, k_q, dtype=torch.float64), mode='reduced')[0]   # (D, k_q)
    B_raw = torch.randn(D, k_b, dtype=torch.float64)
    B_s = torch.linalg.qr(B_raw - Q @ (Q.T @ B_raw), mode='reduced')[0]  # ⊥ Q 的正交基

    # P = I − QQᵀ − B_s·B_sᵀ
    P = torch.eye(D, dtype=torch.float64) - Q @ Q.T - B_s @ B_s.T
    check("P 幂等 (P@P=P)", float((P @ P - P).abs().max()) < 1e-10)
    check("P 对称 (P=Pᵀ)", float((P - P.T).abs().max()) < 1e-10)
    check("Qᵀ·P = 0 (P 消除 Q 分量)", float((Q.T @ P).abs().max()) < 1e-10)
    check("B_sᵀ·P = 0 (P 消除 B_s 分量)", float((B_s.T @ P).abs().max()) < 1e-10)

    # 残差验证: f @ P 的 Q/B_s 分量为零
    f = torch.randn(D, dtype=torch.float64)
    res = f @ P
    check("残差 Q 分量 = 0", float((Q.T @ res).abs().max()) < 1e-10)
    check("残差 B_s 分量 = 0", float((B_s.T @ res).abs().max()) < 1e-10)
    check("残差 = f@Pᵀ@Pᵀ (幂等一致性)", float((res - f @ P.T @ P.T).abs().max()) < 1e-10)

    # 4×4 池化验证
    tok = torch.randn(2, 256, 8)
    pooled = tok.reshape(2, 4, 4, 4, 4, 8).mean(dim=(3, 4)).reshape(2, 16, 8)
    check("4×4 池化形状正确", pooled.shape == (2, 16, 8))
    check("4×4 池化均值保持", abs(float(pooled[0].mean()) - float(tok[0].mean())) < 1e-6)

    # 逐概念空间 softmax → κ = 1 − H/log(256)
    sc = torch.randn(256, 32) * 3
    P_k = torch.softmax(sc / 0.05, dim=0)                       # (256, 32) 逐概念
    H = -(P_k * (P_k + 1e-12).log()).sum(0) / math.log(256)     # (32,) 逐概念熵
    kappa = 1 - H                                               # (32,) 逐概念 κ
    check("κ 在 [0,1] 内", float(kappa.min()) >= 0 and float(kappa.max()) <= 1)
    print(f"  [κ 分布: min={float(kappa.min()):.3f} median={float(kappa.median()):.3f} max={float(kappa.max()):.3f}]")

    # 真实 CLIP 前向冒烟: 覆盖 forward (concept/logits/reg 形状) + dual 受保护路径
    # (v1 的 forward 引用不存在的 cls_head, 数学性质测试抓不住 —— 此测试专防这类断线)
    ckpt = os.path.join("clip_weights", "ViT-L-14.pt")
    if os.path.exists(ckpt):
        try:
            from types import SimpleNamespace
            args = SimpleNamespace(device="cpu", CLIP_type=os.path.abspath(ckpt))
            model = SRDAPlusCBM(args, class_names=["dog", "cat"],
                                concept_names=["has fur", "has wheels", "is red"],
                                domain_diffs=torch.randn(8, 2, 768),
                                tau=0.8, srda_residual="dual_protected", srda_rank=8)
            Q768 = torch.linalg.qr(torch.randn(768, 5, dtype=torch.float64),
                                   mode='reduced')[0].float()
            model.set_protected_bases(Q768)
            model.eval()
            with torch.no_grad():
                concept, cls_preds, reg = model(torch.randn(2, 3, 224, 224))
            check("forward: concept 形状 (B,K)", tuple(concept.shape) == (2, 3),
                  str(tuple(concept.shape)))
            check("forward: cls 形状 (B,n_cls)", tuple(cls_preds.shape) == (2, 2),
                  str(tuple(cls_preds.shape)))
            check("forward: reg 标量且有限", reg.dim() == 0 and float(reg.abs()) < 1e6,
                  f"reg={float(reg):.4f}")
            with torch.no_grad():
                lv = model.view_consistency_loss(torch.randn(2, 768), torch.randn(2, 768))
            check("view_consistency 标量", lv.dim() == 0, f"lv={float(lv):.4f}")
            check("dual 投影基已注册", hasattr(model, "_res_proj"))
            Qq = model._q_basis
            res_d = torch.randn(4, 768) @ model._res_proj
            check("dual 残差 Q 分量 = 0 (模型类, fp32)", float((Qq.T @ res_d.T).abs().max()) < 1e-5)
            model_q = SRDAPlusCBM(args, class_names=["dog", "cat"],
                                  concept_names=["has fur", "has wheels", "is red"],
                                  domain_diffs=torch.randn(8, 2, 768),
                                  tau=0.8, srda_residual="q_protected", srda_rank=8)
            model_q.set_protected_bases(Q768)
            with torch.no_grad():
                _, cls_q, _ = model_q(torch.randn(2, 3, 224, 224))
            check("q_protected: b_safe=0 且 forward 可用 (外审 d1a67d7 修复)",
                  model_q.dual_dims["b_safe"] == 0 and tuple(cls_q.shape) == (2, 2))
        except Exception as e:                                 # noqa: BLE001
            check("真实前向冒烟", False, repr(e))
    else:
        print("  SKIP 真实前向冒烟 (未找到 clip_weights/ViT-L-14.pt)")

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(self_test())
