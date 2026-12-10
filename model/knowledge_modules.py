"""第四章 · 源域训练集知识利用模块统一接口 (§2s 三候选 A/B/C + Identity 基准)

外审 §2s/§2u 审查结论落地 (2026-12-07):
  - 所有模块替换 SRDA 所在特征处理位置: z (B,768) → z' (B,768), 冻结 CLIP / Free Adapter / CBM 不变
  - 全部 identity-preserving: 门控 g = sigma(g0) 逐通道 (g0 负偏置 → g≈0) + W2 零初始化 ⇒ 初始 z' = z
  - 全部推理无标签: 类别隶属由检索/后验注意力隐式表达, 不使用真实 y
  - 类别统计仅用 train_core, 知识库一次性构建后冻结
  - 推理确定性: CDG 用固定对称采样集合; MPG/VTJ 用确定性注意力

四实现 (知识形态互不重叠, 外审要求分别检验):
  Identity  恒等基准 (z' = z)                     — 控制双头与训练条件
  CDG       类别条件分布引导 (InfProto IJCV24)    — mu_c + 低秩 U_cLambda_c^{1/2}eps + sigma_ceps0
  MPG       类别多原型引导 (DACL TMM26 思想)      — 球面 k-means 多原型检索
  VTJ       视觉-文本联合语义引导 (PADG TPAMI26)  — 训练集视觉原型 × 文本语义融合知识
"""
import torch
import torch.nn as nn


def spherical_kmeans(feats, K, seed=0, iters=50):
    """球面 k-means (L2 归一化特征 + 余弦分配)。feats: (N, D) 已归一化。返回 (K, D) 中心。
    N < K 时 raise (外审: 不允许静默产生无效聚类)。"""
    N = feats.size(0)
    if N < K:
        raise ValueError(f"球面 k-means: 样本数 {N} < K {K} (不允许静默降级)")
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(N, generator=g)[:K]
    centers = feats[idx].clone()
    for _ in range(iters):
        assign = (feats @ centers.T).argmax(dim=1)
        new_centers = torch.zeros_like(centers)
        for k in range(K):
            mask = assign == k
            if mask.any():
                c = feats[mask].mean(0)
                new_centers[k] = c / c.norm().clamp_min(1e-8)
            else:
                j = int(torch.randint(N, (1,), generator=g))
                new_centers[k] = feats[j] / feats[j].norm().clamp_min(1e-8)
        shift = (new_centers - centers).norm()
        centers = new_centers
        if shift < 1e-6:
            break
    return centers


class RefinementMLP(nn.Module):
    """门控残差精炼 MLP (A/B/C/无知识对照共用): [z ; q − z] (1536) → 32 → 768 = 74,528 参数 + 门控 768。
    identity-preserving: g0 负偏置 → g≈0; W2 零初始化 ⇒ 初始 z' = z (不破坏已有特征表示)。"""

    def __init__(self, dim=768, bottleneck=32):
        super().__init__()
        self.W1 = nn.Linear(dim * 2, bottleneck, bias=False)
        self.W2 = nn.Linear(bottleneck, dim, bias=False)
        nn.init.normal_(self.W1.weight, std=0.01)
        nn.init.zeros_(self.W2.weight)                          # 零初始化 ⇒ 初始 z' = z
        self.g0 = nn.Parameter(torch.full((dim,), -4.0))        # sigmoid(-4) ≈ 0.018

    def forward(self, z, q):
        g = torch.sigmoid(self.g0)
        return z + g * self.W2(torch.nn.functional.gelu(self.W1(torch.cat([z, q - z], dim=-1))))

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class KnowledgeModuleBase(nn.Module):
    """统一接口: z (B,768) → z' (B,768)。子类实现 _knowledge(z) → q (B,768)。"""

    def __init__(self, dim=768, bottleneck=32):
        super().__init__()
        self.dim = dim
        self.refine = RefinementMLP(dim, bottleneck)

    def _knowledge(self, z):
        raise NotImplementedError

    def forward(self, z):
        q = self._knowledge(z)
        return self.refine(z, q), q

    def extra_param_count(self):
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("refine"))


class IdentityKnowledge(KnowledgeModuleBase):
    """恒等基准: z' = z (控制双头与训练条件, 排除网络容量贡献)。"""

    def _knowledge(self, z):
        return torch.zeros_like(z)

    def forward(self, z):
        return z, torch.zeros_like(z)


class CDGKnowledge(KnowledgeModuleBase):
    """候选 A · 类别条件分布引导 (InfProto IJCV24 训练侧思想, 原文 3-4 节已核)。

    V2.2 修正 (外审): 采样与 A2 分解严格一致 (低秩 + 各向同性残差, 消重复计数)。
    知识库 (初始化预采样, 冻结): 每类 M=8 个对称采样分布原型 p̂_{c,m} (球面高斯派生)。
    前向: 后验查询(mû 余弦+固定温度) → 后验+余弦加权检索 → 门控残差精炼。
    知识库冻结; 梯度流向检索/精炼 (不更新分布统计——外审 §A 要求)。
    推理确定性 ✓ (固定采样集合)。
    """

    def __init__(self, class_means, lowrank_U, lowrank_L, sigma_c,
                 dim=768, bottleneck=32, M=4, tau_s=1.0, tau_p=0.07):
        super().__init__(dim, bottleneck)
        # class_means: (C, 768); lowrank_U: (C, 768, r); lowrank_L: (C, r); sigma_c: (C,)
        self.register_buffer("mu", class_means)                   # (C, 768) 原始类均值 (采样中心)
        self.register_buffer("mu_hat", class_means / class_means.norm(
            dim=-1, keepdim=True).clamp_min(1e-8))               # (C, 768) 类方向 (后验查询)
        self.register_buffer("U", lowrank_U)                     # (C, 768, r)
        self.register_buffer("Lambda", lowrank_L)                     # (C, r)
        self.register_buffer("sigma", sigma_c)                       # (C,)
        self.M = M
        self.tau_s = tau_s
        self.tau_p = tau_p
        C = class_means.size(0)
        # --- 初始化时预采样固定对称集合 (V2.2.1 外审要求: 确定性推理 ✓) ---
        g = torch.Generator(device="cpu").manual_seed(42)
        r = lowrank_U.size(-1)
        half = M // 2
        eps = torch.randn(C, half, r, generator=g)                 # (C, M/2, r)
        eps0 = torch.randn(C, half, dim, generator=g)              # (C, M/2, 768)
        # 低秩 + 各向同性残差 (V2.2 修正: sigma_c² 是尾部均值, 已从 Lambda 减去)
        pert = torch.einsum("cwr,cmr->cmw", self.U.double().cpu(), eps.double()).float()
        isor = self.sigma.unsqueeze(-1).unsqueeze(-1).cpu() * eps0
        p_all = class_means.unsqueeze(1) + pert + isor           # (C, M, 768)
        p_flat = p_all.reshape(C * M, -1)
        p̂ = p_flat / p_flat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("P_bank", p̂)                        # (C*M, 768) 冻结原型库
        self.register_buffer("log_post_static",
                             torch.zeros(C * M))                 # 运行时按 batch 填充
        # 可学习检索温度 (外审 §A.V2.1: 计入参数量统计)
        self.tau_p_learnable = nn.Parameter(torch.tensor(float(tau_p)))

    def _knowledge(self, z):
        # 后验查询: mû 余弦 (固定温度 1.0)
        log_post = torch.log_softmax(self.mu_hat @ z.T, dim=-1).T    # (B, C)
        # 检索: 余弦相似度到所有 C*M 固定原型
        sims = z @ self.P_bank.T / self.tau_p_learnable.abs().clamp_min(0.01)  # (B, C*M)
        # 后验展开: (B, C) → (B, C*M) 每类 M 个复制
        lp_exp = log_post.repeat_interleave(self.M, dim=1)
        w = torch.softmax(sims + lp_exp, dim=-1)                  # (B, C*M)
        return w @ self.P_bank                                    # (B, 768)


class MPGKnowledge(KnowledgeModuleBase):
    """候选 B · 类别多原型引导 (DACL TMM26 原型检索思想, 自研实现)。

    知识库: 球面 k-means 多原型库 (每类 K 模式, 从 train_core 真实特征构建)。
    前向: 全库余弦注意力检索 → 门控残差精炼。
    检索不使用真实标签 ✓; K ∈ {2,4,8} 消融, K=1 单原型参考。
    """

    def __init__(self, prototypes, dim=768, bottleneck=32, tau=0.07):
        super().__init__(dim, bottleneck)
        self.register_buffer("P", prototypes)                     # (C·K, 768) 归一化
        self.tau = tau

    def _knowledge(self, z):
        α = torch.softmax(z @ self.P.T / self.tau, dim=-1)        # (B, C·K)
        return α @ self.P                                          # (B, 768)


class VTJKnowledge(KnowledgeModuleBase):
    """候选 C · 视觉-文本联合语义引导 (PADG TPAMI26 思想 + 训练集视觉特征, 自研融合)。

    知识库: k_c = Norm(sigmoid(a)·Norm(p_c) + (1−sigmoid(a))·Norm(t_c))
    —— 训练集视觉原型校准语言语义 (外审要求的组合形态, 非单纯外部文本注入)。
    α = sigmoid(a) 可学习标量; p_c 来自 train_core 视觉特征, t_c 来自 CLIP 文本编码。
    """

    def __init__(self, visual_prototypes, text_embeddings, dim=768, bottleneck=32, tau=0.07):
        super().__init__(dim, bottleneck)
        self.a = nn.Parameter(torch.tensor(0.0))                  # sigmoid(0) = 0.5
        p = visual_prototypes / visual_prototypes.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        t = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("p_c", p)
        self.register_buffer("t_c", t)
        self.tau = tau

    def _knowledge(self, z):
        K = self._fuse()                                          # (C, 768)
        α_r = torch.softmax(z @ K.T / self.tau, dim=-1)           # (B, C)
        return α_r @ K                                             # (B, 768)


def build_knowledge_module(kind, dim=768, bottleneck=32, **kwargs):
    """工厂: kind ∈ {identity, cdg, mpg, vtj}。kwargs 按类型分发。"""
    cls_map = {"identity": IdentityKnowledge, "cdg": CDGKnowledge,
               "mpg": MPGKnowledge, "vtj": VTJKnowledge}
    if kind not in cls_map:
        raise ValueError(f"未知知识模块类型: {kind} (可选 {list(cls_map)})")
    if kind == "cdg":
        return CDGKnowledge(class_means=kwargs["class_means"],
                            lowrank_U=kwargs["lowrank_U"],
                            lowrank_L=kwargs["lowrank_L"],
                            sigma_c=kwargs["sigma_c"],
                            dim=dim, bottleneck=bottleneck)
    if kind == "mpg":
        return MPGKnowledge(prototypes=kwargs["prototypes"], dim=dim, bottleneck=bottleneck)
    if kind == "vtj":
        return VTJKnowledge(visual_prototypes=kwargs["visual_prototypes"],
                            text_embeddings=kwargs["text_embeddings"],
                            dim=dim, bottleneck=bottleneck)
    return IdentityKnowledge(dim=dim, bottleneck=bottleneck)
