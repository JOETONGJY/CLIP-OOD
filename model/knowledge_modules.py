"""第四章 · 源域训练集知识利用模块 (V3, 外审 b9a0d28 代码审查修正版)

V2.2.1 修正指令全部落地 (全 ASCII 标识符):
  P0-B CDG: M=8 固定; M/2 组独立噪声 ±对称构造 M 个原型; 低秩尺度 sqrt(clamp(λ−σ_c²,0));
            后验 log_softmax(z @ mu_hat.T / tau_s, dim=-1); tau_s=1.0 / tau_p=0.07 固定不学习;
            训练与推理共用同一固定对称原型库 ⇒ 完全确定性
  P0-C VTJ: 补齐 _fuse(): K = Norm(sigmoid(a)·p_c + (1−sigmoid(a))·t_c), a 可获取非零梯度
  P0-D 参数: RefinementMLP bias=True (74,528); W2 weight+bias 均零初始化; Identity 零参数
            不注册精炼网络; 无知识容量对照 768→48→768 = 75,312
统一约定:
  - 所有模块 identity-preserving: W2 零初始化 ⇒ 初始 z'=z (门控 g=σ(-4)≈0.018 不破坏恒等)
  - 全部推理无标签 (类别隶属由检索/后验注意力隐式表达), 不使用真实 y
  - 知识库一次性构建后冻结 (register_buffer)
参数量 (模块级): CDG 75,296 / MPG 75,296 / VTJ 75,297 / Identity 0 / 容量对照 75,312
"""
import torch
import torch.nn as nn


def spherical_kmeans(feats, K, seed=0, iters=50, stats=None):
    """球面 k-means (L2 归一化特征 + 余弦分配)。feats: (N, D) 已归一化。返回 (K, D) 中心。
    N < K 时 raise (不允许静默产生无支撑聚类)。stats 传入 dict 时回填审计:
    {"reinit_count": 空簇重初始化次数}。"""
    N = feats.size(0)
    if N < K:
        raise ValueError(f"spherical_kmeans: N={N} < K={K}")
    g = torch.Generator().manual_seed(int(seed))
    idx = torch.randperm(N, generator=g)[:K]
    centers = feats[idx].clone()
    reinit = 0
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
                reinit += 1
        shift = float((new_centers - centers).norm())
        centers = new_centers
        if shift < 1e-6:
            break
    if stats is not None:
        stats["reinit_count"] = reinit
    return centers


class RefinementMLP(nn.Module):
    """门控残差精炼 MLP (A/B/C 共用): [z; q−z] 1536→32→768 带 bias = 74,528 参数 (批准配置)。
    identity-preserving: W2 weight+bias 零初始化 ⇒ 初始 z' = z; 门控 g=σ(g0) 逐通道,
    g0 负偏置 -4 → g≈0.018 (训练可学习)。gate_init 可调 (§2v 解除静音消融: -2,
    外审批准; 其余结构/超参一律不动)。"""

    def __init__(self, dim=768, bottleneck=32, gate_init=-4.0):
        super().__init__()
        self.W1 = nn.Linear(dim * 2, bottleneck)                # bias=True (批准配置)
        self.W2 = nn.Linear(bottleneck, dim)                    # bias=True
        nn.init.normal_(self.W1.weight, std=0.01)
        nn.init.zeros_(self.W1.bias)
        nn.init.zeros_(self.W2.weight)                          # W2 weight+bias 均置零
        nn.init.zeros_(self.W2.bias)
        self.g0 = nn.Parameter(torch.full((dim,), float(gate_init)))

    def forward(self, z, q):
        g = torch.sigmoid(self.g0)
        h = torch.nn.functional.gelu(self.W1(torch.cat([z, q - z], dim=-1)))
        return z + g * self.W2(h)


class CapacityControlMLP(nn.Module):
    """无知识容量对照臂主体: 768→48→768 带 bias = 74,544 + 门控 768 = 75,312 参数
    (≈ A/B 的 75,296, 差 16; 输入仅 z, 无知识库)。W2 零初始化 ⇒ 初始 z'=z。
    gate_init 与 RefinementMLP 同规则 (§2v 解除静音消融传 -2)。"""

    def __init__(self, dim=768, bottleneck=48, gate_init=-4.0):
        super().__init__()
        self.W1 = nn.Linear(dim, bottleneck)
        self.W2 = nn.Linear(bottleneck, dim)
        nn.init.normal_(self.W1.weight, std=0.01)
        nn.init.zeros_(self.W1.bias)
        nn.init.zeros_(self.W2.weight)
        nn.init.zeros_(self.W2.bias)
        self.g0 = nn.Parameter(torch.full((dim,), float(gate_init)))

    def forward(self, z):
        g = torch.sigmoid(self.g0)
        return z + g * self.W2(torch.nn.functional.gelu(self.W1(z)))


class KnowledgeModuleBase(nn.Module):
    """统一接口: z (B,768) → (z', q)。refine_backed=True 的子类经门控残差精炼;
    Identity/容量对照不注册精炼网络 (参数量精确受控)。"""

    refine_backed = True

    def __init__(self, dim=768, gate_init=-4.0):
        super().__init__()
        self.dim = dim
        if self.refine_backed:
            self.refine = RefinementMLP(dim, gate_init=gate_init)

    def _knowledge(self, z):
        raise NotImplementedError

    def forward(self, z):
        q = self._knowledge(z)
        return self.refine(z, q), q

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class IdentityKnowledge(KnowledgeModuleBase):
    """恒等基准: z' = z, 零新增参数 (不注册任何精炼网络, 外审 P0-D)。"""

    refine_backed = False

    def _knowledge(self, z):
        return torch.zeros_like(z)

    def forward(self, z):
        return z, torch.zeros_like(z)


class CapacityControlKnowledge(KnowledgeModuleBase):
    """无知识容量对照: z' = z + g·W2 GELU(W1 z), 无知识库输入 (75,312 参数)。"""

    refine_backed = False

    def __init__(self, dim=768, gate_init=-4.0):
        super().__init__(dim)
        self.mlp = CapacityControlMLP(dim, gate_init=gate_init)

    def _knowledge(self, z):
        return torch.zeros_like(z)

    def forward(self, z):
        return self.mlp(z), torch.zeros_like(z)


class CDGKnowledge(KnowledgeModuleBase):
    """候选 A · 类别条件分布引导 (V2.2.1 外审修正版)。

    知识库 (初始化一次构建, 冻结): 每类 M=8 个对称采样原型 (M/2 组 ±配对)
      p_{c,±m} = mu_c ± U_c·sqrt(clamp(λ_{c,j}−σ_c²,0))·eps_{c,m} ± σ_c·eps0_{c,m}
      eps ~ N(0,I_r), eps0 ~ N(0,I_768), 初始化种子固定 ⇒ 训练与推理同一固定库 (确定性)
    前向:
      后验  log_softmax(z @ mu_hat.T / tau_s, dim=-1)     # tau_s=1.0 固定
      检索  softmax(z @ P_bank.T / tau_p + log后验复制)   # tau_p=0.07 固定
      聚合  q = w @ P_bank → 门控残差精炼
    无可学习温度 (V2.2.1); 模块参数 = 精炼 74,528 + 门控 768 = 75,296。
    """

    def __init__(self, class_means, lowrank_U, lowrank_L, sigma_c,
                 dim=768, M=8, tau_s=1.0, tau_p=0.07, bank_seed=42, gate_init=-4.0):
        super().__init__(dim, gate_init=gate_init)
        C, r = lowrank_U.size(0), lowrank_U.size(-1)
        if M % 2 != 0 or M < 2:
            raise ValueError(f"CDG 要求 M 为偶数且 ≥2 (实际 M={M})")
        self.M, self.tau_s, self.tau_p = int(M), float(tau_s), float(tau_p)
        cm = class_means.float()
        self.register_buffer("mu", cm)                           # 采样中心 (原始均值)
        self.register_buffer("mu_hat",
                             cm / cm.norm(dim=-1, keepdim=True).clamp_min(1e-8))  # 后验查询方向
        self.register_buffer("U", lowrank_U.float())             # (C, 768, r)
        self.register_buffer("eigvals", lowrank_L.float())       # (C, r) 全谱特征值
        self.register_buffer("sigma", sigma_c.float())           # (C,) 尾部各向同性 std
        half = self.M // 2
        g = torch.Generator().manual_seed(int(bank_seed))
        eps = torch.randn(C, half, r, generator=g)
        eps0 = torch.randn(C, half, dim, generator=g)
        # 低秩尺度: sqrt(clamp(λ_j − σ_c², 0)) —— self.sigma 存的是标准差 (bank 端
        # sigma_c = sqrt(尾部特征值均值)), 平方后方为设计定义的各向同性残差方差 σ_c²
        scale = torch.clamp(self.eigvals - self.sigma.square().unsqueeze(-1),
                            min=0).sqrt()                    # (C, r)
        pert = torch.einsum("cwr,cmr->cmw", self.U,
                            scale.unsqueeze(1) * eps)            # (C, M/2, 768)
        isor = self.sigma.view(C, 1, 1) * eps0
        p_pos = cm.unsqueeze(1) + pert + isor
        p_neg = cm.unsqueeze(1) - pert - isor                    # ± 对称配对 → M 个原型
        p_all = torch.cat([p_pos, p_neg], dim=1).reshape(C * self.M, -1)
        p_all = p_all / p_all.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("P_bank", p_all)                    # (C*M, 768) 冻结

    def _knowledge(self, z):
        log_post = torch.log_softmax(z @ self.mu_hat.T / self.tau_s, dim=-1)   # (B, C)
        sims = z @ self.P_bank.T / self.tau_p                                    # (B, C*M)
        lp_exp = log_post.repeat_interleave(self.M, dim=1)                       # (B, C*M)
        w = torch.softmax(sims + lp_exp, dim=-1)
        return w @ self.P_bank                                                   # (B, 768)


class MPGKnowledge(KnowledgeModuleBase):
    """候选 B · 类别多原型引导 (球面 k-means 多原型库, 库外部构建传入)。
    全库余弦注意力检索 (无标签); tau 固定 0.07; 参数 = 75,296。"""

    def __init__(self, prototypes, dim=768, tau=0.07, gate_init=-4.0):
        super().__init__(dim, gate_init=gate_init)
        P = prototypes.float()
        P = P / P.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("P", P)                             # (C*K, 768) 冻结
        self.tau = float(tau)

    def _knowledge(self, z):
        a = torch.softmax(z @ self.P.T / self.tau, dim=-1)       # (B, C*K)
        return a @ self.P                                        # (B, 768)


class VTJKnowledge(KnowledgeModuleBase):
    """候选 C · 视觉-文本联合语义引导 (V2.2.1 补 _fuse)。
    k_c = Norm(sigmoid(a)·Norm(p_c) + (1−sigmoid(a))·Norm(t_c)), a 可学习标量 (init 0 → α=0.5)。
    a 经检索 softmax 获得 non-trivial 梯度 (验收 T4); 参数 = 75,297。"""

    def __init__(self, visual_prototypes, text_embeddings, dim=768, tau=0.07,
                 gate_init=-4.0):
        super().__init__(dim, gate_init=gate_init)
        self.a = nn.Parameter(torch.tensor(0.0))
        p = visual_prototypes.float()
        p = p / p.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        t = text_embeddings.float()
        t = t / t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("p_c", p)
        self.register_buffer("t_c", t)
        self.tau = float(tau)

    def _fuse(self):
        alpha = torch.sigmoid(self.a)
        k = alpha * self.p_c + (1.0 - alpha) * self.t_c
        return k / k.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    def _knowledge(self, z):
        K = self._fuse()                                         # (C, 768)
        a_r = torch.softmax(z @ K.T / self.tau, dim=-1)          # (B, C)
        return a_r @ K                                           # (B, 768)


_KNOWLEDGE_CLS = {"identity": IdentityKnowledge, "cdg": CDGKnowledge,
                  "mpg": MPGKnowledge, "vtj": VTJKnowledge,
                  "capacity": CapacityControlKnowledge}


def build_knowledge_module(kind, dim=768, gate_init=-4.0, **kwargs):
    """工厂: kind ∈ {identity, cdg, mpg, vtj, capacity}。kwargs 按类型分发。
    gate_init 仅作用于含精炼网络/容量 MLP 的模块 (§2v 解除静音消融: -2)。"""
    if kind not in _KNOWLEDGE_CLS:
        raise ValueError(f"未知知识模块类型: {kind} (可选 {sorted(_KNOWLEDGE_CLS)})")
    if kind == "cdg":
        return CDGKnowledge(class_means=kwargs["class_means"],
                            lowrank_U=kwargs["lowrank_U"],
                            lowrank_L=kwargs["lowrank_L"],
                            sigma_c=kwargs["sigma_c"], dim=dim, gate_init=gate_init)
    if kind == "mpg":
        return MPGKnowledge(prototypes=kwargs["prototypes"], dim=dim, gate_init=gate_init)
    if kind == "vtj":
        return VTJKnowledge(visual_prototypes=kwargs["visual_prototypes"],
                            text_embeddings=kwargs["text_embeddings"], dim=dim,
                            gate_init=gate_init)
    if kind == "capacity":
        return CapacityControlKnowledge(dim, gate_init=gate_init)
    return IdentityKnowledge(dim)
