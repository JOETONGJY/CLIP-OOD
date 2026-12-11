"""第四章 · 知识利用概念瓶颈模型 (SRDA+Free 定型主方法 + I7ddo/DDO+Free 基线 + Identity/A/B/C 候选)

外审 V2.2.1 实现规范 (2026-12-07):
  - 双头结构: ori 头直接读 z (原始分支); inv 头经知识模块 + Free Adapter + E (不变分支)
  - SRDA 移除后不保留: ΔB, γ, B_safe, L_anchor(0.1), L_visual(0.1) —— 如实清点
  - 公共损失: CE^ori(1.0) + CE^inv(1.0) + DDO 等权双头 L1(α=1.0) + CE^aug(0.5)
  - 公共关闭: beta=0, cons_weight=0, cal_rank=0, ddo_proj_suppressed=False, weight_mode=none, ddo_norm=l1
  - Free Adapter: rank=32, W_up 零初始化 (不修改)
  - 知识模块 (七选一): identity / cdg / mpg / vtj (model/knowledge_modules.py)
  - 全部推理无标签 ✓

与 clip_cbm_orth (I0 基线) 的差异: 无 domain_basis/delta_B/gamma/B_safe (SRDA 移除),
有知识模块 + Free Adapter + 增强视图 CE (新增项)。
与 clip_cbm_ddo_adapter (I7ddo) 的差异: 同为无 SRDA, I7ddo 无知识模块 (恒等替换), I0 无 Adapter。
"""
import torch
import torch.nn as nn


class KnowledgeCBM(nn.Module):
    """知识利用概念瓶颈模型 (双头 + DDO + 知识模块 + Free Adapter, 无 SRDA)。

    forward 返回 (concept_preds, cls_preds, regularizer) —— 与 clip_cbm_orth 接口兼容,
    可经 CachedTrainingSession.__class__ 换型模式接入 main_cached 训练管线。
    cls_preds: 双头模式返回 (logits_ori, logits_inv)。
    """

    def __init__(self, args, class_names, concept_names, domain_diffs,
                 knowledge_type="identity", knowledge_kwargs=None,
                 adapter_rank=32, num_classes=None):
        super().__init__()
        self.device = args.device
        self.class_names = list(class_names)
        self.concept_names = list(concept_names)
        self.knowledge_type = knowledge_type
        self.knowledge_kwargs = dict(knowledge_kwargs or {})
        n_cls = num_classes or len(class_names)
        K = len(concept_names)
        D = 768

        # --- 概念字典 E (冻结 buffer, 外部注入) ---
        concept_E = torch.zeros(K, D)
        self.register_buffer("concept_embeddings", concept_E)
        # --- DDO 域描述符概念投影 (冻结 buffer, 外部注入) ---
        n_dcp = domain_diffs.reshape(-1, D).size(0)
        dcp = torch.zeros(n_dcp, K)
        self.register_buffer("domain_concept_projection", dcp)

        # --- 双头分类器 (ori: z→E→head; inv: z'→E→head) ---
        self.classifier = nn.Sequential(
            nn.LayerNorm(K), nn.Linear(K, n_cls))
        self.inv_classifier = nn.Sequential(
            nn.LayerNorm(K), nn.Linear(K, n_cls))

        # --- 知识模块 (SRDA 位置替换) ---
        from model.knowledge_modules import build_knowledge_module
        kw = dict(knowledge_kwargs or {})
        if knowledge_type == "cdg":
            self.knowledge = build_knowledge_module(
                "cdg", dim=D, bottleneck=32,
                class_means=kw["class_means"],
                lowrank_U=kw["lowrank_U"],
                lowrank_L=kw["lowrank_L"],
                sigma_c=kw["sigma_c"])
        elif knowledge_type == "mpg":
            self.knowledge = build_knowledge_module(
                "mpg", dim=D, bottleneck=32,
                prototypes=kw["prototypes"])
        elif knowledge_type == "vtj":
            self.knowledge = build_knowledge_module(
                "vtj", dim=D, bottleneck=32,
                visual_prototypes=kw["visual_prototypes"],
                text_embeddings=kw["text_embeddings"])
        else:
            from model.knowledge_modules import IdentityKnowledge
            self.knowledge = IdentityKnowledge(dim=D, bottleneck=32)
        self.knowledge.to(self.device)

        # --- Free Adapter (rank 32, W_up 零初始化) ---
        self.adapter_down = nn.Linear(D, adapter_rank, bias=False)
        self.adapter_up = nn.Linear(adapter_rank, D, bias=False)
        nn.init.normal_(self.adapter_down.weight, std=0.01)
        nn.init.zeros_(self.adapter_up.weight)                   # 零初始化 ⇒ 初始恒等

        # --- DDO 配置 ---
        self.eta_ddo_inv = 1.0
        self.ddo_proj_suppressed = False
        self.weight_mode = "none"

    def forward(self, images):
        """与 clip_cbm_orth 接口兼容: 返回 (concept_preds, cls_preds, regularizer)。"""
        visual_features = self.clip_model.encode_image(images).float()
        z = visual_features / visual_features.norm(dim=-1, keepdim=True)

        # 原始分支: z → E → ori 头
        concept_ori = z @ self.concept_embeddings.T
        logits_ori = self.classifier(concept_ori)

        # 不变分支: 知识模块(z) → Free Adapter → E → inv 头
        z_k, _ = self.knowledge(z)                               # (B, 768)
        z_a = self.adapter_up(self.adapter_down(z_k))            # Free Adapter
        concept_inv = z_a @ self.concept_embeddings.T
        logits_inv = self.inv_classifier(concept_inv)

        # DDO 等权双头 L1 正则 (dcp = domain_concept_projection, 冻结)
        regularizer = (self.classifier[1:](self.domain_concept_projection).abs().mean()
                       + self.inv_classifier[1:](self.domain_concept_projection).abs().mean())

        return concept_inv, (logits_ori, logits_inv), regularizer

    @torch.no_grad()
    def get_ddo_eq(self):
        """等权 DDO 评价指标 (与 clip_cbm_orth 同式)。"""
        return self.classifier[1:](self.domain_concept_projection).abs().mean()
