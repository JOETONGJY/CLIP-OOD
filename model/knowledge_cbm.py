"""第四章 · 知识利用 CBM (V3): 继承 clip_cbm_subspace (headonly) 的最小扩展

外审 P0-A/P0-E 落地:
  - 基类 ch4_mode='headonly' ⇒ 双头均含 Flatten+LayerNorm+Linear, DDO [1:] 含 LayerNorm,
    等权双头正则/冻结 E/域概念投影全部继承 (不再独立重写, 消除结构偏差)
  - 不变分支: z → knowledge(z) → Free Adapter (复用 ProtectedLowRankAdapter free 变体,
    含 GELU/残差, up 零初始化) → E → inv 头; 原始分支: z → E → ori 头 (直接读 z)
  - SRDA 全部移除: headonly 下 domain_basis=None, γ≡0, 无 ΔB/anchor/visual
  - 守卫: 仅支持 weight_mode='none', cal_rank=0, ddo_proj_suppressed=False (方法位置独立)

接入方式 (与 clip_cbm_ddo_adapter 同款换型): 基类以 clip_cbm_subspace headonly 构造后,
model.__class__ = clip_cbm_knowledge, 再调 knowledge_setup(...) (须在优化器创建前,
且 VTJ 需真实 CLIP encode_text ⇒ 在 _IdentityEncoder 替换之前)。
"""
import clip

import torch

from model.adapter import ProtectedLowRankAdapter
from model.cbm_models import clip_cbm_subspace
from model.knowledge_modules import build_knowledge_module, _KNOWLEDGE_CLS


class clip_cbm_knowledge(clip_cbm_subspace):
    """第四章知识利用模型 (V3): headonly 双头 + 知识模块 + Free Adapter, 无 SRDA。"""

    KNOWLEDGE_TYPES = tuple(sorted(_KNOWLEDGE_CLS))

    def knowledge_setup(self, knowledge_type, knowledge_kwargs=None,
                        adapter_rank=32, adapter_seed=0, gate_init=-4.0):
        """换型后调用: 注册知识模块 + Free Adapter (须在 _init_optimizer 之前)。
        gate_init 透传精炼门控初始值 (§2v 解除静音消融: -2; 默认 -4 = K14 行为)。"""
        if self.ch4_mode != "headonly":
            raise ValueError(f"clip_cbm_knowledge 需 ch4_mode='headonly' (实际 {self.ch4_mode})")
        if self.c3_weight_mode != "none":
            raise ValueError("知识臂仅支持 weight_mode='none' (公共训练条件)")
        if getattr(self, "cal_rank", 0) > 0:
            raise ValueError("知识臂不支持 P4 概念校准 (与知识模块位置冲突)")
        if self.ddo_proj_suppressed:
            raise ValueError("知识臂不支持 ddo_proj_suppressed (headonly 无抑制基)")
        if knowledge_type not in self.KNOWLEDGE_TYPES:
            raise ValueError(f"未知知识类型 {knowledge_type} (可选 {self.KNOWLEDGE_TYPES})")
        self.knowledge_type = knowledge_type
        D = int(self.concept_embeddings.size(1))                 # 视觉特征维 (ViT-L/14 = 768)
        self.knowledge = build_knowledge_module(knowledge_type, dim=D, gate_init=gate_init,
                                                **(knowledge_kwargs or {}))
        self.knowledge.to(self.device)
        self.adapter = ProtectedLowRankAdapter(D, rank=int(adapter_rank),
                                               variant="free", seed=int(adapter_seed))
        self.adapter.to(self.device)
        n_k = sum(p.numel() for p in self.knowledge.parameters())
        n_a = sum(p.numel() for p in self.adapter.parameters())
        n_bank = sum(b.numel() for b in self.knowledge.buffers())
        print(f"[knowledge] type={knowledge_type} 模块参数 {n_k:,} (含门控) | "
              f"Free Adapter {n_a:,} | 知识库 buffer {n_bank:,}")

    def forward(self, images):
        # 与父类 headonly shared+dual 路径逐行镜像, 唯一差异 = 不变分支插入 knowledge + adapter
        visual_features = self.clip_model.encode_image(images).float()
        z = visual_features / visual_features.norm(dim=-1, keepdim=True)
        E_eff = self._effective_E()                              # cal_rank=0 → 冻结 E

        # 原始分支: z → E → ori 头 (直接读原始 z, 辅助监督)
        concept_ori = z @ E_eff.T
        logits_ori = self.classifier(concept_ori)

        # 不变分支: knowledge(z) → Free Adapter → E → inv 头 (测试主输出)
        z_k, _ = self.knowledge(z)
        z_a, r = self.adapter(z_k)
        self._last_adapter_res_norm = float(r.norm(dim=-1).mean().detach())
        concept_inv = z_a @ E_eff.T
        logits_inv = self.inv_classifier(concept_inv)

        # DDO 等权双头 L1 正则 (与父类 headonly shared+dual 完全一致; abs 逐头施加)
        ddo_proj = self._domain_projection(E_eff)
        regularizer = torch.abs(self.classifier[1:](ddo_proj))
        regularizer = regularizer + self.eta_ddo_inv * torch.abs(
            self.inv_classifier[1:](self._ddo_proj_for_inv(E_eff)))
        self._reg_unweighted = regularizer.detach()

        return concept_inv, (logits_ori, logits_inv), regularizer

    @torch.no_grad()
    def encode_class_text(self, class_names):
        """真实 CLIP 类名文本编码 (VTJ t_c 用; 须在 _IdentityEncoder 替换前调用)。"""
        texts = clip.tokenize(list(class_names)).to(self.device)
        emb = self.clip_model.encode_text(texts).float()
        return emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
