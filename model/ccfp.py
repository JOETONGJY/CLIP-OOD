"""CCFP V1 模块 + 换型模型 (外审公式级设计冻结版; commit 设计文档为 doc/第四章_CCFP_实现接口与数据事实报告.md 后续冻结)。

模块: 有界软 Mask (theta 可学习 768, m∈[0.5,1] 且逐样本均值恒 0.75) + 互补特征分解。
模型: clip_cbm_ccfp(clip_cbm_subspace) —— headonly 双头基座, CCFP 在不变分支,
      Free Adapter 原样接在后 (ProtectedLowRankAdapter free)。
辅助损失 (仅训练态): L = 0.5*L_suff + 1.0*L_pur 写入 self.ccfp_aux_loss,
      main.py 训练循环在 clean 前向后立即读取。
  L_suff = KL(sg[p(z)] || p(z')) —— p 用 ori 头计算但头参数 detach (仅 CCFP 输入进梯度);
  L_pur = 批内配对干预: z~_i = m_i*z_i + (1-m_i)*z_j (j=roll(i+1), 类别代理不同才有效),
          || sg[p(z'_i)] - p(Norm(z~_i)) ||_2^2 对有效对取均值。
三形态 (ccfp_type): insure_soft(b=0) / global(b=b_global) / classcond(b=p·b~_c, p=StopGrad(ori posterior))。
新增可学习参数恒 768 (theta)。先验 buffer 冻结 (b_global/b_class, checkpoint 覆盖 + SHA256 审计)。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.adapter import ProtectedLowRankAdapter
from model.cbm_models import clip_cbm_subspace


class CCFPModule(nn.Module):
    """有界软 Mask: u=tanh(theta+b), m=0.75+0.125*(u-mean_j u_j) ⇒ m∈[0.5,1], 逐样本均值恒 0.75。"""

    def __init__(self, dim=768):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(dim))          # 零初始化 (C1 ⇒ 初始恒等)

    def forward(self, z, b_vec):
        u = torch.tanh(self.theta + b_vec)
        m = 0.75 + 0.125 * (u - u.mean(dim=-1, keepdim=True))   # 逐样本均值恒 0.75
        z_keep = m * z
        z_aux = (1.0 - m) * z
        zn = z_keep / z_keep.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return zn, m, z_aux

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


class clip_cbm_ccfp(clip_cbm_subspace):
    """CCFP V1 换型模型 (Module1=CCFP 替换 SRDA 位置, Module2=Free Adapter 原样)。"""

    CCFP_TYPES = ("insure_soft", "global", "classcond")

    def ccfp_setup(self, ccfp_type, b_global=None, b_class=None,
                   lambda_suff=0.5, lambda_pur=1.0,
                   adapter_rank=32, adapter_seed=0, audit=None):
        if self.ch4_mode != "headonly":
            raise ValueError("CCFP 需 ch4_mode='headonly'")
        if self.c3_weight_mode != "none" or getattr(self, "cal_rank", 0) > 0 \
                or self.ddo_proj_suppressed:
            raise ValueError("CCFP 仅支持 weight_mode='none'/cal_rank=0/ddo_proj_suppressed=False")
        if ccfp_type not in self.CCFP_TYPES:
            raise ValueError(f"未知 ccfp_type {ccfp_type} (可选 {self.CCFP_TYPES})")
        self.ccfp_type = ccfp_type
        D = int(self.concept_embeddings.size(1))
        eye = torch.zeros(D, device=self.device)
        bg = b_global.to(self.device).float() if (b_global is not None and
                                                  ccfp_type in ("global", "classcond")) else eye
        self.register_buffer("ccfp_b_global", bg)
        if ccfp_type == "classcond":
            assert b_class is not None, "classcond 需要 b_class (C,768)"
            self.register_buffer("ccfp_b_class", b_class.to(self.device).float())
        self.ccfp = CCFPModule(D).to(self.device)
        self.adapter = ProtectedLowRankAdapter(D, rank=int(adapter_rank),
                                               variant="free", seed=int(adapter_seed))
        self.adapter.to(self.device)
        self.ccfp_lambda_suff = float(lambda_suff)
        self.ccfp_lambda_pur = float(lambda_pur)
        self.ccfp_aux_loss = None
        n_theta = self.ccfp.param_count()
        print(f"[ccfp] type={ccfp_type} theta={n_theta:,} lambda_suff={self.ccfp_lambda_suff} "
              f"lambda_pur={self.ccfp_lambda_pur}"
              + (f" audit={audit}" if audit else ""))

    def _ori_head_detached(self, concept):
        """ori 头前向 (参数全 detach, 输入梯度保留) —— L_suff/L_pur 的参照与干预概率。"""
        ln, lin = self.classifier[1], self.classifier[2]
        h = F.linear(F.layer_norm(concept, ln.normalized_shape,
                                  ln.weight.detach(), ln.bias.detach(), ln.eps),
                     lin.weight.detach(), lin.bias.detach())
        return h

    def forward(self, images):
        visual = self.clip_model.encode_image(images).float()
        z = visual / visual.norm(dim=-1, keepdim=True)
        E = self._effective_E()

        # 原始分支 (不受 CCFP 影响)
        concept_ori = z @ E.T
        logits_ori = self.classifier(concept_ori)

        # CCFP: b 向量按形态构造 (p = StopGrad(ori posterior))
        B = z.size(0)
        if self.ccfp_type == "classcond":
            p = torch.softmax(logits_ori, dim=-1).detach()
            b_vec = p @ self.ccfp_b_class
        elif self.ccfp_type == "global":
            b_vec = self.ccfp_b_global.unsqueeze(0).expand(B, -1)
        else:                                              # insure_soft: 无统计先验
            b_vec = torch.zeros_like(z)
        z_keep_norm, m, _ = self.ccfp(z, b_vec)

        # 不变分支: 净化后特征 → Free Adapter → E → inv 头
        z_final, _ = self.adapter(z_keep_norm)
        concept_inv = z_final @ E.T
        logits_inv = self.inv_classifier(concept_inv)

        # DDO 等权双头正则 (与父类 headonly shared+dual 完全一致)
        ddo_proj = self._domain_projection(E)
        regularizer = torch.abs(self.classifier[1:](ddo_proj))
        regularizer = regularizer + self.eta_ddo_inv * torch.abs(
            self.inv_classifier[1:](self._ddo_proj_for_inv(E)))
        self._reg_unweighted = regularizer.detach()

        # 辅助损失 (仅训练态; eval 置 None)
        self.ccfp_aux_loss = None
        if self.training and getattr(self, "ccfp_lambda_suff", 0) is not None:
            p = torch.softmax(logits_ori, dim=-1).detach()          # 参照后验 (sg)
            p_keep = torch.softmax(self._ori_head_detached(concept_inv), dim=-1)
            L_suff = (p * (p.clamp_min(1e-12).log() - p_keep.clamp_min(1e-12).log())).sum(-1).mean()
            # 配对净化: donor = roll(i+1); 类别代理 (detach argmax) 不同才有效
            j = torch.roll(torch.arange(B, device=z.device), 1)
            cls_proxy = logits_ori.argmax(-1).detach()
            valid = cls_proxy != cls_proxy[j]
            z_tilde = m * z + (1 - m) * z[j]
            z_tilde_n = z_tilde / z_tilde.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            p_tilde = torch.softmax(self._ori_head_detached(z_tilde_n @ E.T), dim=-1)
            sq = (p_keep.detach() - p_tilde).pow(2).sum(-1)          # sg[p(z'_i)]
            n_valid = int(valid.sum())
            L_pur = (sq * valid).sum() / max(n_valid, 1) if n_valid > 0 else \
                (sq * 0).sum()
            self.ccfp_aux_loss = (self.ccfp_lambda_suff * L_suff
                                  + self.ccfp_lambda_pur * L_pur)

        return concept_inv, (logits_ori, logits_inv), regularizer
