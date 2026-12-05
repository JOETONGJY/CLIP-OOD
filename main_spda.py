"""P2: SPDA — 语义保护的域子空间对齐 (Semantic-Preserving Domain Alignment), 缓存特征管线

针对 full_align 的 PACS 失败机制（域方向与类别判别方向纠缠）:
  抑制域方向前, 先剔除其中与类别判别子空间重叠的分量。

方法链 (在 full_align 基础上新增一步):
  ① B_text = SVD(域方向)                          [已有]
  ② B_adapt = orth(B_text + ΔB)                   [已有, 视觉校准]
  ③ Q = SVD(源域类别原型中心化矩阵) 前 k 维          【新增: 类别判别子空间】
  ④ B_safe = orth((I − QQᵀ) B_adapt)               【新增: 剔除类别重叠】
  ⑤ z_inv = z − γ·B_safe B_safeᵀ z                 [软抑制]
对齐正则 (anchor/visual) 仍锚定 B_adapt —— 视觉校准目标不变。

实现: 子类化 clip_cbm_subspace 并在 CachedTrainingSession 内原地升级
(__class__ 替换), 训练循环/评估/断点/结果落盘全部复用 main.py 原管线;
特征缓存 (cache/*.pt) 使 100-epoch run 从数小时降到数分钟。

结果文件名: {DS}_spda_seed{n}.json (ch4_mode 在构建后改写为 spda 仅用于命名,
模型内部保持 full_align 以复用 get_alignment_losses / 双头结构)。

用法: python main_spda.py --dataset PACS --CBM_type clip_cbm_subspace \
        --ch4_mode full_align --tau 0.8 --protect_k 0 --seed 1 \
        --CLIP_type "F:/CLIP-OOD/clip_weights/ViT-L-14.pt"
"""
import hashlib
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from main import logger
from main_cached import CachedTrainingSession, FeatureDataset
from model.cbm_models import clip_cbm_subspace


class clip_cbm_spda(clip_cbm_subspace):
    """full_align + 类别语义保护: 抑制基由 B_adapt 换为 B_safe = orth((I−QQᵀ)B_adapt)"""

    def spda_setup(self, class_feats, class_labels, tau_c=0.9, protect_k=0):
        """由源域缓存特征计算类别判别子空间 Q 并注册为 buffer (不进优化器)"""
        with torch.no_grad():
            C = int(class_labels.max().item()) + 1
            protos = torch.stack([class_feats[class_labels == c].mean(0) for c in range(C)])
            protos = protos / protos.norm(dim=-1, keepdim=True)
            M = protos - protos.mean(0, keepdim=True)          # (C, 768) 中心化原型
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)
            ev = S ** 2
            cum = torch.cumsum(ev, 0) / ev.sum()
            if protect_k and protect_k > 0:
                k = min(int(protect_k), Vh.shape[0])
            else:
                k = int(torch.searchsorted(cum, torch.tensor(tau_c)).item()) + 1
            self.register_buffer("cls_basis",
                                 Vh[:k].T.contiguous().to(self.device))   # (768, k)
            self.protect_dim = k
        logger.info(f"[SPDA] Q: {k} 维 (τ_c={tau_c}, C={C})")

    def forward(self, images):
        visual_features = self.clip_model.encode_image(images).float()
        z = visual_features / visual_features.norm(dim=-1, keepdim=True)

        B_adapt = torch.linalg.qr(self.domain_basis + self.delta_B)[0]   # (768, m)
        # SPDA: 抑制前剔除类别判别子空间重叠 (等价于 (I−QQᵀ)B_adapt, 免 768² 投影)
        B_filt = B_adapt - self.cls_basis @ (self.cls_basis.T @ B_adapt)
        B_safe = torch.linalg.qr(B_filt)[0]

        gamma = self.get_gamma()
        z_inv = z - gamma * (z @ B_safe) @ B_safe.T
        # B5: 记录本 forward 实际使用的抑制基 (供 _ddo_proj_for_inv)
        self._last_suppression_basis = B_safe

        # 对齐正则仍锚定 B_adapt (视觉校准目标不变, 与 full_align 一致)
        P_a = B_adapt @ B_adapt.T
        with torch.no_grad():
            P_t = self.domain_basis @ self.domain_basis.T
            P_v = self.aug_basis @ self.aug_basis.T
            self._align_anchor_ref = P_t
            self._align_visual_ref = P_v
        self._anchor_loss = torch.norm(P_a - self._align_anchor_ref, p="fro") ** 2
        self._visual_loss = torch.norm(P_a - self._align_visual_ref, p="fro") ** 2

        # concept bottleneck + 双头 (full_align 必有 inv_classifier; P4 校准走 E')
        # B4/B5 四臂与不变头投影对照: 与 clip_cbm_subspace.forward 同构 (抑制基为 B_safe)
        E_eff = self._effective_E()
        mode = self.p4_grad_mode
        if mode == 'no_ori':
            # 臂 D: 原始头整体退出训练 (logits detach; 正则只剩不变头)
            concept_activations = z @ E_eff.T               # 仅记录用
            concept_activations_inv = z_inv @ E_eff.T
            logits_ori = self.classifier(concept_activations).detach()
            logits_inv = self.inv_classifier(concept_activations_inv)
            # P1 (外审 f9f2a0b): no_ori 正则补乘 eta_ddo_inv
            regularizer = self.eta_ddo_inv * torch.abs(
                self.inv_classifier[1:](self._ddo_proj_for_inv(E_eff)))
        elif mode in ('detach', 'frozen'):
            # 臂 B / 臂 C: 原始头的 CE 与 DDO 同源 (同 E_ori), 同时隔离
            E_ori = E_eff.detach() if mode == 'detach' else self.concept_embeddings
            concept_activations = z @ E_ori.T
            concept_activations_inv = z_inv @ E_eff.T
            logits_ori = self.classifier(concept_activations)
            logits_inv = self.inv_classifier(concept_activations_inv)
            regularizer = torch.abs(self.classifier[1:](self.diffs @ E_ori.T))
            reg_inv = torch.abs(self.inv_classifier[1:](self._ddo_proj_for_inv(E_eff)))
            regularizer = regularizer + self.eta_ddo_inv * reg_inv
        else:
            concept_activations = z @ E_eff.T
            concept_activations_inv = z_inv @ E_eff.T
            logits_ori = self.classifier(concept_activations)
            logits_inv = self.inv_classifier(concept_activations_inv)
            ddo_proj = self._domain_projection(E_eff)
            regularizer = torch.abs(self.classifier[1:](ddo_proj))
            reg_proj = self._ddo_proj_for_inv(E_eff) if self.ddo_proj_suppressed else ddo_proj
            reg_inv = torch.abs(self.inv_classifier[1:](reg_proj))
            regularizer = regularizer + self.eta_ddo_inv * reg_inv
        weights, _ = self.get_domain_weights()
        if weights is not None:
            regularizer = regularizer * weights.view(-1, 1, 1)

        return concept_activations_inv, (logits_ori, logits_inv), regularizer


class clip_cbm_srda_plus(clip_cbm_spda):
    """SRDA+ (§2o 正式集成, 外审 cfcf21a 批准): 原始 SRDA (可学习 B_adapt/B_safe + 双头)
    + 受保护低秩 Adapter 仅作用于不变分支。

    - Adapter 禁用时 forward 与 clip_cbm_spda 逐位等价 (验收测试 T1);
    - Dual 投影使用当前前向实际 B_safe (非固定初始基), 投影基第一版 detach (SRDA 梯度路径不变);
    - forward 与父类的唯一差异: 不变分支输入 z_inv → adapter(z_inv, B_safe)。
    """

    def adapter_setup(self, variant, rank=32, seed=0, detach_basis=True):
        """注册 Adapter (必须在 _init_optimizer 之前调用, 参数才会进优化器)。"""
        from model.adapter import ProtectedLowRankAdapter
        if variant in ("q_protected", "dual_protected") and not hasattr(self, "cls_basis"):
            raise RuntimeError("adapter_setup 需先 spda_setup (类别保护子空间 Q)")
        self.adapter = ProtectedLowRankAdapter(768, rank=rank, variant=variant,
                                               seed=seed, detach_basis=detach_basis)
        if variant in ("q_protected", "dual_protected"):
            self.adapter.set_protected_bases(self.cls_basis)
        self.adapter.to(self.device)
        logger.info(f"[SRDA+] Adapter: {variant} r={rank} detach_basis={detach_basis} "
                    f"(参数 {sum(p.numel() for p in self.adapter.parameters()):,})")

    def forward(self, images):
        visual_features = self.clip_model.encode_image(images).float()
        z = visual_features / visual_features.norm(dim=-1, keepdim=True)

        B_adapt = torch.linalg.qr(self.domain_basis + self.delta_B)[0]   # (768, m)
        B_filt = B_adapt - self.cls_basis @ (self.cls_basis.T @ B_adapt)
        B_safe = torch.linalg.qr(B_filt)[0]

        gamma = self.get_gamma()
        z_inv = z - gamma * (z @ B_safe) @ B_safe.T
        self._last_suppression_basis = B_safe

        # SRDA+ (§2o): 受保护 Adapter 仅作用于不变分支 (原始头/对齐正则路径不变);
        # 禁用时 (self.adapter 不存在) 与父类逐位等价。
        z_inv_head = z_inv
        if getattr(self, "adapter", None) is not None:
            z_inv_head, _ = self.adapter(z_inv, B_safe=B_safe)

        P_a = B_adapt @ B_adapt.T
        with torch.no_grad():
            P_t = self.domain_basis @ self.domain_basis.T
            P_v = self.aug_basis @ self.aug_basis.T
            self._align_anchor_ref = P_t
            self._align_visual_ref = P_v
        self._anchor_loss = torch.norm(P_a - self._align_anchor_ref, p="fro") ** 2
        self._visual_loss = torch.norm(P_a - self._align_visual_ref, p="fro") ** 2

        E_eff = self._effective_E()
        mode = self.p4_grad_mode
        if mode == 'no_ori':
            concept_activations = z @ E_eff.T               # 仅记录用
            concept_activations_inv = z_inv_head @ E_eff.T
            logits_ori = self.classifier(concept_activations).detach()
            logits_inv = self.inv_classifier(concept_activations_inv)
            regularizer = self.eta_ddo_inv * torch.abs(
                self.inv_classifier[1:](self._ddo_proj_for_inv(E_eff)))
        elif mode in ('detach', 'frozen'):
            E_ori = E_eff.detach() if mode == 'detach' else self.concept_embeddings
            concept_activations = z @ E_ori.T
            concept_activations_inv = z_inv_head @ E_eff.T
            logits_ori = self.classifier(concept_activations)
            logits_inv = self.inv_classifier(concept_activations_inv)
            regularizer = torch.abs(self.classifier[1:](self.diffs @ E_ori.T))
            reg_inv = torch.abs(self.inv_classifier[1:](self._ddo_proj_for_inv(E_eff)))
            regularizer = regularizer + self.eta_ddo_inv * reg_inv
        else:
            concept_activations = z @ E_eff.T
            concept_activations_inv = z_inv_head @ E_eff.T
            logits_ori = self.classifier(concept_activations)
            logits_inv = self.inv_classifier(concept_activations_inv)
            ddo_proj = self._domain_projection(E_eff)
            regularizer = torch.abs(self.classifier[1:](ddo_proj))
            reg_proj = self._ddo_proj_for_inv(E_eff) if self.ddo_proj_suppressed else ddo_proj
            reg_inv = torch.abs(self.inv_classifier[1:](reg_proj))
            regularizer = regularizer + self.eta_ddo_inv * reg_inv
        weights, _ = self.get_domain_weights()
        if weights is not None:
            regularizer = regularizer * weights.view(-1, 1, 1)

        return concept_activations_inv, (logits_ori, logits_inv), regularizer


class AugPairFeatureDataset(FeatureDataset):
    """训练缓存 + 同序配对光度视图 (cache/{ds}_train_aug.pt, clean+7 光度):
    __getitem__ 返回 (feats, label, attrs, feats_aug), 视图逐访问均匀随机。
    与训练缓存标签逐位断言一致; index 子集 (train_core) 时视图同步取子集, 配对不因 P1 子集化错位。"""

    def __init__(self, cache_path, aug_path, index=None):
        super().__init__(cache_path)
        a = torch.load(aug_path, map_location="cpu", weights_only=False)
        assert torch.equal(a["labels"].long(), self.labels.long()), \
            "aug 缓存与训练缓存标签不一致: 样本顺序不同, 不能配对"
        self.view_names = list(a["aug_feats"].keys())
        self.views = list(a["aug_feats"].values())
        if index is not None:
            index = torch.as_tensor(index, dtype=torch.long)
            self.feats = self.feats[index]
            self.labels = self.labels[index]
            self.attrs = self.attrs[index]
            self.views = [v[index] for v in self.views]
        self.n_views = len(self.views)

    def __getitem__(self, idx):
        feats, label, attrs = super().__getitem__(idx)
        v = self.views[int(torch.randint(self.n_views, (1,)))]
        return feats, label, attrs, v[idx]


class SPDACachedSession(CachedTrainingSession):
    def _prepare_datasets(self):
        super()._prepare_datasets()
        # §2o SRDA+ 匹配增强训练 (外审 cfcf21a): lambda_aug_ce>0 时训练 loader 换配对视图数据集,
        # 所有启用臂共享同一协议; 视图缓存与训练缓存标签逐位断言, train_core 子集同步取子集。
        if getattr(self.args, 'lambda_aug_ce', 0.0) > 0:
            name = self.args.dataset
            split_path = getattr(self.args, 'train_subset_cache', '')
            index = None
            if split_path:
                aug = torch.load(split_path, map_location="cpu", weights_only=False)
                index = aug["split"]["train_core"]
            ds = AugPairFeatureDataset(os.path.join("cache", f"{name}_train.pt"),
                                       os.path.join("cache", f"{name}_train_aug.pt"),
                                       index=index)
            self.train_loader = DataLoader(ds, batch_size=self.args.batch_size,
                                           shuffle=True, num_workers=0)
            logger.info(f"[SRDA+ aug] 配对视图训练 loader: {ds.n_views} 视图 × {len(ds):,} 样本 "
                        f"(index={'train_core' if index is not None else 'full'})")

    def _init_model(self):
        super()._init_model()      # 构建 clip_cbm_subspace(full_align) + 恒等编码器
        # 源域缓存特征 → 类别原型
        d = torch.load(os.path.join("cache", f"{self.args.dataset}_train.pt"),
                       map_location="cpu")
        feats = d['feats'].float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
        labels = d['labels'].long()
        # P0 (2026-11-30, GPT 代码审查发现): 指定 --train_subset_cache 时原型只从 train_core 构建 ——
        # 否则 heldout_val 样本会经类别保护子空间进入模型, 源域验证不再独立。未指定时保持历史
        # 全量缓存协议 (F3 等旧口径 run 的复现不受影响), 来源写入结果 json 的 spda_prototypes。
        split_path = getattr(self.args, 'train_subset_cache', '')
        if split_path:
            aug = torch.load(split_path, map_location="cpu", weights_only=False)
            idx = torch.as_tensor(aug["split"]["train_core"], dtype=torch.long)
            val_idx = torch.as_tensor(aug["split"]["heldout_val"], dtype=torch.long)
            n = len(labels)
            assert idx.numel() > 0 and int(idx.min()) >= 0 and int(idx.max()) < n, "train_core 下标越界"
            assert idx.unique().numel() == idx.numel() and val_idx.unique().numel() == val_idx.numel(), \
                "划分内有重复下标"
            assert not np.intersect1d(idx.numpy(), val_idx.numpy()).size, "train_core 与 heldout_val 有交集"
            assert idx.numel() + val_idx.numel() == n, "train_core + heldout_val 不等于完整训练集"
            assert torch.equal(torch.as_tensor(aug["labels"])[idx], labels[idx]), \
                "划分缓存与训练缓存的标签不一致: 两份缓存的样本顺序不同, 不能用下标取子集"
            feats, labels = feats[idx], labels[idx]
            self.spda_proto_info = {"source": "train_core",
                                    "split_cache": split_path.replace(os.sep, "/"),
                                    "n_samples": int(idx.numel()), "n_full": int(n),
                                    "subset_sha256": hashlib.sha256(idx.numpy().tobytes()).hexdigest()}
            logger.info(f"[SPDA] 类别原型仅用 train_core ({idx.numel()}/{n}, split={split_path})")
            if not getattr(self.args, 'aug_subspace_file', ''):
                logger.warning("[SPDA] 混合协议: --train_subset_cache 已启用但 --aug_subspace_file 为空 —— "
                               f"B_aug 仍来自历史全量源域采样 (cache/aug_subspace_{self.args.dataset}.pt)。"
                               "完整 train_core 协议请先运行 precompute_aug_subspace.py --traincore 并传 "
                               f"--aug_subspace_file cache/aug_subspace_{self.args.dataset}_traincore.pt")
        else:
            self.spda_proto_info = {"source": "full_train_cache", "n_samples": int(labels.numel())}
            logger.info(f"[SPDA] 类别原型用全量训练缓存 ({labels.numel()} 样本; 历史协议; "
                        "若采用 heldout_val 源域验证, 请加 --train_subset_cache)")
        # 原地升级为 SPDA 子类: 保留全部参数/buffer/方法, 优化器不受影响 (cls_basis 是 buffer)
        self.model.__class__ = clip_cbm_spda
        self.model.spda_setup(feats, labels, tau_c=0.9,
                              protect_k=getattr(self.args, 'protect_k', 0))
        # §2o SRDA+ Adapter (外审 cfcf21a 批准): 在 _init_optimizer 之前注册, 参数才会进优化器
        av = getattr(self.args, 'adapter', 'none')
        if av and av != 'none':
            self.model.__class__ = clip_cbm_srda_plus
            detach_basis = not getattr(self.args, 'adapter_no_detach_basis', False)
            self.model.adapter_setup(av, rank=getattr(self.args, 'adapter_rank', 32),
                                     seed=int(getattr(self.args, 'adapter_seed', 0)),
                                     detach_basis=detach_basis)
            self.srda_plus_info = {"variant": av, "rank": int(getattr(self.args, 'adapter_rank', 32)),
                                   "detach_basis": detach_basis,
                                   "lambda_aug_ce": float(getattr(self.args, 'lambda_aug_ce', 0.0))}
        # 命名: 结果落 {DS}_spda_seed{n}.json / {DS}_spda_plus_seed{n}.json, 避免覆盖基线
        self.args.ch4_mode = 'spda_plus' if (av and av != 'none') else 'spda'


if __name__ == "__main__":
    import random
    import numpy as np
    from args import get_args

    args = get_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    session = SPDACachedSession(args)
    session.run()
