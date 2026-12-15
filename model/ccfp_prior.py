"""CCFP 先验统计 (外审冻结公式 V1; 只读 train_core, 不碰 heldout_val/目标域)。

001 Fisher (相对 eps): VB_j = sum_c (n_c/N)(mu_cj-mu_j)^2,
    VW_j = (1/N) sum_i (z_ij - mu_{y_i,j})^2,
    F_j = VB_j/(VW_j + eps_F),  eps_F = max(0.01 * mean_j(VW_j), 1e-8)
002 Stability (对称): S_j = 1 - Delta_j/(Z_j + Za_j + 1e-8),
    Delta_j = E_{i,a}[(z_ij - z_a_ij)^2] (7 视图等权), Z_j = E_i[z_ij^2], Za_j = E_{i,a}[z_a_ij^2]
003 联合先验: q = RankPct (平均秩), J_j = qF_j*(0.5+0.5*qS_j), b_j = 2*RankPct(J_j)-1
003 类别条件: F_cj one-vs-rest (类内方差两组等权 + eps_c 相对规则),
    J_cj = qFc_j*(0.5+0.5*qS_j), b_cj = 2*RankPct(J_cj)-1,
    收缩 omega_c = n_c/(n_c+64), b~_c = (1-omega_c)*b + omega_c*b_c
全部 float64 计算; 返回 b_global (768,) 与 b_class (C,768) 及审计 dict (SHA256)。
"""
import hashlib

import numpy as np
import torch


def _rank_pct(v):
    """经验百分位 (平均秩处理并列), 返回 [0,1]。"""
    order = np.argsort(v, kind="stable")
    ranks = np.empty(len(v), dtype=np.float64)
    ranks[order] = np.arange(len(v), dtype=np.float64)
    # 平均秩: 对并列值取秩均值
    sv = v[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            avg = (i + j) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks / max(len(v) - 1, 1)


def _sha(t):
    return hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()


def compute_ccfp_prior(train_cache, aug_cache, train_core_idx,
                       alpha=0.01, shrink=64, eps_abs=1e-8):
    tr = torch.load(train_cache, map_location="cpu", weights_only=False)
    feats = tr["feats"].float()
    feats = feats / torch.clamp(feats.norm(dim=1, keepdim=True), min=1e-8)
    labels = torch.as_tensor(tr["labels"]).long()
    idx = torch.as_tensor(train_core_idx, dtype=torch.long)
    z = feats[idx].double().numpy()
    y = labels[idx].numpy()
    N, D = z.shape

    aug = torch.load(aug_cache, map_location="cpu", weights_only=False)
    assert torch.equal(torch.as_tensor(aug["labels"])[idx], labels[idx]), \
        "aug 缓存与 train 缓存标签不一致"
    clean = aug["clean_feats"].float()
    clean = clean / torch.clamp(clean.norm(dim=1, keepdim=True), min=1e-8)
    augs = []
    for k in sorted(aug["aug_feats"].keys()):
        v = aug["aug_feats"][k].float()
        v = v / torch.clamp(v.norm(dim=1, keepdim=True), min=1e-8)
        augs.append(v[idx].double().numpy())

    # ---- 001 Fisher (相对 eps; VW 按设计公式 (1/N) 全池化) ----
    mu = z.mean(0)
    classes, counts = np.unique(y, return_counts=True)
    C = len(classes)
    VB = np.zeros(D)
    MUc = np.zeros((C, D))                                # 每类一行均值 (按 classes 序)
    for ci, (c, n_c) in enumerate(zip(classes, counts)):
        m = y == c
        mu_c = z[m].mean(0)
        MUc[ci] = mu_c
        VB += (n_c / N) * (mu_c - mu) ** 2
    row_of = {int(c): i for i, c in enumerate(classes)}
    mu_y = MUc[[row_of[int(v)] for v in y]]               # (N, D) 逐样本类均值行
    zc = z - mu_y                         # 逐样本减去自己类均值
    VW = (zc ** 2).mean(0)               # (1/N) sum_i (z_ij - mu_{y_i,j})^2
    eps_F = max(alpha * float(VW.mean()), eps_abs)
    F = VB / (VW + eps_F)

    # ---- 002 对称稳定性 ----
    Zj = (clean[idx].double().numpy() ** 2).mean(0)
    Za = np.mean([(a ** 2).mean(0) for a in augs], axis=0)
    Delta = np.mean([( (clean[idx].double().numpy() - a) ** 2).mean(0) for a in augs], axis=0)
    S = 1 - Delta / (Zj + Za + eps_abs)

    # ---- 003 全局联合先验 ----
    qF = _rank_pct(F)
    qS = _rank_pct(S)
    J = qF * (0.5 + 0.5 * qS)
    b_global = 2 * _rank_pct(J) - 1

    # ---- 003 类别条件 (one-vs-rest, 等权类内方差, 向全局收缩) ----
    qS_b = qS
    b_class = np.zeros((C, D))
    omega = np.zeros(C)
    for ci, (c, n_c) in enumerate(zip(classes, counts)):
        m = y == c
        rest = ~m
        mu_c = z[m].mean(0)
        mu_r = z[rest].mean(0)
        V_c = ((z[m] - mu_c) ** 2).mean(0)
        V_r = ((z[rest] - mu_r) ** 2).mean(0)
        eps_c = max(alpha * float((0.5 * (V_c + V_r)).mean()), eps_abs)
        F_c = (mu_c - mu_r) ** 2 / (0.5 * (V_c + V_r) + eps_c)
        J_c = _rank_pct(F_c) * (0.5 + 0.5 * qS_b)
        b_c = 2 * _rank_pct(J_c) - 1
        w = n_c / (n_c + float(shrink))
        omega[ci] = w
        b_class[ci] = (1 - w) * b_global + w * b_c

    b_global_t = torch.from_numpy(b_global).float()
    b_class_t = torch.from_numpy(b_class).float()
    audit = {
        "n_train_core": int(N), "n_classes": int(C), "dim": int(D),
        "alpha": float(alpha), "shrink": float(shrink),
        "eps_F": float(eps_F),
        # SHA 对实际落盘的 float32 buffer 计算 (非 float64 原始值)
        "b_global_sha256": _sha(b_global_t.numpy()),
        "b_class_sha256": _sha(b_class_t.numpy()),
        "omega_min": float(omega.min()), "omega_max": float(omega.max()),
        "train_cache": train_cache, "aug_cache": aug_cache,
        "sources": "train_core only (heldout_val/目标域未触碰)",
    }
    return (b_global_t, b_class_t, audit)
