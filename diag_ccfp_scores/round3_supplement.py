# -*- coding: utf-8 -*-
"""CCFP 外审第三轮小补测 (R6 扩展 / R3+R4 的 PACS 对照 / R7 口径明确)。

外审要求:
  R6-a Bootstrap B=2000 (原 200 的 CI 两端重采样点过少)
  R6-b 区分 bootstrap 稳定性与独立性检验: 维度置换检验 (保持 |F|/|S| 边缘分布,
       置换维度配对关系 B_perm=2000) —— corr 与 top50 overlap 的零分布与 p 值
  R3-PACS / R4-PACS: 相对 eps 与对称稳定性的跨数据集对照 (不得只凭 CUB 冻结)
  R7 相对 SE 两口径: sqrt(2/n) 与 sqrt(2/(n-1)), 显式标注 = 正态分布假设下的
       理论参考值, 非实测估计误差
运行: D:/anaconda3/envs/trl4060/python.exe -I diag_ccfp_scores/round3_supplement.py
输出: METRIC 行 + round3_results.json
"""
import json
import numpy as np
import torch

BOOT_B = 2000
PERM_B = 2000
SEED_BOOT = 42
SEED_PERM = 43
M = []


def emit(name, value, note=None):
    M.append({"name": name, "value": float(value), "note": note})
    print(f"METRIC {name} {float(value):.10g}" + (f" | {note}" if note else ""))


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def prep(name):
    tr = load(f"cache/{name}_train.pt")
    aug = load(f"cache/{name}_train_aug.pt")
    feats = tr["feats"].float()
    feats = feats / torch.clamp(feats.norm(dim=1, keepdim=True), min=1e-8)
    labels = tr["labels"].long()
    tc = torch.as_tensor(aug["split"]["train_core"], dtype=torch.long)
    z = feats[tc].double().numpy()
    y = labels[tc].numpy()
    clean = aug["clean_feats"].float()
    clean = clean / torch.clamp(clean.norm(dim=1, keepdim=True), min=1e-8)
    clean = clean[tc].double().numpy()
    augs = []
    for k in sorted(aug["aug_feats"].keys()):
        v = aug["aug_feats"][k].float()
        v = v / torch.clamp(v.norm(dim=1, keepdim=True), min=1e-8)
        augs.append(v[tc].double().numpy())
    return {"name": name, "z": z, "y": y, "clean": clean, "augs": augs}


def fisher_F(z, y, eps=1e-8):
    N, D = z.shape
    mu = z.mean(0)
    vb = np.zeros(D)
    vw = np.zeros(D)
    for c in np.unique(y):
        m = y == c
        n_c = int(m.sum())
        mu_c = z[m].mean(0)
        vb += (n_c / N) * (mu_c - mu) ** 2
        vw += (n_c / N) * ((z[m] - mu_c) ** 2).mean(0)
    return vb / (vw + eps), vb, vw


def stab(clean, augs, eps=1e-8):
    Zj = (clean ** 2).mean(0)
    Za = np.mean([(a ** 2).mean(0) for a in augs], axis=0)
    Delta = np.mean([((clean - a) ** 2).mean(0) for a in augs], axis=0)
    S1 = 1 - Delta / (Zj + eps)
    Ssym = 1 - Delta / (Zj + Za + eps)
    return S1, Ssym, Zj, Za, Delta


def ranks(v):
    return np.argsort(np.argsort(v)).astype(np.float64)


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ra = (ra - ra.mean()) / (ra.std() + 1e-300)
    rb = (rb - rb.mean()) / (rb.std() + 1e-300)
    return float((ra * rb).mean())


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).mean() / (a.std() * b.std() + 1e-300))


def top_overlap(a, b, k=50):
    return int(len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])))


results = {}

for name in ("CUB", "PACS"):
    d = prep(name)
    F, vb, vw = fisher_F(d["z"], d["y"])
    S1, Ssym, Zj, Za, Delta = stab(d["clean"], d["augs"])

    # ---- R3-PACS/双数据集: eps 口径排序一致性 (含相对 eps) ----
    mVW = float(vw.mean())
    cands = {"abs0": 0.0, "abs1e-8": 1e-8, "abs1e-6": 1e-6,
             "rel_a0.01": 0.01 * mVW, "rel_a0.1": 0.1 * mVW, "abs1e-4": 1e-4}
    for k, e in cands.items():
        Fe = vb / (vw + e)
        emit(f"R3_{name}_{k}_median", float(np.median(Fe)))
        emit(f"R3_{name}_{k}_top1dim", int(np.argmax(Fe)))
        emit(f"R3_{name}_{k}_meanVW_ref", mVW, note=f"only for rel_{k}") if False else None
    base = vb / (vw + 1e-8)
    for k, e in cands.items():
        if k == "abs1e-8":
            continue
        Fe = vb / (vw + e)
        emit(f"R3_{name}_spearman_base_vs_{k}", spearman(base, Fe))
        emit(f"R3_{name}_top50_overlap_base_vs_{k}", top_overlap(base, Fe))
        emit(f"R3_{name}_top20_overlap_base_vs_{k}", top_overlap(base, Fe, 20))

    # ---- R4 双数据集: 单边 vs 对称 ----
    emit(f"R4_{name}_S1_median", float(np.median(S1)))
    emit(f"R4_{name}_Ssym_median", float(np.median(Ssym)))
    emit(f"R4_{name}_S1_min", float(S1.min()))
    emit(f"R4_{name}_Ssym_min", float(Ssym.min()))
    emit(f"R4_{name}_spearman_S1_vs_Ssym", spearman(S1, Ssym))
    emit(f"R4_{name}_top50_overlap_S1_vs_Ssym", top_overlap(S1, Ssym))
    emit(f"R4_{name}_pearson_S1_vs_F", pearson(S1, F))
    emit(f"R4_{name}_pearson_Ssym_vs_F", pearson(Ssym, F))

    # ---- R6-a: bootstrap B=2000 ----
    rng = np.random.default_rng(SEED_BOOT)
    cls = np.unique(d["y"])
    idx_by_c = [np.where(d["y"] == c)[0] for c in cls]
    corrs, ovs, sbus = [], [], []
    for _ in range(BOOT_B):
        sel = np.concatenate([c_i[rng.integers(0, len(c_i), size=len(c_i))]
                              for c_i in idx_by_c])
        Fb, _, _ = fisher_F(d["z"][sel], d["y"][sel])
        cb, ab = d["clean"][sel], [a[sel] for a in d["augs"]]
        Zb = (cb ** 2).mean(0)
        Db = np.mean([((cb - a) ** 2).mean(0) for a in ab], axis=0)
        Sb = 1 - Db / (Zb + 1e-8)
        corrs.append(pearson(Fb, Sb))
        ovs.append(top_overlap(Fb, Sb))
        f10, s90 = np.percentile(Fb, 10), np.percentile(Sb, 90)
        sbus.append(int(((Sb >= s90) & (Fb <= f10)).sum()))
    lo, hi = np.percentile(corrs, [2.5, 97.5])
    emit(f"R6_{name}_boot2000_corr_mean", float(np.mean(corrs)))
    emit(f"R6_{name}_boot2000_corr_ci95_lo", float(lo))
    emit(f"R6_{name}_boot2000_corr_ci95_hi", float(hi))
    emit(f"R6_{name}_boot2000_overlap_mean", float(np.mean(ovs)))
    emit(f"R6_{name}_boot2000_overlap_ci95_lo", float(np.percentile(ovs, 2.5)))
    emit(f"R6_{name}_boot2000_overlap_ci95_hi", float(np.percentile(ovs, 97.5)))
    emit(f"R6_{name}_boot2000_sbu_mean", float(np.mean(sbus)))

    # ---- R6-b: 维度置换检验 (独立性零分布; 保持边缘分布, 置换维度配对) ----
    rng_p = np.random.default_rng(SEED_PERM)
    perm_corr, perm_ov = [], []
    for _ in range(PERM_B):
        perm = rng_p.permutation(d["z"].shape[1])
        perm_corr.append(pearson(F, S1[perm]))
        perm_ov.append(top_overlap(F, S1[perm]))
    p_corr_raw = float(np.mean([c >= pearson(F, S1) for c in perm_corr]))
    p_ov_raw = float(np.mean([o >= top_overlap(F, S1) for o in perm_ov]))
    # 外审: 加一修正 p=(b+1)/(B+1) —— 有限置换分辨率下 0/2000 应报告 1/2001 而非真实 0
    b_corr = round(p_corr_raw * PERM_B)
    b_ov = round(p_ov_raw * PERM_B)
    p_corr = (b_corr + 1) / (PERM_B + 1)
    p_ov = (b_ov + 1) / (PERM_B + 1)
    emit(f"R6_{name}_perm_corr_pvalue", p_corr,
         note=f"加一修正 (b={b_corr}); 零分布均值 {float(np.mean(perm_corr)):.4f} "
              f"sd {float(np.std(perm_corr)):.4f}")
    emit(f"R6_{name}_perm_overlap_pvalue", p_ov,
         note=f"加一修正 (b={b_ov}); 零分布均值 {float(np.mean(perm_ov)):.2f} "
              f"sd {float(np.std(perm_ov)):.2f}")
    emit(f"R6_{name}_perm_corr_null_max", float(np.max(perm_corr)))
    emit(f"R6_{name}_perm_overlap_null_max", float(np.max(perm_ov)))

# ---- R7: 相对 SE 两口径 + 假设声明 ----
for name in ("CUB", "PACS"):
    d = prep(name)
    cls, cnts = np.unique(d["y"], return_counts=True)
    se_n = float(np.mean(np.sqrt(2 / cnts)))
    se_n1 = float(np.mean(np.sqrt(2 / (cnts - 1))))
    emit(f"R7_{name}_perclass_var_relSE_sqrt2n", se_n,
         note="正态分布假设下样本方差的理论相对 SE (1/n 口径); 理论参考值, 非实测估计误差")
    emit(f"R7_{name}_perclass_var_relSE_sqrt2n1", se_n1,
         note="无偏方差口径 sqrt(2/(n-1)); n>=23 时两口径差 <2.2%")

json.dump_results = None
results = {"metrics": M}
json.dump(results, open("round3_results.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"DONE {len(M)} metrics -> round3_results.json")
