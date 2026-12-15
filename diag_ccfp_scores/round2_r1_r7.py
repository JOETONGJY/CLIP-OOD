# -*- coding: utf-8 -*-
"""CCFP 外审第二轮 CPU 补测 R1-R7 (只读描述统计; 不训练/不评估/不碰 heldout_val/GPU)。

公式 (外审第二轮逐字给定):
  Fisher:  VB_j = sum_c (n_c/N)(mu_cj-mu_j)^2;  VW_j = sum_c (n_c/N) mean_{i in c}(z_ij-mu_cj)^2
           F_j = VB_j/(VW_j+eps);  相对正则化候选: eps = alpha * mean_j(VW_j)
  Stability (单边, round1): S_j = 1 - Delta_j/(Z_j+eps),
           Delta_j = E_{i,a}[(z_ij - z_a_ij)^2], Z_j = E_i[z_ij^2]
  Stability (对称, R4):    S_sym_j = 1 - Delta_j/(E_i[z_ij^2] + E_{i,a}[z_a_ij^2] + eps)
运行: D:/anaconda3/envs/trl4060/python.exe -I diag_ccfp_scores/round2_r1_r7.py
输出: METRIC 行 + round2_results.json (复核员读取)
"""
import json
import numpy as np
import torch

REPO = "."
EPS_ABS = 1e-8
BOOT_B = 200
BOOT_SEED = 42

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
    return {"name": name, "z": z, "y": y, "clean": clean, "augs": augs,
            "n_full": int(labels.numel())}


def fisher_vb_vw(z, y):
    N, D = z.shape
    mu = z.mean(0)
    classes = np.unique(y)
    vb = np.zeros(D)
    vw = np.zeros(D)
    for c in classes:
        m = y == c
        n_c = int(m.sum())
        mu_c = z[m].mean(0)
        vb += (n_c / N) * (mu_c - mu) ** 2
        vw += (n_c / N) * ((z[m] - mu_c) ** 2).mean(0)
    return vb, vw


def stab_parts(clean, augs):
    Zj = (clean ** 2).mean(0)
    Za = np.mean([ (a ** 2).mean(0) for a in augs ], axis=0)
    Delta = np.mean([ ((clean - a) ** 2).mean(0) for a in augs ], axis=0)
    return Delta, Zj, Za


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

# ================= CUB =================
cub = prep("CUB")
vb, vw = fisher_vb_vw(cub["z"], cub["y"])
F = vb / (vw + EPS_ABS)

# ---- R1: top1 (dim658) 分量全精度核实 ----
t1 = int(np.argmax(F))
emit("R1_top1_dim", t1)
emit("R1_top1_VB", float(vb[t1]))
emit("R1_top1_VW", float(vw[t1]))
emit("R1_top1_F", float(F[t1]))
emit("R1_top1_ratio_check", float(vb[t1] / vw[t1]),
     note="VB/VW 不含 eps; 若 F≈ratio 则 round1 文档 VB 指数笔误确认")
results["R1"] = {"top1_dim": t1, "VB": float(vb[t1]), "VW": float(vw[t1]),
                 "F": float(F[t1])}

# ---- R2/R3: eps 口径排序敏感性 (绝对 eps 档 + 相对 eps alpha*mean(VW)) ----
base_F = F.copy()
mVW = float(vw.mean())
eps_candidates = {
    "abs0": 0.0, "abs1e-8": 1e-8, "abs1e-6": 1e-6, "abs1e-4": 1e-4,
    "rel_a0.01": 0.01 * mVW, "rel_a0.1": 0.1 * mVW,
}
eps_out = {}
for k, e in eps_candidates.items():
    Fe = vb / (vw + e)
    eps_out[k] = Fe
    emit(f"R3_{k}_median", float(np.median(Fe)))
    emit(f"R3_{k}_top1dim", int(np.argmax(Fe)))
keys = list(eps_out.keys())
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        a, b = eps_out[keys[i]], eps_out[keys[j]]
        emit(f"R3_spearman_{keys[i]}_vs_{keys[j]}", spearman(a, b))
        emit(f"R3_top50_overlap_{keys[i]}_vs_{keys[j]}", top_overlap(a, b))
        emit(f"R3_top20_overlap_{keys[i]}_vs_{keys[j]}", top_overlap(a, b, 20))
results["R3_rel_eps_meanVW"] = mVW

# ---- R4: 稳定性单边 vs 对称 ----
Delta, Zj, Za = stab_parts(cub["clean"], cub["augs"])
S1 = 1 - Delta / (Zj + EPS_ABS)
Ssym = 1 - Delta / (Zj + Za + EPS_ABS)
F_e8 = base_F
emit("R4_S1_median", float(np.median(S1)))
emit("R4_Ssym_median", float(np.median(Ssym)))
emit("R4_S1_min", float(S1.min()))
emit("R4_Ssym_min", float(Ssym.min()))
emit("R4_spearman_S1_vs_Ssym", spearman(S1, Ssym))
emit("R4_top50_overlap_S1_vs_Ssym", top_overlap(S1, Ssym))
emit("R4_pearson_Ssym_vs_F", pearson(Ssym, F_e8))
emit("R4_pearson_S1_vs_F", pearson(S1, F_e8))
emit("R4_Ssym_range_ok", float((Ssym.min() >= -1 - 1e-9) and (Ssym.max() <= 1 + 1e-9)))
results["R4"] = {"S1_median": float(np.median(S1)), "Ssym_median": float(np.median(Ssym)),
                 "spearman": spearman(S1, Ssym)}

# ---- R5: 逐视图敏感性 ----
per_view_S = []
view_names = ["autocontrast", "blur", "colorjitter", "equalize", "grayscale",
              "posterize", "solarize"]
# 视图名按 sorted(aug keys) 顺序; 逐视图 S^a_j = 1 - mean_i[(c-a)^2]/(E[c^2]+eps)
aug_sorted = sorted(zip(["autocontrast", "blur", "colorjitter", "equalize",
                         "grayscale", "posterize", "solarize"],
                        [None] * 7))  # 占位; 实际顺序由 prep 决定
for idx, a in enumerate(cub["augs"]):
    S_a = 1 - ((cub["clean"] - a) ** 2).mean(0) / (Zj + EPS_ABS)
    per_view_S.append(S_a)
t50 = [set(np.argsort(-s)[:50]) for s in per_view_S]
pairs = 0
tot = 0
for i in range(7):
    for j in range(i + 1, 7):
        o = len(t50[i] & t50[j])
        pairs += 1
        tot += o
        emit(f"R5_top50_overlap_pair{i}{j}", o)
emit("R5_top50_pairwise_overlap_mean", tot / pairs)
agg50 = set(np.argsort(-S1)[:50])
for i, s in enumerate(per_view_S):
    emit(f"R5_top50_overlap_view{i}_vs_agg", len(t50[i] & agg50))
results["R5_pair_mean"] = tot / pairs

# ---- R6: 分层 Bootstrap (CUB + PACS) ----
def stratified_boot_F_S_corr(d, b=BOOT_B, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    z, y, clean, augs = d["z"], d["y"], d["clean"], d["augs"]
    cls = np.unique(y)
    idx_by_c = [np.where(y == c)[0] for c in cls]
    n_by_c = [len(i) for i in idx_by_c]
    N = len(y)
    D = z.shape[1]
    corrs, sbu, dbu, ov = [], [], [], []
    Fp50s, Sp50s = [], []
    for _ in range(b):
        pick = [c_idx[rng.integers(0, len(c_idx), size=len(c_idx))] for c_idx in idx_by_c]
        sel = np.concatenate(pick)
        zb, yb = z[sel], y[sel]
        vb_b, vw_b = fisher_vb_vw(zb, yb)
        F_b = vb_b / (vw_b + EPS_ABS)
        cb, ab = clean[sel], [a[sel] for a in augs]
        Zj_b = (cb ** 2).mean(0)
        Dl_b = np.mean([((cb - a) ** 2).mean(0) for a in ab], axis=0)
        S_b = 1 - Dl_b / (Zj_b + EPS_ABS)
        corrs.append(pearson(F_b, S_b))
        f90, f10 = np.percentile(F_b, [90, 10])
        s90, s10 = np.percentile(S_b, [90, 10])
        sbu.append(int(((S_b >= s90) & (F_b <= f10)).sum()))
        dbu.append(int(((F_b >= f90) & (S_b <= s10)).sum()))
        Fp50s.append(set(np.argsort(-F_b)[:50]))
        Sp50s.append(set(np.argsort(-S_b)[:50]))
        ov.append(len(Fp50s[-1] & Sp50s[-1]))
    def ci(v):
        lo, hi = np.percentile(v, [2.5, 97.5])
        return float(np.mean(v)), float(lo), float(hi)
    out = {}
    for nm, v in [("corr", corrs), ("sbu", sbu), ("dbu", dbu), ("overlap", ov)]:
        mval, lo, hi = ci(v)
        out[nm] = {"mean": mval, "ci95": [lo, hi]}
        emit(f"R6_{d['name']}_boot_{nm}_mean", mval, note=f"B={b} seed={seed}")
        emit(f"R6_{d['name']}_boot_{nm}_ci95_lo", lo)
        emit(f"R6_{d['name']}_boot_{nm}_ci95_hi", hi)
    out["P_overlap_ge6"] = float(np.mean([x >= 6 for x in ov]))
    emit(f"R6_{d['name']}_boot_P_overlap_ge6", out["P_overlap_ge6"],
         note="随机独立集合模型下重叠>=6 的概率参照 (round1 点估计 9.8%)")
    return out

results["R6_cub"] = stratified_boot_F_S_corr(cub)
pacs = prep("PACS")
results["R6_pacs"] = stratified_boot_F_S_corr(pacs)

# ---- R7: PACS/CUB 类别统计重新解释 ----
for d in (pacs, cub):
    nm = d["name"]
    cls, cnts = np.unique(d["y"], return_counts=True)
    emit(f"R7_{nm}_nclass", len(cls))
    emit(f"R7_{nm}_nc_min", int(cnts.min()))
    emit(f"R7_{nm}_nc_max", int(cnts.max()))
    se = np.sqrt(2 / cnts).mean()          # 正态假设下逐维方差估计的相对 SE = sqrt(2/n)
    emit(f"R7_{nm}_perclass_var_relSE_mean", float(se),
         note="sqrt(2/n_c): 逐维方差估计相对标准误 (per-dim 统计每类有 n_c 个观测, 非样本/维)")
    results[f"R7_{nm}"] = {"classes": len(cls), "nc_min": int(cnts.min()),
                           "nc_max": int(cnts.max()),
                           "perclass_var_relSE_mean": float(se)}

# ---- 保存 ----
results["metrics"] = M
json.dump(results, open("round2_results.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"DONE {len(M)} metrics -> round2_results.json")
