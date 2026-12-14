# M3: CUB cross-analysis — Fisher discriminativity F_j vs augmentation stability S_j
# Read-only descriptive statistics: no training, no model, no repo modification.
# Formulas fixed verbatim by design side (eps = 1e-8):
#   F_j = sigma2_between,j / (sigma2_within,j + eps)
#     sigma2_between,j = sum_c n_c (mu_cj - mu_j)^2 / N        (class-size-weighted between variance;
#                              together with 'within' it is the canonical ANOVA decomposition,
#                              between + within = total variance)
#     sigma2_within,j  = sum_i (z_ij - mu_{y_i,j})^2 / N       (pooled within-class variance)
#   S_j = 1 - E[(z_ij - z_ij^(a))^2] / (E[z_ij^2] + eps)
#     z = clean_feats, z^(a) = augmented view; expectation over ALL observed
#     clean-aug pairs (7 photometric transforms x train_core samples), since
#     aug_feats is a dict of 7 per-transform tensors.
# Data handling (fixed by task):
#   - CUB_train.pt feats are fp16 UNNORMALIZED -> float32->float64 stats pipeline,
#     per-row L2 normalization with eps guard 1e-8; only split['train_core'] rows used.
#   - CUB_train_aug.pt clean_feats/aug_feats are stored ALREADY normalized: norms are
#     only re-confirmed (no re-normalization applied).
#   - CUB_train.pt has no 'split' key; the split lives in CUB_train_aug.pt (verified).
#     Label agreement between the two caches on train_core rows is asserted.
#   - heldout_val rows are never touched.

import torch
import numpy as np

EPS = 1e-8
CACHE = r"F:\CLIP-OOD\cache"

def sig(x):
    return f"{float(x):.6g}"

def pearson(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))

def rankdata_avg(x):
    # 1-based average ranks with tie handling (definition of ranks used by Spearman)
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks

def spearman(a, b):
    return pearson(rankdata_avg(a), rankdata_avg(b))

# ---------- load ----------
tr = torch.load(CACHE + r"\CUB_train.pt", map_location="cpu")
aug = torch.load(CACHE + r"\CUB_train_aug.pt", map_location="cpu")
print("CUB_train.pt keys:", sorted(tr.keys()))
print("CUB_train_aug.pt keys:", sorted(aug.keys()))
print("aug transforms:", sorted(aug["aug_feats"].keys()))

idx = torch.as_tensor(aug["split"]["train_core"], dtype=torch.long)
print("train_core size:", int(idx.numel()), "| heldout_val size:", int(len(aug["split"]["heldout_val"])))

y = tr["labels"][idx].long()
assert torch.equal(y, aug["labels"][idx].long()), "label mismatch between caches on train_core"

# ---------- preprocessing ----------
f = tr["feats"][idx].float()                      # fp16 -> float32, UNNORMALIZED
nrm = f.norm(dim=1)
f = f / torch.clamp(nrm, min=EPS).unsqueeze(1)    # per-row L2, eps 1e-8
print("train feats raw norms: min %.6g max %.6g" % (float(nrm.min()), float(nrm.max())))
print("after L2: norm min %.6g max %.6g" % (float(f.norm(dim=1).min()), float(f.norm(dim=1).max())))

clean = aug["clean_feats"][idx].double()          # stored normalized; confirm only
nrm_c = clean.norm(dim=1)
views = [aug["aug_feats"][k][idx].double() for k in sorted(aug["aug_feats"].keys())]
nrm_v = torch.stack([v.norm(dim=1) for v in views])
worst = max(
    float((nrm_c - 1).abs().max()),
    float((nrm_v - 1).abs().max()),
)
print("clean norm |dev from 1| max: %.6g ; aug views |dev| max: %.6g" % (float((nrm_c - 1).abs().max()), float((nrm_v - 1).abs().max())))
print("=> stored-aug normalization check deviation (worst):", sig(worst), "(no re-normalization applied)")

N, D = f.shape
C = int(y.max().item()) + 1
present = torch.unique(y)
Cp = int(present.numel())
print(f"N={N} D={D} label_max+1={C} classes_present={Cp}")

# all statistics in float64
f64 = f.double()

# ---------- F_j ----------
mu = f64.mean(dim=0)
mu_c = torch.zeros(Cp, D, dtype=torch.float64)
cnt = torch.zeros(Cp, dtype=torch.float64)
mu_c.index_add_(0, torch.searchsorted(present, y).long(), f64)
cnt.index_add_(0, torch.searchsorted(present, y).long(), torch.ones(N, dtype=torch.float64))
mu_c = mu_c / cnt.unsqueeze(1)
ylocal = torch.searchsorted(present, y).long()

between = ((mu_c - mu.unsqueeze(0)) ** 2 * cnt.unsqueeze(1)).sum(dim=0) / N
within = ((f64 - mu_c[ylocal]) ** 2).sum(dim=0) / N
F = (between / (within + EPS)).numpy()

# unweighted-between variant (robustness check only, printed, not reported)
between_u = ((mu_c - mu.unsqueeze(0)) ** 2).sum(dim=0) / Cp
F_u = (between_u / (within + EPS)).numpy()

# ---------- S_j (pooled over all 7 x N clean-aug pairs) ----------
diff_acc = torch.zeros(D, dtype=torch.float64)
for v in views:
    diff_acc += ((clean - v) ** 2).sum(dim=0)
E_diff = diff_acc / (N * len(views))
E_self = (clean ** 2).mean(dim=0)
S = (1.0 - E_diff / (E_self + EPS)).numpy()

# mean-of-views variant (robustness check only)
Am = torch.stack(views).mean(dim=0)
S_mv = (1.0 - ((clean - Am) ** 2).mean(dim=0) / (E_self + EPS)).numpy()

fn, sn = F, S

# ---------- required reports ----------
corr_p = pearson(fn, sn)
corr_s = spearman(fn, sn)

topF = set(np.argsort(-fn)[:50].tolist())
topS = set(np.argsort(-sn)[:50].tolist())
overlap = len(topF & topS)

p90S, p10F = np.percentile(sn, 90), np.percentile(fn, 10)
p90F, p10S = np.percentile(fn, 90), np.percentile(sn, 10)
stable_useless = int(((sn >= p90S) & (fn <= p10F)).sum())
disc_unstable = int(((fn >= p90F) & (sn <= p10S)).sum())

# fisher_top50_vs_classmean: subspace = top50(F) dims, projected vectors
sub = np.array(sorted(topF))
fs = f64[:, sub]
mu_s = fs.mean(dim=0)
mu_c_s = mu_c[:, sub]
between_term = float(((mu_c_s - mu_s.unsqueeze(0)) ** 2).sum(dim=1).mean())  # mean_c over present classes
within_term = float(((fs - mu_c_s[ylocal]) ** 2).sum(dim=1).mean())          # mean_i over samples
ratio = between_term / within_term

# ---------- output ----------
print("\n===== M3 CUB required results =====")
print("corr_pearson_FS           =", sig(corr_p))
print("corr_spearman_FS          =", sig(corr_s))
print("overlap_top50_FS          =", overlap)
print("stable_but_useless        =", stable_useless, "(%.6g%% of 768 dims)" % (100.0 * stable_useless / D))
print("discriminative_but_unstable =", disc_unstable, "(%.6g%% of 768 dims)" % (100.0 * disc_unstable / D))
print("fisher_top50_vs_classmean =", sig(ratio))
print("[ctx] between_term(top50F subspace) =", sig(between_term))
print("[ctx] within_term(top50F subspace)  =", sig(within_term))
print("[ctx] F range:", sig(fn.min()), "..", sig(fn.max()), "| p10/p50/p90:", sig(p10F), sig(np.percentile(fn, 50)), sig(p90F))
print("[ctx] S range:", sig(sn.min()), "..", sig(sn.max()), "| p10/p50/p90:", sig(p10S), sig(np.percentile(sn, 50)), sig(p90S))
print("[ctx] dims with S<=0 (aug flips sign energy):", int((sn <= 0).sum()))
print("[robustness] corr_pearson(F_unweighted_between, S) =", sig(pearson(F_u, sn)),
      "| corr_pearson(F, S_meanview) =", sig(pearson(fn, S_mv)),
      "| overlap top50(F,S_meanview) =", len(set(np.argsort(-fn)[:50]) & set(np.argsort(-S_mv)[:50])))
print("[robustness] stable_useless under S_meanview:", int(((S_mv >= np.percentile(S_mv, 90)) & (fn <= p10F)).sum()))
