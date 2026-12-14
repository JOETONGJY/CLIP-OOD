# -*- coding: utf-8 -*-
"""
CCFP task M1: CUB train_core per-dimension Fisher discriminability score.
Read-only descriptive statistics: no training, no nn.Module, no accuracy eval, no repo writes.

Formula (verbatim from design):
    mu_j         = overall mean of z_ij over train_core
    mu_cj        = class-c mean of z_ij
    VarBetween_j = sum_c (n_c/N) * (mu_cj - mu_j)^2
    VarWithin_j  = sum_c (n_c/N) * mean_{i in c}(z_ij - mu_cj)^2
    F_j          = VarBetween_j / (VarWithin_j + eps)

Preprocessing (as specified): feats -> float32 -> per-row L2 normalize (eps 1e-8);
only split['train_core'] global indices are used; heldout_val untouched.
Moments are accumulated in float64 (preprocessing itself kept exactly in float32
as specified); a float32 recomputation of F is reported as a numerical cross-check.
Run: D:/anaconda3/envs/trl4060/python.exe -I C:/Users/pc/AppData/Local/Temp/ccfp_m1_fisher_cub.py
"""
import torch
import numpy as np

REPO = r"F:\CLIP-OOD"
NORM_EPS = 1e-8


def load_pt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def l2norm_rows(x, eps=NORM_EPS):
    x = x.float()
    nrm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return x / torch.clamp(nrm, min=eps)


def eps_tag(e):
    return "0" if e == 0 else f"{e:g}".replace("e-0", "e-")


# ---------- data preparation (shared block across M tasks) ----------
train = load_pt(REPO + r"\cache\CUB_train.pt")
aug = load_pt(REPO + r"\cache\CUB_train_aug.pt")

feats = train["feats"]      # fp16, unnormalized
labels = train["labels"]    # int64
split = aug["split"]
tc = torch.as_tensor(split["train_core"], dtype=torch.long)
print(f"SANITY feats {tuple(feats.shape)} {feats.dtype} | labels {tuple(labels.shape)} | "
      f"train_core {tc.numel()} | heldout_val {len(split['heldout_val'])}")

lab_eq = bool((torch.as_tensor(aug["labels"], dtype=torch.long) == labels).all())
print(f"SANITY labels_match_aug {lab_eq}")

raw_nrm = torch.linalg.vector_norm(feats.float(), dim=1)
print(f"SANITY raw_feat_norm_min {raw_nrm.min().item():.6g} raw_feat_norm_max {raw_nrm.max().item():.6g} (train cache unnormalized confirmed)")

z_all = l2norm_rows(feats)  # float32, row-normalized (5990, 768)
clean = aug["clean_feats"]  # already-normalized fp16 cache
diff = (z_all.half().float() - clean.float()).abs()
cn = torch.linalg.vector_norm(clean.float(), dim=1)
print(f"SANITY clean_feats_vs_normed_train_maxabsdiff {diff.max().item():.6g} | "
      f"clean_feats_norm_min {cn.min().item():.6g} clean_feats_norm_max {cn.max().item():.6g}")

z = z_all[tc].double()  # float64 copy for moment computation (preprocessing done in float32 as specified)
y = torch.as_tensor(labels, dtype=torch.long)[tc]
N, D = z.shape
classes, counts = torch.unique(y, return_counts=True)
C = int(classes.numel())
print(f"SANITY N {N} D {D} C {C} class_size_min {int(counts.min())} class_size_max {int(counts.max())}")


def fisher_parts(zmat, yvec):
    n_, d_ = zmat.shape
    mu = zmat.mean(dim=0)
    vb = torch.zeros(d_, dtype=zmat.dtype)
    vw = torch.zeros(d_, dtype=zmat.dtype)
    for c in torch.unique(yvec).tolist():
        m = yvec == c
        n_c = int(m.sum())
        zc = zmat[m]
        mu_c = zc.mean(dim=0)
        vb += (n_c / n_) * (mu_c - mu) ** 2
        vw += (n_c / n_) * ((zc - mu_c) ** 2).mean(dim=0)
    return vb, vw


vb, vw = fisher_parts(z, y)

EVAL_EPS = (0.0, 1e-8, 1e-6, 1e-4)
Fmap = {e: (vb / (vw + e)).numpy() for e in EVAL_EPS}

BASE = 1e-8
f = Fmap[BASE]

# float32 cross-check at base eps
vb32, vw32 = fisher_parts(z_all[tc], y)
f32 = (vb32 / (vw32 + BASE)).numpy()
rel = np.abs(f32 - f) / np.maximum(np.abs(f), 1e-300)
print(f"SANITY float32_vs_float64_maxrelF {rel.max():.6g}")


def pct(a, q):
    return float(np.percentile(a, q))  # linear interpolation


print("METHOD percentiles numpy.percentile linear | dims 0-based 0..767")


def emit(name, v, note=None):
    s = f"{float(v):.6g}" if isinstance(v, float) else str(v)
    print(f"METRIC {name} {s}" + (f" | note: {note}" if note else ""))


emit("fisher_max", float(f.max()))
emit("fisher_p99", pct(f, 99))
emit("fisher_p95", pct(f, 95))
emit("fisher_median", pct(f, 50))
emit("fisher_p5", pct(f, 5))
emit("fisher_min", float(f.min()))

order = np.argsort(-f)
top20 = order[:20]
emit("fisher_top20_dims", float(len(top20)),
     note="0-based dims desc: " + ",".join(str(int(d)) for d in top20))
emit("fisher_top20_min_value", float(f[top20].min()))

# eps sensitivity sweep
for e in EVAL_EPS:
    fe = Fmap[e]
    n_bad = int((~np.isfinite(fe)).sum())
    top1 = int(np.argmax(fe))
    print(f"EPS eps={eps_tag(e)} all_finite={n_bad == 0} n_nonfinite={n_bad} "
          f"median={float(np.median(fe)):.6g} top1_dim={top1} top1_value={float(fe[top1]):.6g} "
          f"min={float(fe.min()):.6g}")
    emit(f"fisher_median_eps{eps_tag(e)}", float(np.median(fe)))
    emit(f"fisher_top1_eps{eps_tag(e)}", float(fe[top1]))
    emit(f"fisher_top1dim_eps{eps_tag(e)}", float(top1))

t1 = int(order[0])
emit("fisher_varbetween_top1dim", float(vb[t1].item()), note=f"dim {t1} (top1 at eps=1e-8)")
emit("fisher_varwithin_top1dim", float(vw[t1].item()), note=f"dim {t1} (top1 at eps=1e-8)")

# top20 spatial clustering in dim index space
sd = np.sort(top20)
gaps = np.diff(sd)
print(f"CLUSTER top20_sorted_dims {sd.tolist()} | min_gap {int(gaps.min())} max_gap {int(gaps.max())} "
      f"adjacent_pairs {int((gaps == 1).sum())} gap_le3 {int((gaps <= 3).sum())} span {int(sd[-1] - sd[0])}")

# distribution shape hints
med = pct(f, 50)
print(f"SHAPE p75 {pct(f, 75):.6g} p90 {pct(f, 90):.6g} p99 {pct(f, 99):.6g} "
      f"p99_over_median {pct(f, 99) / max(med, 1e-300):.6g} max_over_median {float(f.max()) / max(med, 1e-300):.6g} "
      f"frac_within_2x_median {float(((f >= med / 2) & (f <= 2 * med)).mean()):.6g} "
      f"frac_below_half_median {float((f < med / 2).mean()):.6g}")
print("DONE")
