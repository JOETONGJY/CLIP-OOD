# M2: CUB paired-augmentation stability score (descriptive statistics only).
# Formula (given verbatim by the design side):
#   Delta2_j = mean_{i in train_core, a in 7 views} [(z_ij - z_a_ij)^2]   (cross-view average)
#   Z2_j     = mean_{i in train_core} [z_ij^2]                            (per-dim mean square of clean)
#   S_j      = 1 - Delta2_j / (Z2_j + 1e-8)
# No training, no accuracy evaluation, no nn.Module, no repo modification.

import torch
import numpy as np

torch.manual_seed(0)
torch.set_grad_enabled(False)

AUG_PATH = "F:/CLIP-OOD/cache/CUB_train_aug.pt"
VIEWS = ["solarize", "equalize", "posterize", "autocontrast",
         "grayscale", "blur", "colorjitter"]
EPS_NORM = 1e-8
EPS_S = 1e-8


def l2prep(t: torch.Tensor) -> torch.Tensor:
    # unified preprocessing: -> float32, per-row L2 normalize with eps 1e-8
    x = t.float()
    n = torch.norm(x, dim=1, keepdim=True)
    return x / torch.clamp(n, min=EPS_NORM)


def fmt(v) -> str:
    return "%.6g" % (float(v),)


def ranks(v: np.ndarray) -> np.ndarray:
    # average ranks for Spearman (no ties expected, but safe)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), dtype=np.float64)
    r[order] = np.arange(len(v), dtype=np.float64)
    return r


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return pearson(ranks(a), ranks(b))


def topk_set(v: np.ndarray, k: int) -> set:
    idx = np.argsort(-v)[:k]
    return set(idx.tolist())


def main() -> None:
    d = torch.load(AUG_PATH, map_location="cpu")
    clean_all = d["clean_feats"]
    aug_all = d["aug_feats"]
    split = d["split"]

    idx = torch.as_tensor(split["train_core"], dtype=torch.long)
    N = idx.numel()
    D = clean_all.shape[1]
    print("== setup ==")
    print("train_core_n=%d  heldout_val_n=%d  dim=%d" % (N, len(split["heldout_val"]), D))
    assert set(VIEWS) == set(aug_all.keys()), "view keys mismatch"

    # norm confirmation of stored (already normalized) arrays before preprocessing
    cn = torch.norm(clean_all.float(), dim=1)
    print("clean_norm_dev_max=%.6g" % float((cn - 1.0).abs().max()))
    for a in VIEWS:
        an = torch.norm(aug_all[a].float(), dim=1)
        print("norm_dev_max[%s]=%.6g" % (a, float((an - 1.0).abs().max())))

    clean = l2prep(clean_all)[idx]                    # (N, D) float32
    augs = {a: l2prep(aug_all[a])[idx] for a in VIEWS}  # (N, D) float32 each

    # formula, float64 accumulation of float32 inputs
    clean64 = clean.double()
    Z2 = (clean64 * clean64).mean(dim=0)              # (D,)
    S_views = {}
    D2_views = {}
    for a in VIEWS:
        diff = clean64 - augs[a].double()
        D2_a = (diff * diff).mean(dim=0)              # (D,) mean over i
        D2_views[a] = D2_a
        S_views[a] = 1.0 - D2_a / (Z2 + EPS_S)
    Delta2 = torch.stack([D2_views[a] for a in VIEWS], dim=0).mean(dim=0)  # (D,)
    S = 1.0 - Delta2 / (Z2 + EPS_S)                   # cross-view S, (D,)

    S_np = S.numpy()
    Sv_np = {a: S_views[a].numpy() for a in VIEWS}
    Sviewmean_np = np.mean([Sv_np[a] for a in VIEWS], axis=0)

    print("== anomaly checks ==")
    print("nan_S=%d  nan_Sviewmean=%d  Z2_min=%.6g  Z2_max=%.6g  Delta2_min=%.6g  Delta2_max=%.6g" % (
        int(np.isnan(S_np).sum()), int(np.isnan(Sviewmean_np).sum()),
        float(Z2.min()), float(Z2.max()), float(Delta2.min()), float(Delta2.max())))
    print("S_allzero=%d  S_gt0=%d  S_gt0.5=%d  S_gt0.9=%d  S_lt0=%d" % (
        int(np.all(S_np == 0)), int((S_np > 0).sum()), int((S_np > 0.5).sum()),
        int((S_np > 0.9).sum()), int((S_np < 0).sum())))

    print("== M2 cross-view stability distribution (over 768 dims) ==")
    print("stab_max=%s" % fmt(S_np.max()))
    print("stab_p99=%s" % fmt(np.percentile(S_np, 99)))
    print("stab_p95=%s" % fmt(np.percentile(S_np, 95)))
    print("stab_median=%s" % fmt(np.percentile(S_np, 50)))
    print("stab_p5=%s" % fmt(np.percentile(S_np, 5)))
    print("stab_min=%s" % fmt(S_np.min()))
    print("stab_mean=%s  stab_std=%s" % (fmt(S_np.mean()), fmt(S_np.std(ddof=0))))

    order = np.argsort(-S_np)
    top20 = order[:20]
    print("== top-20 dims by cross-view S ==")
    print("stab_top20_dims=%s" % (",".join(str(int(t)) for t in top20)))
    print("stab_top20_min_value=%s" % fmt(S_np[top20[-1]]))
    print("stab_top20_max_value=%s" % fmt(S_np[top20[0]]))

    print("== per-view mean of S^a_j (mean over dims) ==")
    for a in VIEWS:
        print("stab_mean_%s=%s" % (a, fmt(Sv_np[a].mean())))
    for a in VIEWS:
        print("stab_p5_%s=%s stab_p95_%s=%s stab_min_%s=%s stab_max_%s=%s" % (
            a, fmt(np.percentile(Sv_np[a], 5)), a, fmt(np.percentile(Sv_np[a], 95)),
            a, fmt(Sv_np[a].min()), a, fmt(Sv_np[a].max())))

    print("== instructed overlap: top50(cross-view S) vs top50(per-view-mean S) ==")
    t_cross = topk_set(S_np, 50)
    t_vm = topk_set(Sviewmean_np, 50)
    print("stab_top50_overlap=%d" % len(t_cross & t_vm))
    print("identical_vectors_max_absdiff=%.6g" % float(np.abs(S_np - Sviewmean_np).max()))

    print("== view-ranking consistency (extra descriptive) ==")
    for a in VIEWS:
        ta = topk_set(Sv_np[a], 50)
        print("spearman(%s, cross)=%s pearson(%s, cross)=%s top50_overlap(%s, cross)=%d" % (
            a, fmt(spearman(Sv_np[a], S_np)), a, fmt(pearson(Sv_np[a], S_np)),
            a, len(ta & t_cross)))
    # pairwise among the 7 views
    ovs = []
    sps = []
    for i in range(len(VIEWS)):
        for j in range(i + 1, len(VIEWS)):
            ta, tb = topk_set(Sv_np[VIEWS[i]], 50), topk_set(Sv_np[VIEWS[j]], 50)
            ovs.append(len(ta & tb))
            sps.append(spearman(Sv_np[VIEWS[i]], Sv_np[VIEWS[j]]))
    print("pairwise_top50_overlap_min=%d max=%d mean=%.6g" % (min(ovs), max(ovs), float(np.mean(ovs))))
    print("pairwise_spearman_min=%s max=%s mean=%s" % (fmt(min(sps)), fmt(max(sps)), fmt(float(np.mean(sps)))))

    # distribution shape detail: deciles and mean cosine per view
    print("== shape detail ==")
    dec = np.percentile(S_np, [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    print("deciles=%s" % ",".join(fmt(v) for v in dec))
    zsum = float(Z2.sum())
    dsum = float(Delta2.sum())
    print("Z2_sum=%.6g (unit-norm sanity, expect ~1)" % zsum)
    print("Delta2_sum=%.6g  mean_paired_cosine=%.6g" % (
        dsum, 1.0 - dsum / 2.0))
    for a in VIEWS:
        cos = float((clean64 * augs[a].double()).sum(dim=1).mean())
        print("mean_cosine[%s]=%.6g" % (a, cos))
    # skewness of S
    m = S_np.mean(); sd = S_np.std()
    print("skew_S=%.6g" % float(((S_np - m) ** 3).mean() / (sd ** 3 + 1e-300)))
    # where do top dims sit: Z2 share of top20
    print("top20_Z2_share=%.6g" % float(Z2[top20].sum() / zsum))
    print("top20_Z2share_gt_dims_expect_uniform=%.6g" % (20.0 / D * zsum / zsum))


if __name__ == "__main__":
    main()
