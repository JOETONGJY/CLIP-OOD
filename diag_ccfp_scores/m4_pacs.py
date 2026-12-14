# M4: PACS 对照 + 类别条件统计量的样本支撑 (只读描述统计; 不训练/不评估/不写仓库文件)
# 运行: D:/anaconda3/envs/trl4060/python.exe -I m4_pacs_stats.py
# 公式 (设计方逐字给定, 与 M1/M2 同式, eps=1e-8, 统计在 float64 上计算):
#   Fisher:    F_j = sum_c n_c*(mu_{c,j}-mu_j)^2 / ( sum_c sum_{i in c} (z_{i,j}-mu_{c,j})^2 + eps )
#              (分子=类别间加权平方和, 分母=类别内合并平方和; 常数因子约掉, 等价于总体方差比)
#   Stability: S_j = 1 - E_{i,a}[(clean_{i,j}-aug_{a,i,j})^2] / ( E_i[clean_{i,j}^2] + eps )
#              (aug_feats 为 7 个增强视图 dict; 对 (i,a) 合并求期望, 与逐视图稳定性的均值恒等)
# 统一预处理: feats->float32 后逐行 L2 归一化 (分母 clamp min=1e-8);
#   Fisher 用 PACS_train.pt 的 feats (归一化后); 配对稳定性用 train_aug 的 clean/aug (已归一化, 仅确认范数);
#   只取 split['train_core'] 全局下标, 不碰 heldout_val。
import torch
import numpy as np

EPS = 1e-8

def load(p):
    try:
        return torch.load(p, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(p, map_location="cpu")

def f6(x):
    return format(float(x), ".6g")

tr = load(r"F:\CLIP-OOD\cache\PACS_train.pt")
aug = load(r"F:\CLIP-OOD\cache\PACS_train_aug.pt")

# ---------- 结构事实 ----------
print("[STRUCT] PACS_train.pt keys:", sorted(tr.keys()))
print("[STRUCT] PACS_train_aug.pt keys:", sorted(aug.keys()))
feats = tr["feats"]            # 期望 (1336,768) fp16
labels_tr = tr["labels"].long()
cf = aug["clean_feats"]        # 期望 (1336,768) fp16
af_dict = aug["aug_feats"]     # dict: 7 views, each (1336,768) fp16
labels_aug = aug["labels"].long()
split = aug["split"]
print("[STRUCT] labels train==aug:", torch.equal(labels_tr, labels_aug))
aug_views = sorted(af_dict.keys())
print("[STRUCT] aug views:", aug_views)

idx = torch.as_tensor(split["train_core"], dtype=torch.long)
idx_h = torch.as_tensor(split["heldout_val"], dtype=torch.long)  # 仅记录数量, 不取数
print("[STRUCT] split: train_core=%d heldout_val=%d cache_rows=%d"
      % (idx.numel(), idx_h.numel(), feats.shape[0]))
print("[ANOMALY] task text says PACS train_core=1336; actual split['train_core']=%d, heldout_val=%d;"
      " 1336 is the FULL cache rows (train_core+heldout_val). Per the heldout isolation rule,"
      " ALL statistics below use only the %d train_core indices." % (idx.numel(), idx_h.numel(), idx.numel()))

# ---------- 预处理 ----------
fn = torch.norm(feats.float(), dim=1)
print("[NORM] PACS_train.pt feats row-L2 (unnormalized expected): mean=%s min=%s max=%s"
      % (f6(fn.mean()), f6(fn.min()), f6(fn.max())))

def l2norm_rows(x, eps=EPS):
    n = torch.norm(x, dim=1, keepdim=True)
    return x / torch.clamp(n, min=eps)

feats_n = l2norm_rows(feats.float())

cn = torch.norm(cf.float(), dim=1)
print("[NORM] train_aug clean_feats row-L2 (already normalized, confirm only): mean=%s min=%s max=%s"
      % (f6(cn.mean()), f6(cn.min()), f6(cn.max())))
for v in aug_views:
    t = af_dict[v].float()
    nn_ = torch.norm(t, dim=1)
    print("[NORM] aug_feats[%s] row-L2: mean=%s min=%s max=%s"
          % (v, f6(nn_.mean()), f6(nn_.min()), f6(nn_.max())))

X = feats_n[idx].double().numpy()   # (N,768) normalized train_core features, numpy float64
y = labels_tr[idx].numpy()
N, D = X.shape
print("[DATA] X shape=%s classes=%s" % (tuple(X.shape), sorted(set(y.tolist()))))

# ---------- 类别计数 ----------
classes = np.unique(y)
counts = {int(c): int((y == c).sum()) for c in classes}
print("[COUNTS] n_c per class:", counts, "total:", int(N))

# ---------- Fisher 逐维 ----------
mu = X.mean(axis=0)
between = np.zeros(D)
within = np.zeros(D)
for c in classes:
    Xc = X[y == c]
    muc = Xc.mean(axis=0)
    between += Xc.shape[0] * (muc - mu) ** 2
    within += ((Xc - muc) ** 2).sum(axis=0)
F = between / (within + EPS)
fisher_median = float(np.median(F))
top1 = int(np.argmax(F))
fisher_top1_value = float(F[top1])

# ---------- Stability 逐维 (7 视图对 (i,a) 合并求期望) ----------
Zc = cf.double()[idx].numpy()
diff2 = np.zeros(D)
for v in aug_views:
    Za = af_dict[v].double()[idx].numpy()
    diff2 += ((Zc - Za) ** 2).mean(axis=0)
diff2 /= len(aug_views)
z2 = (Zc ** 2).mean(axis=0)
S = 1.0 - diff2 / (z2 + EPS)
stab_median = float(np.median(S))

# ---------- Pearson(F, S) ----------
r = float(np.corrcoef(F, S)[0, 1])

# ---------- 各类类内逐维方差向量的类间离散度 ----------
V = np.stack([X[y == c].var(axis=0, ddof=0) for c in classes])  # (C,768)
Vbar = V.mean(axis=0)
num = np.mean(np.linalg.norm(V - Vbar[None, :], axis=1))
den = np.mean(np.linalg.norm(V, axis=1))
disp = float(num / den)

# ---------- 二元 Fisher (类 c vs rest, 同逐维公式) ----------
binmeans = []
for c in classes:
    m = (y == c)
    n1 = int(m.sum())
    n0 = N - n1
    m1 = X[m].mean(axis=0)
    m0 = X[~m].mean(axis=0)
    bet = n1 * (m1 - mu) ** 2 + n0 * (m0 - mu) ** 2
    wit = ((X[m] - m1) ** 2).sum(axis=0) + ((X[~m] - m0) ** 2).sum(axis=0)
    Fb = bet / (wit + EPS)
    binmeans.append(float(Fb.mean()))
binrange = float(max(binmeans) - min(binmeans))

# ---------- 结果 (6 位有效数字) ----------
print("METRIC pacs_fisher_median = %s" % f6(fisher_median))
print("METRIC pacs_fisher_top1dim = %d (0-based)" % top1)
print("METRIC pacs_fisher_top1_value = %s" % f6(fisher_top1_value))
print("METRIC pacs_stab_median = %s" % f6(stab_median))
print("METRIC pacs_corr_pearson_FS = %s" % f6(r))
print("METRIC pacs_class_counts = %d | n_c=%s" % (N, counts))
print("METRIC pacs_perclass_within_dispersion = %s" % f6(disp))
for i, bv in enumerate(binmeans):
    print("METRIC pacs_binfisher_c%d = %s" % (i, f6(bv)))
print("METRIC pacs_binfisher_range = %s" % f6(binrange))
print("SANITY F range=[%s, %s]  S range=[%s, %s]  anyNaN(F)=%s anyNaN(S)=%s"
      % (f6(F.min()), f6(F.max()), f6(S.min()), f6(S.max()),
         str(bool(np.isnan(F).any())), str(bool(np.isnan(S).any()))))