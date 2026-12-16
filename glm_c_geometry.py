# -*- coding: utf-8 -*-
"""GLM Session C · 特征几何结构与白化机制诊断 (只读 train_core; CPU only)。

外审任务 (doc/GPT/第四章_六条路线与GLM并行任务.md §4 Session C):
  比较总体/类内/增强差分散布的特征谱、有效秩和类间中心距离变化;
  比较白化前后同图增强的余弦漂移与最近异类原型间隔。
不读取目标标签做选参; 不训练; 不写模型文件。
概念生成: CUDA_VISIBLE_DEVICES=-1 于本文件最顶部设置 (先于 torch/clip 导入),
CLIP 文本编码走 CPU —— 与历史 GPU 编码存在 float 舍入差异, 见输出 note。

白化实现与 model/ch4_candidates.py prototype_heads 的 within 模式逐字对齐
(经 3 个审查子智能体核对)。第三轮代码审查修复:
  - 缓存键 feats→clean_feats (train_aug 缓存无 feats);
  - 增强差分 broadcast 轴 (unsqueeze(0));
  - 有效秩定义: 直接归一化协方差特征值 (p=λ/Σλ, 不再平方), float64 熵 + 零值掩码
    (float32 下 clamp 下溢会产生 0*log0=NaN, 实测 CUB/PACS 谱含精确零特征值);
  - margin_raw 用原始空间独立构造的 bank (原实现跨空间点积无效);
  - margin 的 own 与 nearest 统一用 bank 口径 (与部署打分一致);
  - 漂移对比增加 center+normalize 对照臂 (分离白化净效应与仅中心化效应);
  - 类间中心距离附各自空间类均值范数 (尺度可比性);
  - within 谱改用未中心化二阶矩 (与被白化矩阵同口径);
  - 补 prototype_heads 的 missing-class 守卫。
运行: set CUDA_VISIBLE_DEVICES=-1 && D:/anaconda3/envs/trl4060/python.exe -I glm_c_geometry.py
输出: experiment_results/glm_c_geometry.json
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # 必须先于 torch/clip 导入

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import clip  # noqa: E402

from probe_concept_metric import CONCEPTS  # noqa: E402  # 权威概念表路径

REPO = Path(".")
DATASETS = ["CUB", "PACS", "AWA2"]
OUTPUT = Path("experiment_results/glm_c_geometry.json")


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def concept_names(ds):
    path = Path("data") / CONCEPTS[ds]
    encoding = "cp936" if ds == "AWA2" else "utf8"   # AWA2 含非 ASCII 类名 (历史约定)
    return list(dict.fromkeys(s.rstrip() for s in path.read_text(encoding=encoding).splitlines()))


def effective_rank(eigenvalues):
    """Roy–Vetterli 有效秩: p = λ/Σλ (协方差特征值直接归一化, 不平方), float64 熵。"""
    v = eigenvalues.double().clamp_min(0)
    s = v.sum()
    if s <= 0:
        return float("nan")
    p = v / s
    nz = p[p > 0]
    ent = -(nz * nz.log()).sum()
    return float(ent.exp())


def spectrum(matrix, centered=True):
    """协方差/二阶矩谱 (特征值降序) 与有效秩。within 口径用 centered=False
    (与被白化的未中心化二阶矩矩阵同口径)。"""
    m = matrix - matrix.mean(0, keepdim=True) if centered else matrix
    vals = torch.linalg.eigvalsh(m.T @ m / len(m)).clamp_min(0).flip(0)
    return vals, effective_rank(vals)


def balanced_whitening(samples, labels):
    """复刻 prototype_heads within 模式 (含 missing-class 守卫)。"""
    nv, n, k = samples.shape
    onehot = F.one_hot(labels).to(samples)
    counts = onehot.sum(0)
    if (counts == 0).any():
        raise ValueError("missing class")
    weights = onehot / counts
    mu = weights.T @ samples.mean(0)                 # (C, k) 类均值
    center = mu.mean(0)
    flat = samples.flatten(0, 1)
    scale = weights.sum(1).repeat(nv).sqrt()[:, None]
    origin = mu[labels].repeat(nv, 1)
    d = (flat - origin) * scale
    cov = d.T @ d                                    # 未中心化二阶矩 (与参照一致)
    values, vectors = torch.linalg.eigh(cov)
    reg = values.mean().clamp_min(1e-8)
    w = (vectors * (values.clamp_min(0) + reg).rsqrt()) @ vectors.T
    return w, center


def main():
    device = "cpu"
    model, _ = clip.load("ViT-L/14", device=device)
    out = {"device": "cpu (CUDA_VISIBLE_DEVICES=-1)",
           "note": "CLIP 文本编码在 CPU 重算, 与历史 GPU 编码存在 float 舍入差异; "
                   "概念 = E @ L2归一化(clean_feats), 无 Adapter (机制隔离); "
                   "只读 train_core, heldout_val/目标域未触碰",
           "datasets": {}}
    for ds in DATASETS:
        names = concept_names(ds)
        with torch.no_grad():
            E = F.normalize(model.encode_text(
                clip.tokenize(names).to(device)).float())
        data = load(REPO / "cache" / f"{ds}_train_aug.pt")
        split = data["split"]
        tc = torch.as_tensor(split["train_core"], dtype=torch.long)
        labels = torch.as_tensor(data["labels"], dtype=torch.long)[tc]

        feats = data["clean_feats"].float()          # train_aug 缓存键 = clean_feats (已归一化)
        feats = feats / torch.clamp(feats.norm(dim=1, keepdim=True), min=1e-8)
        clean_c = (E @ feats[tc].T).T                        # (n, K) 原始概念
        aug_c = []
        for k in sorted(data["aug_feats"].keys()):
            v = data["aug_feats"][k].float()
            v = v / torch.clamp(v.norm(dim=1, keepdim=True), min=1e-8)
            aug_c.append((E @ v[tc].T).T)
        aug_c = torch.stack(aug_c)                           # (7, n, K)
        samples = torch.cat([clean_c.unsqueeze(0), aug_c], 0)  # (8, n, K)

        d_out = {"K": int(clean_c.shape[1]), "n": int(len(clean_c)),
                 "n_views": int(len(aug_c))}

        # ---- 特征谱与有效秩 ----
        sv_overall, er_overall = spectrum(clean_c, centered=True)      # 总体: 中心化协方差
        d_out["overall_eff_rank"] = er_overall
        d_out["overall_spectrum_top5"] = [float(v) for v in sv_overall[:5]]
        nv, n, k = samples.shape
        onehot = F.one_hot(labels).to(samples)
        weights = onehot / onehot.sum(0)
        flat = samples.flatten(0, 1)
        origin = weights.T @ samples.mean(0)
        origin_s = origin[labels].repeat(nv, 1)
        scale = weights.sum(1).repeat(nv).sqrt()[:, None]
        d_within = (flat - origin_s) * scale
        sv_within, er_within = spectrum(d_within, centered=False)      # 类内: 与白化同口径
        d_out["within_eff_rank"] = er_within
        d_out["within_spectrum_top5"] = [float(v) for v in sv_within[:5]]
        d_aug = samples[1:] - samples[0].unsqueeze(0)                  # (7, n, K) 逐视图差分
        sv_aug, er_aug = spectrum(d_aug.flatten(0, 1), centered=False)
        d_out["augdiff_eff_rank"] = er_aug
        d_out["augdiff_spectrum_top5"] = [float(v) for v in sv_aug[:5]]

        # ---- 白化 (与 prototype_heads within 模式逐字对齐) ----
        w, center = balanced_whitening(samples, labels)

        def transform(c):
            return F.normalize((c - center) @ w, dim=-1)

        def center_norm(c):                  # 仅中心化对照臂 (分离白化净效应)
            return F.normalize(c - center, dim=-1)

        tc_clean_t = transform(clean_c)
        tc_aug = torch.stack([transform(a) for a in aug_c])
        tc_clean_c = center_norm(clean_c)
        tc_aug_c = torch.stack([center_norm(a) for a in aug_c])

        # 同图增强余弦漂移: 原始 / 仅中心化对照 / 完整白化 (三臂)
        for arm, tcl, tau in [("raw", clean_c, aug_c),
                              ("center_only", tc_clean_c, tc_aug_c),
                              ("whitened", tc_clean_t, tc_aug)]:
            per_view = F.cosine_similarity(tcl.unsqueeze(0), tau, dim=-1)
            d_out[f"aug_drift_{arm}_mean"] = float(per_view.mean())
            d_out[f"aug_drift_{arm}_view_means"] = [float(v) for v in per_view.mean(1)]

        # 类间中心距离: 白化前后 (附各自类均值范数, 尺度可比性)
        mu_raw = weights.T @ clean_c
        pairs = [(i, j) for i in range(len(mu_raw)) for j in range(i + 1, len(mu_raw))]
        d_out["center_dist_raw_mean"] = float(torch.stack(
            [(mu_raw[i] - mu_raw[j]).norm() for i, j in pairs]).mean())
        d_out["center_dist_raw_meannorm"] = float(mu_raw.norm(dim=1).mean())
        mu_wh = weights.T @ tc_clean_t
        d_out["center_dist_whitened_mean"] = float(torch.stack(
            [(mu_wh[i] - mu_wh[j]).norm() for i, j in pairs]).mean())
        d_out["center_dist_whitened_meannorm"] = float(mu_wh.norm(dim=1).mean())

        # 最近异类原型间隔: own 与 nearest 统一 bank 口径 (与部署打分一致)
        clean_proto = F.normalize(weights.T @ tc_clean_t)
        aug_proto = F.normalize(weights.T @ tc_aug.mean(0))
        bank_w = F.normalize(clean_proto + aug_proto)
        own_w = (tc_clean_t * bank_w[labels]).sum(-1)
        masked_w = tc_clean_t @ bank_w.T
        masked_w.scatter_(1, labels[:, None], -torch.inf)
        margin_w = own_w - masked_w.max(-1).values
        # 原始空间独立构造 bank (raw 模式 = 恒等白化, 与 prototype_heads raw 对齐)
        clean_proto_r = F.normalize(weights.T @ clean_c)
        aug_proto_r = F.normalize(weights.T @ aug_c.mean(0))
        bank_r = F.normalize(clean_proto_r + aug_proto_r)
        own_r = (clean_c * bank_r[labels]).sum(-1)
        masked_r = clean_c @ bank_r.T
        masked_r.scatter_(1, labels[:, None], -torch.inf)
        margin_r = own_r - masked_r.max(-1).values
        # 仅中心化对照
        clean_proto_c = F.normalize(weights.T @ tc_clean_c)
        aug_proto_c = F.normalize(weights.T @ tc_aug_c.mean(0))
        bank_c = F.normalize(clean_proto_c + aug_proto_c)
        own_c = (tc_clean_c * bank_c[labels]).sum(-1)
        masked_c = tc_clean_c @ bank_c.T
        masked_c.scatter_(1, labels[:, None], -torch.inf)
        margin_c = own_c - masked_c.max(-1).values
        for arm, mg in [("raw", margin_r), ("center_only", margin_c), ("whitened", margin_w)]:
            d_out[f"margin_{arm}_mean"] = float(mg.mean())
            d_out[f"margin_{arm}_neg_frac"] = float((mg < 0).float().mean())

        out["datasets"][ds] = d_out
        print(f"[geometry] {ds}: overall_er={d_out['overall_eff_rank']:.2f} "
              f"within_er={d_out['within_eff_rank']:.2f} augdiff_er={d_out['augdiff_eff_rank']:.2f} "
              f"drift raw={d_out['aug_drift_raw_mean']:.4f} "
              f"center={d_out['aug_drift_center_only_mean']:.4f} "
              f"wh={d_out['aug_drift_whitened_mean']:.4f} "
              f"margin raw={d_out['margin_raw_mean']:.4f} "
              f"center={d_out['margin_center_only_mean']:.4f} "
              f"wh={d_out['margin_whitened_mean']:.4f}", flush=True)

    del model
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written {OUTPUT}")


if __name__ == "__main__":
    main()
