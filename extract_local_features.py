"""L1 (§2l 路线 B): 致密局部特征提取诊断 —— 原始 Patch vs 自相关修正注意力对照。

目的 (外审 a7a5444 第 4 节 / §2l 路线 B Phase 1): 检验冻结 CLIP 的局部 Patch 概念响应
能否提供有效局部证据, 以及自相关 (V-V) 修正是否改善空间质量。**受 ResCLIP 启发的
简化实现, 非原方法复现** (修正 = 末层注意力与 V-V 自相似残差的凸组合)。

指标 (逐图, 全部与 CLS 全局特征对照):
  fg_mass      概念质量落在目标 bbox 内的比例 (前景集中度; bbox 来自 bounding_boxes.txt)
  entropy      逐概念 patch 响应分布的归一化熵 (低 = 空间聚焦)
  region_fid   R=16 区域词元聚合特征与 CLS 全局特征的余弦 (L2 压缩保真度)
  disc_F       区域聚合特征逐概念的 ANOVA F 中位数 (判别力)

用法: python extract_local_features.py --dataset CUB --n_images 300 [--alpha 1.0] [--batch 16]
产物: cache/local/CUB_local_diag.pt + local_diag_report.md
"""
import argparse
import hashlib
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import json
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def vv_attention_forward(attn, x, alpha):
    """末层注意力的自相关修正前向: A' = (1-α)·softmax(QKᵀ) + α·softmax(VVᵀ), 输出 A'V。
    受 ResCLIP 启发的简化实现; x 为 block 输入 (L+1, B, C)。"""
    L, B, C = x.shape
    H = attn.num_heads
    dh = C // H
    qkv = F.linear(x, attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)

    def split(t):
        return t.view(L, B, H, dh).permute(2, 1, 0, 3)          # (H, B, L, dh) (P0 修正: 原 (H,L,B,dh) 会算跨 batch 相关性)

    qh, kh, vh = split(q), split(k), split(v)
    A_orig = torch.softmax(qh @ kh.transpose(-2, -1) / math.sqrt(dh), dim=-1)
    S_self = torch.softmax(vh @ vh.transpose(-2, -1) / math.sqrt(dh), dim=-1)
    A_new = (1.0 - alpha) * A_orig + alpha * S_self
    out = (A_new @ vh).permute(2, 1, 0, 3).reshape(L, B, C)     # (H,B,L,dh) → (L,B,C) (P0 修正)
    return F.linear(out, attn.out_proj.weight, attn.out_proj.bias)


def region_pool(tokens, regions):
    """区域词元聚合: 真 r×r 空间块平均 (外审 d1a67d7/cfcf21a 两轮勘误后的正确实现)。
    L=grid² 个 patch (行优先), r×r 个区域, blk=grid//r:
    区域 (i,j) 含行 [i·blk,(i+1)·blk) × 列 [j·blk,(j+1)·blk) 的 patch。
    v1 mean(2)=条带池化; v2 blk=L//(r*r) 维度错误 (256 patch 被排成 4096, reshape 报错)。"""
    B, L, D = tokens.shape
    grid = math.isqrt(L)
    r = math.isqrt(regions)
    assert grid * grid == L and r * r == regions and grid % r == 0, \
        f"region_pool 形状不匹配: L={L} regions={regions}"
    blk = grid // r
    return tokens.reshape(B, r, blk, r, blk, D).mean(dim=(2, 4)).reshape(B, r * r, D)


def bbox_to_crop(bbox, W, H, S=224):
    """P0 修正 (外审 a7a5444 3.2): 预处理 = Resize(短边 S, BICUBIC) + CenterCrop(S)。"""
    bx, by, bw, bh = bbox
    scale = S / min(W, H)
    offx = (W * scale - S) / 2.0
    offy = (H * scale - S) / 2.0
    x0 = bx * scale - offx
    y0 = by * scale - offy
    x1 = (bx + bw) * scale - offx
    y1 = (by + bh) * scale - offy
    return (max(x0, 0.0), max(y0, 0.0), min(x1, float(S)), min(y1, float(S)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CUB")
    ap.add_argument("--n_images", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=1.0, help="V-V 修正的凸组合系数 (1.0=完全替换原始注意力)")
    ap.add_argument("--regions", type=int, default=16, help="L2 区域词元数 R")
    ap.add_argument("--kmeans_iters", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer", type=int, default=23,
                    help="施加 V-V 修正的 resblock 绝对序号 (0 基; 23=末层 ViT-L/14; 空间信息通常中浅层更强)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    import clip  # noqa: E402
    from PIL import Image  # noqa: E402

    sys.argv = [sys.argv[0], "--dataset", a.dataset, "--CLIP_type",
                os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), "--epochs", "1"]
    from args import get_args as _get_args
    from data import get_dataset_classes
    ds_args = _get_args()
    ds_args.device = device
    ds = get_dataset_classes(ds_args)[0]
    sys.argv = [sys.argv[0]]

    # 目标域测试集样本 (逐图路径) —— CUB-Painting 目标域
    n_total = len(ds.annos)
    g = torch.Generator().manual_seed(a.seed)
    pick = torch.randperm(n_total, generator=g)[:a.n_images].tolist()
    paths = [os.path.join(ds.data_root, ds.annos[i].split(",")[0]) for i in pick]
    labels = torch.tensor([int(ds.annos[i].split(",")[1]) for i in pick])

    clip_model, preprocess = clip.load(os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")),
                                       device=device)
    clip_model.eval()
    E = clip_model.encode_text(clip.tokenize(list(ds.concept2id.keys())).to(device)).float().cpu()
    E = E / E.norm(dim=-1, keepdim=True)                      # (K, 768) 联合空间 (CPU, 与逐图统计同侧)
    K = E.size(0)

    # ---- L1: 末块注意力的自相关修正 (实例级 forward 覆盖; 只影响最后一个 resblock) ----
    visual = clip_model.visual
    blocks = visual.transformer.resblocks
    last = blocks[a.layer]
    # clip 包的 ResidualAttentionBlock.attention 是方法 (内部 self.attn 才是 MHA 模块);
    # 实例级覆盖方法, 恢复时回填原绑定方法
    orig_forward = last.attention

    def patched_attn(x):
        return vv_attention_forward(last.attn, x, a.alpha)

    def visual_full(mode):
        """返回整段 visual forward (B, L+1, 768): cls + 256 patch, 过 ln_post + proj。"""
        if mode == "selfcorr":
            last.attention = patched_attn
        else:
            last.attention = orig_forward

        def fwd(x):
            x = x.to(visual.conv1.weight.dtype)              # clip.load 在 CUDA 上为 fp16
            h = visual.conv1(x)
            h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
            cls_tok = visual.class_embedding.to(h.dtype) + torch.zeros(
                h.shape[0], 1, h.shape[2], dtype=h.dtype, device=h.device)
            h = torch.cat([cls_tok, h], dim=1) + visual.positional_embedding.to(h.dtype)
            h = visual.ln_pre(h)                             # P0 (外审 bbcb660): 补 ln_pre
            h = h.permute(1, 0, 2)                           # P0: NLD → LND (此前漏掉, Transformer 实际跑的是跨 batch 注意力)
            h = visual.transformer(h)
            h = h.permute(1, 0, 2)                           # P0: LND → NLD
            h = visual.ln_post(h)                            # 逐 patch 稠密特征: ln_post+proj 施加于全部 token
            if visual.proj is not None:
                h = h @ visual.proj
            return h
        return fwd

    # bbox 表: bounding_boxes.txt 行 = img_id(1基) x y w h; 由 images.txt 建立 文件名→img_id
    bbox_path = os.path.join("data", a.dataset, "CUB_200_2011", "bounding_boxes.txt")
    images_txt = os.path.join("data", a.dataset, "CUB_200_2011", "images.txt")
    name2id = {}
    with open(images_txt, encoding="utf-8") as f:
        for line in f:
            i, p = line.split()
            name2id[os.path.basename(p)] = int(i)
    bboxes = {}
    with open(bbox_path, encoding="utf-8") as f:
        for line in f:
            i, x, y, w, h = line.split()
            bboxes[int(i)] = (float(x), float(y), float(w), float(h))

    def concept_scores(tokens):
        """tokens (B, L, 768) → 每位置概念得分 (B, L, K), L2 归一后点积。"""
        z = tokens.float() / tokens.float().norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return (z @ E.T).cpu()

    stats = {"raw": [], "selfcorr": []}
    T_SOFTMAX = 0.05                                        # P0: 逐概念空间 softmax 温度
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for s in range(0, len(paths), a.batch):
            chunk = paths[s:s + a.batch]
            pils, ids, sizes = [], [], []
            for p in chunk:
                try:
                    im = Image.open(p).convert("RGB")
                    sizes.append(im.size)
                    pils.append(im)
                    ids.append(name2id[os.path.basename(p)])
                except Exception:
                    sizes.append((224, 224))
                    pils.append(Image.new("RGB", (224, 224)))   # 占位 (标记为失败行, 统计中剔除)
                    ids.append(-1)
            x = torch.stack([preprocess(p) for p in pils]).to(device)
            out_raw = visual_full("raw")(x)                    # (B, 257, 768)
            out_corr = visual_full("selfcorr")(x)
            cls_raw, pat_raw = out_raw[:, 0].cpu(), out_raw[:, 1:].cpu()
            cls_corr, pat_corr = out_corr[:, 0].cpu(), out_corr[:, 1:].cpu()
            sc_raw = concept_scores(pat_raw)                   # (B, 256, K)
            sc_corr = concept_scores(pat_corr)
            # 前景质量占比 (bbox 内 mass): bbox 映射到 16×16 patch 网格
            grid = int(math.sqrt(pat_raw.size(1)))
            fg_raw = torch.zeros(x.size(0))
            fg_corr = torch.zeros(x.size(0))
            base_disc = torch.full((x.size(0),), float('nan'))       # 离散面积基线 (P0)
            m_raw = torch.full((x.size(0), K), float('nan'))         # 逐概念前景质量 (P0)
            m_corr = torch.full((x.size(0), K), float('nan'))
            kappa_raw = torch.full((x.size(0), K), float('nan'))     # 逐概念 κ (P0)
            kappa_corr = torch.full((x.size(0), K), float('nan'))
            mass_raw = torch.zeros(x.size(0), K)
            for j, img_id in enumerate(ids):
                # 离散 patch-center mask (P0: 与 fg_mass 同一离散网格, 面积占比连续基线的离散等价)
                if img_id in bboxes:
                    bx, by, bx1, by1 = bbox_to_crop(bboxes[img_id], *sizes[j])
                    bw, bh = max(bx1 - bx, 0.0), max(by1 - by, 0.0)
                    mask = torch.zeros(grid, grid)
                    for r in range(grid):
                        for c in range(grid):
                            cx = (c + 0.5) * 224 / grid
                            cy = (r + 0.5) * 224 / grid
                            if bx <= cx <= bx + bw and by <= cy <= by + bh:
                                mask[r, c] = 1.0
                    w = mask.reshape(-1)
                    fg_raw[j] = (sc_raw[j].abs().sum(-1) * w).sum() / (sc_raw[j].abs().sum(-1).sum() + 1e-8)
                    fg_corr[j] = (sc_corr[j].abs().sum(-1) * w).sum() / (sc_corr[j].abs().sum(-1).sum() + 1e-8)
                    base_disc[j] = float(w.mean())              # 离散面积基线 (该图 bbox 内 patch 占比)
                mass_raw[j] = sc_raw[j].abs().mean(0)
                # P0-2 (外审 bbcb660): 逐概念空间分布 —— 256 patch 逐概念 softmax
                P_raw = torch.softmax(sc_raw[j] / T_SOFTMAX, dim=0)       # (256, K)
                P_corr = torch.softmax(sc_corr[j] / T_SOFTMAX, dim=0)
                if img_id in bboxes:
                    m_raw[j] = (P_raw * w[:, None]).sum(0)                # 逐概念前景质量 (K,)
                    m_corr[j] = (P_corr * w[:, None]).sum(0)
                    H_raw = -(P_raw * (P_raw + 1e-12).log()).sum(0) / math.log(grid * grid)
                    H_corr = -(P_corr * (P_corr + 1e-12).log()).sum(0) / math.log(grid * grid)
                    kappa_raw[j] = 1.0 - H_raw                            # 逐概念空间集中度 κ
                    kappa_corr[j] = 1.0 - H_corr
            # L2: 区域词元聚合 (真 r×r 空间块平均; 实现见模块级 region_pool)
            reg_raw = region_pool(pat_raw, a.regions)
            reg_corr = region_pool(pat_corr, a.regions)
            for j in range(x.size(0)):
                ok = ids[j] >= 0
                ent_r = []
                for sc in (sc_raw[j], sc_corr[j]):
                    p = torch.softmax(sc.max(-1).values / 0.05, dim=-1)  # top-概念空间分布
                    ent_r.append(float((-(p * (p + 1e-12).log()).sum()) / math.log(sc.size(0))))
                stats["raw"].append({"fg_mass": float(fg_raw[j]), "entropy": ent_r[0],
                                     "ok": ok, "label": int(labels[j]), "img_id": int(ids[j]),
                                     "base_disc": float(base_disc[j]),
                                     "m_k": m_raw[j].tolist(),
                                     "kappa_k": kappa_raw[j].tolist(),
                                     "region_fid": float(F.cosine_similarity(
                                         reg_raw[j].mean(0), cls_raw[j], dim=0)),
                                     "region_tok": reg_raw[j].half().cpu()})
                stats["selfcorr"].append({"fg_mass": float(fg_corr[j]), "entropy": ent_r[1],
                                          "ok": ok, "label": int(labels[j]), "img_id": int(ids[j]),
                                          "base_disc": float(base_disc[j]),
                                          "m_k": m_corr[j].tolist(),
                                          "kappa_k": kappa_corr[j].tolist(),
                                          "region_fid": float(F.cosine_similarity(
                                              reg_corr[j].mean(0), cls_corr[j], dim=0)),
                                          "region_tok": reg_corr[j].half().cpu()})
            done += x.size(0)
            if (s // a.batch) % 5 == 0:
                print(f"  {done}/{len(paths)}  {time.time()-t0:.0f}s", flush=True)

    # ---- 汇总 ----
    classes = sorted(set(int(l) for l in labels.tolist()))

    def agg(mode):
        rows = [r for r in stats[mode] if r["ok"]]
        fg = np.array([r["fg_mass"] for r in rows])
        ent = np.array([r["entropy"] for r in rows])
        fid = np.array([r["region_fid"] for r in rows])
        base = np.array([r.get("base_disc", float('nan')) for r in rows])
        # P0 (外审 0d8b572): κ 汇总维度修正 —— stack 保留 (N, K) 概念维 (v1 提前求均值成标量)
        kap = np.stack([np.asarray(r.get("kappa_k", [float('nan')] * K)) for r in rows])
        assert kap.shape == (len(rows), K), f"kappa 形状 {kap.shape} != ({len(rows)}, {K})"
        mk = np.stack([np.asarray(r.get("m_k", [np.nan] * K)) for r in rows])   # (N, K)
        # 判别力: 区域概念响应 (N, R, K) 的逐概念 ANOVA F 中位数 (区域样本 = N×R)
        toks = torch.stack([r["region_tok"] for r in rows]).float()   # (N, R, 768)
        cs = torch.einsum("nrd,kd->nrk",
                          toks / toks.norm(dim=-1, keepdim=True).clamp_min(1e-8), E)
        cs = cs.reshape(-1, cs.size(2))                                # (N*R, K)
        lab_flat = torch.repeat_interleave(
            torch.tensor([r["label"] for r in rows]), a.regions)
        gm = cs.mean(0)
        ss_b = torch.zeros(cs.size(1))
        ss_w = torch.zeros(cs.size(1))
        for c in classes:
            mm = cs[lab_flat == c]
            ss_b += mm.size(0) * (mm.mean(0) - gm) ** 2
            ss_w += ((mm - mm.mean(0)) ** 2).sum(0)
        F_stats = (ss_b / (len(classes) - 1)) / (ss_w / (cs.size(0) - len(classes)) + 1e-12)
        # P0 (外审 bbcb660): 逐概念 κ 分布 (GPT 要求: 不用聚合 abs-sum 掩盖逐概念信号)
        kap_c = kap.mean(0)                                        # 逐概念平均 κ (K,)
        mk_c = mk.mean(0)                                          # 逐概念平均前景质量 (K,)
        return {"n": len(rows), "fg_mass_mean": round(float(fg.mean()), 4),
                "entropy_mean": round(float(ent.mean()), 4),
                "region_fid_mean": round(float(fid.mean()), 4),
                "anova_F_median": round(float(F_stats.median()), 2),
                "base_disc_mean": round(float(np.nanmean(base)), 4),
                "per_concept_kappa_median": round(float(np.nanmedian(kap_c)), 4),
                "per_concept_kappa_max": round(float(np.nanmax(kap_c)), 4),
                "per_concept_kappa_ge0.1_count": int((kap_c >= 0.1).sum()),
                "per_concept_fgmass_median": round(float(np.nanmedian(mk_c)), 4),
                "per_concept_fgmass_max": round(float(np.nanmax(mk_c)), 4),
                "per_concept_kappa": kap_c.tolist(),
                "per_concept_fgmass": mk_c.tolist()}

    # P0 (外审 bbcb660): 逐图配对差 + Bootstrap 95% CI (V-V − raw 逐图 fg_mass)
    fr = np.array([r["fg_mass"] for r in stats["raw"] if r["ok"]])
    fc = np.array([r["fg_mass"] for r in stats["selfcorr"] if r["ok"]])
    paired = fc - fr
    rng = np.random.default_rng(0)
    boots = [float(paired[rng.integers(0, len(paired), len(paired))].mean()) for _ in range(5000)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    n_improved = int((paired > 0).sum())

    rep = {"dataset": a.dataset, "n_images": a.n_images, "alpha": a.alpha,
           "layer": a.layer, "regions": a.regions, "seed": a.seed,
           "note": "受 ResCLIP 启发的简化自相关修正, 非原方法复现; "
                   "fg_mass=概念质量在目标 bbox 内占比; entropy=patch 响应归一化熵 (低=聚焦); "
                   "region_fid=区域聚合特征与 CLS 全局余弦 (压缩保真); anova_F=区域概念响应判别力",
           "raw": agg("raw"), "selfcorr": agg("selfcorr"),
           "paired_diff_vv_minus_raw": {"mean": round(float(paired.mean()), 4),
                                        "bootstrap_95CI": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
                                        "n_improved": n_improved, "n_total": int(len(paired))}}
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    os.makedirs(os.path.join("cache", "local"), exist_ok=True)
    out_pt = os.path.join("cache", "local", f"{a.dataset}_local_diag_L{a.layer}_a{a.alpha}.pt")
    torch.save(stats, out_pt)
    print(f"[saved] {out_pt}  ({round(time.time()-t0,1)}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
