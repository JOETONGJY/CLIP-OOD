"""L1 止损收口的最后一张牌: GradCAM 梯度加权空间图诊断 (与相似度图不同证据族)。

已测并失败的空间证据: 末层概念响应 (熵≈均匀)、V-V 修正 (≤0.002 变化)、中浅层
patch-CLS 相似度 (fg 0.23-0.28 低于面积占比)。GradCAM 用梯度加权激活——
证据来源不同 (对概念响应的敏感度, 而非相似度), 若仍无前景聚焦则止损判定闭环。

方法 (经典 GradCAM, 无需重训): 对每图取 top-3 概念 (CLS 全局响应), 目标分数 =
三概念在 patch 上的平均响应, 反传到末块输出取梯度, GradCAM = ReLU(Σ grad⊙act)
→ 逐 patch 归一化 → bbox 内质量占比 + 归一化熵。
用法: python gradcam_local_diag.py [--dataset CUB] [--n_images 300]
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CUB")
    ap.add_argument("--n_images", type=int, default=300)
    ap.add_argument("--topk", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    import clip  # noqa: E402

    sys.argv = [sys.argv[0], "--dataset", a.dataset, "--CLIP_type",
                os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), "--epochs", "1"]
    from args import get_args as _get_args
    from data import get_dataset_classes
    ds_args = _get_args()
    ds_args.device = device
    ds = get_dataset_classes(ds_args)[0]
    sys.argv = [sys.argv[0]]

    clip_model, preprocess = clip.load(os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")),
                                       device=device)
    clip_model.eval()
    visual = clip_model.visual

    with torch.no_grad():
        E = clip_model.encode_text(clip.tokenize(list(ds.concept2id.keys())).to(device)).float()
    E = E / E.norm(dim=-1, keepdim=True)                      # (K, 768)
    K = E.size(0)

    def tokens_all(x, k):
        """截断到第 k 层 (0基, 含) 的完整 token 序列 (B, L+1, C), 不过 ln_post/proj。
        P0 (外审 bbcb660): 补 ln_pre 与 NLD↔LND permute (此前整个 Transformer 跑的是跨 batch 注意力)。"""
        h = visual.conv1(x)
        h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
        cls_tok = visual.class_embedding.to(h.dtype) + torch.zeros(
            h.shape[0], 1, h.shape[2], dtype=h.dtype, device=h.device)
        h = torch.cat([cls_tok, h], dim=1) + visual.positional_embedding.to(h.dtype)
        h = visual.ln_pre(h)
        h = h.permute(1, 0, 2)                               # NLD → LND
        for bi, blk in enumerate(visual.transformer.resblocks):
            if bi > k:
                break
            h = blk(h)
        return h.permute(1, 0, 2)                            # LND → NLD

    n_total = len(ds.annos)
    g = torch.Generator().manual_seed(0)
    pick = torch.randperm(n_total, generator=g)[:a.n_images].tolist()
    paths = [os.path.join(ds.data_root, ds.annos[i].split(",")[0]) for i in pick]

    name2id, bboxes = {}, {}
    with open(os.path.join("data", a.dataset, "CUB_200_2011", "images.txt"), encoding="utf-8") as f:
        for line in f:
            i, p = line.split()
            name2id[os.path.basename(p)] = int(i)
    with open(os.path.join("data", a.dataset, "CUB_200_2011", "bounding_boxes.txt"), encoding="utf-8") as f:
        for line in f:
            i, x, y, w, h = line.split()
            bboxes[int(i)] = (float(x), float(y), float(w), float(h))

    def bbox_to_crop(bbox, W, H, S=224):
        """P0 修正: 预处理 = Resize(短边 S, BICUBIC) + CenterCrop(S), bbox 随之变换。"""
        bx, by, bw, bh = bbox
        scale = S / min(W, H)
        offx = (W * scale - S) / 2.0
        offy = (H * scale - S) / 2.0
        return (max(bx * scale - offx, 0.0), max(by * scale - offy, 0.0),
                min((bx + bw) * scale - offx, float(S)), min((by + bh) * scale - offy, float(S)))

    grid = 16
    fg_list, ent_list, fg_top_list, ent_top_list = [], [], [], []
    n_ok = 0
    t0 = time.time()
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
                pils.append(Image.new("RGB", (224, 224)))
                ids.append(-1)
        x = torch.stack([preprocess(p) for p in pils]).to(device).to(visual.conv1.weight.dtype)

        # ---- GradCAM (末层, 需梯度) ----
        h_last = tokens_all(x, 23).detach().requires_grad_(True)   # (B, 257, 1024)
        full = visual.ln_post(h_last) @ visual.proj                # (B, 257, 768)
        cls_n = F.normalize(full[:, 0], dim=-1)
        pat_768 = F.normalize(full[:, 1:].float(), dim=-1)
        cs = pat_768 @ E.T                            # (B, 256, K) 每位置概念得分 (联合空间)
        cam_maps = torch.zeros(x.size(0), grid * grid, device=device)
        for j in range(x.size(0)):
            cls_resp = cls_n[j].float() @ E.T                      # P0 (外审 bbcb660 3.3): 真正的 CLS 概念响应 (v1 写的是 patch 均值, 名实不符)
            top = cls_resp.topk(a.topk).indices
            target = cs[j][:, top].mean()                          # 概念平均 patch 响应 (联合空间)
            grad_full = torch.autograd.grad(target, h_last, retain_graph=True)[0][j][1:]  # (256, 1024) 末层 patch 梯度 (本图)
            act = h_last.detach()[j, 1:]                            # (256, 1024) 末层 patch 激活
            # P0 (外审 a7a5444 3.3): 标准 GradCAM 通道权重 α_c = GAP_patches(∂y/∂A_c)
            alpha_c = grad_full.mean(0)                             # (1024,)
            cam = F.relu((alpha_c[None, :] * act).sum(-1))          # (256,) = ReLU(Σ_c α_c A_c)
            cam_maps[j] = cam / (cam.sum() + 1e-12)
        # ---- 相似度图对照 (同一批, 无梯度; P1: 与 GradCAM 同一组 top-k 概念, 去 clamp_min) ----
        with torch.no_grad():
            h2 = tokens_all(x, 23)
            full2 = visual.ln_post(h2) @ visual.proj
            cls_n2 = F.normalize(full2[:, 0].float(), dim=-1)
            pat_n2 = F.normalize(full2[:, 1:].float(), dim=-1)
            sim_maps = torch.zeros(x.size(0), grid * grid, device=device)
            for j in range(x.size(0)):
                top2 = (cls_n2[j] @ E.T).topk(a.topk).indices     # 与 GradCAM 同一组 top-k (CLS 选择)
                sim_maps[j] = torch.softmax((pat_n2[j] @ E.T)[:, top2].mean(-1) / 0.02, dim=-1)

        for j, img_id in enumerate(ids):
            fg_t, tot_t = 0.0, float(cam_maps[j].sum()) + 1e-12
            fg_s, tot_s = 0.0, float(sim_maps[j].sum()) + 1e-12
            if img_id in bboxes:
                bx, by, bx1, by1 = bbox_to_crop(bboxes[img_id], *sizes[j])
                bw, bh = bx1 - bx, by1 - by
                for r in range(grid):
                    for c in range(grid):
                        cx, cy = (c + 0.5) * 224 / grid, (r + 0.5) * 224 / grid
                        if bx <= cx <= bx + bw and by <= cy <= by + bh:
                            fg_t += float(cam_maps[j, r * grid + c])
                            fg_s += float(sim_maps[j, r * grid + c])
            fg_list.append(fg_t / tot_t)
            fg_top_list.append(fg_s / tot_s)
            p_t = cam_maps[j] + 1e-12
            ent_list.append(float((-(p_t * p_t.log()).sum()) / math.log(p_t.numel())))
            p_s = sim_maps[j] + 1e-12
            ent_top_list.append(float((-(p_s * p_s.log()).sum()) / math.log(p_s.numel())))
        n_ok += sum(1 for i in ids if i >= 0)
        if (s // a.batch) % 10 == 0:
            print(f"  {n_ok} imgs  {time.time()-t0:.0f}s", flush=True)

    def m(v):
        return round(sum(v) / len(v), 4)

    print(f"\nn_ok={n_ok}")
    print(f"GradCAM  梯度加权图: fg_mass {m(fg_list)} | entropy {m(ent_list)}")
    print(f"相似度图 (对照):     fg_mass {m(fg_top_list)} | entropy {m(ent_top_list)}")
    print("参考: bbox 面积占比 ≈0.33-0.40 (无聚焦基线); 熵 1.0=均匀")
    print("判读: GradCAM fg_mass 明显 > 面积占比 ⇒ 梯度族证据可用 (局部方向复活候选);"
          "仍 ≈ 面积占比 ⇒ 止损判定闭环")
    return 0


if __name__ == "__main__":
    sys.exit(main())
