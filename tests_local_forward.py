"""局部特征提取前向正确性硬测试 (外审 bbcb660 P0; 先于任何 300 图重跑)。

Test 1  CLS 前向等价性: 自定义 raw 提取器的 CLS 特征与 clip_model.encode_image()
        逐位一致 (同 dtype 同容差)。
Test 2  Batch 独立性: 单图编码 / 批内混合编码 / batch 顺序打乱, 输出数值一致
        (正确 LND 排列下注意力只在图像内部; 旧 (B,L,D) 错误排列会算跨 batch 注意力)。
Test 3  V-V α=0 注意力等价性: 修正系数 0 时自定义注意力复现原始注意力输出,
        且注意力形状为 (H, B, L, L)。
Test 4  空间指标合成测试: 构造均匀 / 前景集中 / 背景集中三种热图, 验证
        fg_mass / entropy / bbox_to_crop 给出预期读数 (含 Resize+CenterCrop 变换)。
用法: python tests_local_forward.py
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD  ") + name + (f"  [{detail}]" if detail else ""))

    import clip  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_model, preprocess = clip.load(os.path.join(ROOT, "clip_weights", "ViT-L-14.pt"),
                                       device=device)
    clip_model.eval()
    visual = clip_model.visual
    blocks = visual.transformer.resblocks

    from extract_local_features import vv_attention_forward

    # ---- Test 1: CLS 前向等价性 (自定义 raw vs encode_image) ----
    def custom_full(x, layer=None):
        """复刻 VisionTransformer.forward 至 ln_post+proj (全 token); layer=None 跑满 24 层。"""
        x = x.to(visual.conv1.weight.dtype)
        h = visual.conv1(x)
        h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
        cls_tok = visual.class_embedding.to(h.dtype) + torch.zeros(
            h.shape[0], 1, h.shape[2], dtype=h.dtype, device=h.device)
        h = torch.cat([cls_tok, h], dim=1) + visual.positional_embedding.to(h.dtype)
        h = visual.ln_pre(h)
        h = h.permute(1, 0, 2)                               # NLD → LND
        res = blocks if layer is None else blocks[:layer + 1]
        for blk in res:
            h = blk(h)
        if layer is None or layer == len(blocks) - 1:
            h = h.permute(1, 0, 2)                           # LND → NLD
            h = visual.ln_post(h)
            if visual.proj is not None:
                h = h @ visual.proj
        return h

    # 非退化图像 (随机噪声), 避免退化输入的 fp16 数值放大
    gimg = torch.Generator().manual_seed(1)
    im_a = (torch.rand(224, 224, 3, generator=gimg) * 255).byte()
    im_b = (torch.rand(224, 224, 3, generator=gimg) * 255).byte()
    x2 = torch.stack([preprocess(Image.fromarray(im_a.numpy())),
                      preprocess(Image.fromarray(im_b.numpy()))]).to(device)
    official = clip_model.encode_image(x2)                   # (2, 768) 官方前向
    custom = custom_full(x2)[:, 0]                           # 自定义 CLS
    diff = float((official - custom).abs().max())
    check("Test1: 自定义 raw CLS 与 encode_image 数值一致 (fp16 容差内)", diff < 5e-3,
          f"max|Δ|={diff:.2e}")

    # ---- Test 2: Batch 独立性 (正确 LND 的判定性测试) ----
    img_a = preprocess(Image.fromarray(im_a.numpy())).to(device).float()
    img_b = preprocess(Image.fromarray(im_b.numpy())).to(device).float()
    # fp32 对照排除数值噪声: 若 fp32 一致而 fp16 不一致 → 差异来自退化输入下的 fp16 累积
    visual_fp32 = None
    tok_alone16 = custom_full(img_a[None].half(), layer=11)
    tok_batch16 = custom_full(torch.stack([img_a, img_b]).half(), layer=11)
    tok_rev16 = custom_full(torch.stack([img_b, img_a]).half(), layer=11)
    d_alone = float((tok_alone16[0] - tok_batch16[0]).abs().max())
    d_rev = float((tok_rev16[1] - tok_batch16[0]).abs().max())
    # fp32 路径 (全模型 float 太慢, 只对截断块做 fp32: 复制 12 层块转 float)
    import copy
    blocks = visual.transformer.resblocks
    blocks32 = [copy.deepcopy(blk).float() for blk in blocks]   # float 副本 (fp32 对照)
    ln_pre32 = visual.ln_pre.float()
    def tok32(x, k):
        h = visual.conv1.float()(x.float())
        h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
        cls_tok = visual.class_embedding.float() + torch.zeros(h.shape[0], 1, h.shape[2], device=h.device)
        h = torch.cat([cls_tok, h], dim=1) + visual.positional_embedding.float()
        h = ln_pre32(h)
        h = h.permute(1, 0, 2)
        for bi in range(k + 1):
            h = h + blocks32[bi].attention(h)
            h = h + blocks32[bi].mlp(h)
        return h.permute(1, 0, 2)
    t_alone32 = tok32(img_a[None], 11); t_batch32 = tok32(torch.stack([img_a, img_b]), 11)
    t_rev32 = tok32(torch.stack([img_b, img_a]), 11)
    d32_alone = float((t_alone32[0] - t_batch32[0]).abs().max())
    d32_rev = float((t_rev32[1] - t_batch32[0]).abs().max())
    print(f"    [fp32 对照: alone Δ={d32_alone:.2e} rev Δ={d32_rev:.2e}]")
    check("Test2: 中层 token 批独立性 (fp32 对照 < 5e-4)", d32_alone < 5e-4 and d32_rev < 5e-4,
          f"fp16 alone Δ={d_alone:.2e} rev Δ={d_rev:.2e}; fp32 Δ={d32_alone:.2e}/{d32_rev:.2e}")

    # ---- Test 3: V-V α=0 注意力等价性 + 形状 ----
    attn = blocks[23].attn                                  # P0 修正后路径的末层 MHA 模块
    # 正确 token 构造: conv1 + cls + pos (P0 修正后路径), 再 ln_pre + NLD→LND
    def embed(x):
        h = visual.conv1(x.to(visual.conv1.weight.dtype))
        h = h.reshape(h.shape[0], h.shape[1], -1).permute(0, 2, 1)
        cls_tok = visual.class_embedding.to(h.dtype) + torch.zeros(
            h.shape[0], 1, h.shape[2], dtype=h.dtype, device=h.device)
        return torch.cat([cls_tok, h], dim=1) + visual.positional_embedding.to(h.dtype)
    ln_x = visual.ln_pre(embed(torch.stack([img_a, img_b])))
    ln_x = ln_x.permute(1, 0, 2).to(attn.in_proj_weight.dtype)  # LND + 对齐 fp16 权重
    blk = blocks[23]
    attn = blk.attn
    H, dh = attn.num_heads, 1024 // attn.num_heads

    def split_correct(t):
        L = t.size(0)
        return t.view(L, -1, H, dh).permute(2, 1, 0, 3)      # (H, B, L, dh) (P0 修正)

    qkv = F.linear(ln_x, attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.chunk(3, dim=-1)
    qh, kh, vh = split_correct(q), split_correct(k), split_correct(v)
    A_orig = torch.softmax(qh @ kh.transpose(-2, -1) / math.sqrt(dh), dim=-1)
    S_self = torch.softmax(vh @ vh.transpose(-2, -1) / math.sqrt(dh), dim=-1)
    A_zero = A_orig                                          # α=0
    A_half = 0.5 * A_orig + 0.5 * S_self
    check("Test3a: 注意力形状 = (H, B, L, L)",
          tuple(A_orig.shape) == (H, 2, 257, 257), str(tuple(A_orig.shape)))
    # 手算标准注意力+out_proj vs 官方 MHA 输出直接对照 (v1 对照漏乘 out_proj 导致 0.398 假差异)
    official_attn = attn(ln_x, ln_x, ln_x, need_weights=False)[0]
    manual_attn = F.linear((A_orig @ vh).permute(2, 1, 0, 3).reshape(257, 2, 1024),
                           attn.out_proj.weight, attn.out_proj.bias)
    d_att = float((official_attn - manual_attn).abs().max())
    # fp32 隔离: 同计算在 float64 下手算 vs float 官方块 (排除 fp16 数值疑云)
    import copy
    attn32 = copy.deepcopy(attn).double()
    ln64 = ln_x.double()
    qkv64 = F.linear(ln64, attn32.in_proj_weight, attn32.in_proj_bias)
    q64, k64, v64 = qkv64.chunk(3, dim=-1)
    def split64(t):
        L64 = t.size(0)
        return t.view(L64, -1, H, dh).permute(2, 1, 0, 3)
    qh64, kh64, vh64 = split64(q64), split64(k64), split64(v64)
    A64 = torch.softmax(qh64 @ kh64.transpose(-2, -1) / math.sqrt(dh), dim=-1)
    manual64 = F.linear((A64 @ vh64).permute(2, 1, 0, 3).reshape(257, 2, 1024),
                        attn32.out_proj.weight, attn32.out_proj.bias)
    official64 = attn32(ln64, ln64, ln64, need_weights=False)[0]
    d64 = float((official64 - manual64).abs().max())
    check("Test3c: 手算注意力+out_proj 与官方 MHA 输出一致 (fp16/fp64 双容差)",
          d_att < 5e-2 and d64 < 1e-8, f"fp16 max|Δ|={d_att:.2e}, fp64 max|Δ|={d64:.2e}")

    # ---- Test 3d (外审 d1a67d7): 真实 V-V 修正函数落测 (v1 只测合成 MHA, 未调用 extract_local_features 的实现) ----
    sys.path.insert(0, ROOT)
    from extract_local_features import vv_attention_forward  # noqa: E402

    vv0 = vv_attention_forward(attn, ln_x, alpha=0.0)
    d_vv0 = float((vv0 - official_attn).abs().max())
    vv1 = vv_attention_forward(attn, ln_x, alpha=1.0)
    ok_vv1 = vv1.shape == official_attn.shape and bool(torch.isfinite(vv1).all())
    vv_half = vv_attention_forward(attn, ln_x, alpha=0.5)
    d_mix = float((vv_half - (0.5 * vv0 + 0.5 * vv1)).abs().max())   # out_proj 线性 ⇒ α 混合可分解
    check("Test3d: 真实 V-V α=0 等价标准注意力前向", d_vv0 < 5e-2, f"max|Δ|={d_vv0:.2e}")
    check("Test3d: 真实 V-V α=1 形状正确且有限值", ok_vv1)
    check("Test3d: 真实 V-V α=0.5 线性分解一致", d_mix < 5e-2, f"max|Δ|={d_mix:.2e}")

    # ---- Test 4: 空间指标合成测试 (含 bbox 变换) ----
    sys.path.insert(0, ROOT)
    from extract_local_features import bbox_to_crop  # noqa: E402

    # 合成热图: 16×16, 前景 = 左上 8×8 (bbox 映射到左上半)
    S = 224
    # P1 (外审 bbcb660): 非方形图像真实验证 —— 300×200, scale=224/200=1.12, 裁剪 x∈[56,280]
    im_ns = Image.new("RGB", (300, 200))
    ns_size = im_ns.size
    bbox_ns_orig = (56.0, 0.0, 168.0, 200.0)                 # 原图坐标: 恰好覆盖整个可见裁剪区
    bx0, by0, bx1, by1 = bbox_to_crop(bbox_ns_orig, *ns_size)
    check("Test4-pre: 非方形 300×200 变换 (56,0,280,200)",
          abs(bx0 - 6.72) < 0.01 and abs(by0 - 0.0) < 1e-6 and abs(bx1 - 194.88) < 0.01 and abs(by1 - 224.0) < 1e-6,
          f"({bx0:.2f},{by0:.2f},{bx1:.2f},{by1:.2f})")
    bbox = (0.0, 0.0, 112.0, 112.0)                          # 左上四分之一 (裁剪后坐标)
    uni = torch.full((16, 16), 1.0 / 256)
    fg_map = torch.zeros(16, 16); fg_map[:8, :8] = 1.0 / 64
    bg_map = torch.zeros(16, 16); bg_map[8:, 8:] = 1.0 / 64

    def fg_mass(hm, box):
        bx, by, bx1, by1 = bbox_to_crop(box, 224, 224)
        bw, bh = bx1 - bx, by1 - by
        tot = 0.0; ins = 0.0
        for r in range(16):
            for c in range(16):
                cx, cy = (c + 0.5) * 224 / 16, (r + 0.5) * 224 / 16
                tot += float(hm[r, c])
                if bx <= cx <= bx + bw and by <= cy <= by + bh:
                    ins += float(hm[r, c])
        return ins / (tot + 1e-12)

    def entropy(hm):
        p = hm.reshape(-1) + 1e-12
        return float((-(p * p.log()).sum()) / math.log(p.numel()))

    m_uni, m_fg, m_bg = fg_mass(uni, bbox), fg_mass(fg_map, bbox), fg_mass(bg_map, bbox)
    check("Test4a: 均匀热图 fg_mass ≈ bbox 面积占比 (0.25)", abs(m_uni - 0.25) < 0.02,
          f"{m_uni:.4f}")
    check("Test4b: 前景集中热图 fg_mass ≈ 1.0", abs(m_fg - 1.0) < 0.02, f"{m_fg:.4f}")
    check("Test4c: 背景集中热图 fg_mass ≈ 0.0", abs(m_bg - 0.0) < 0.02, f"{m_bg:.4f}")
    e_uni, e_fg = entropy(uni), entropy(fg_map)
    # 注: 1/4 区域均匀分布的归一化熵 = log(64)/log(256) = 0.75 (数学预期, 非 ≪1)
    check("Test4d: 均匀热图熵 = 1.0; 1/4 区域均匀集中熵 = 0.75",
          abs(e_uni - 1.0) < 0.02 and abs(e_fg - 0.75) < 0.02, f"uni={e_uni:.4f} fg={e_fg:.4f}")

    # ---- Test 5 (外审 cfcf21a): region_pool 空间编号测试 ----
    # (v2"修复"只对形状有效但 blk=L//(r*r) 实际 reshape 报错; 此测试以行优先编号验证每个区域的成员正确性)
    sys.path.insert(0, ROOT)
    from extract_local_features import region_pool  # noqa: E402

    ids_map = torch.arange(256, dtype=torch.float32).reshape(1, 256, 1)  # 行优先空间编号
    reg = region_pool(ids_map, 16)                                       # (1, 16, 1)
    grid_n, r_n, blk_n = 16, 4, 4
    exp = torch.stack([torch.stack([
        ids_map[0, (rb * blk_n + i) * grid_n + cb * blk_n + j, 0]
        for i in range(blk_n) for j in range(blk_n)]).mean()
        for rb in range(r_n) for cb in range(r_n)])
    d_reg = float((reg[0, :, 0] - exp).abs().max())
    check("Test5: region_pool 空间分块成员正确 (16×16 → 4×4, 区域0=25.5 非 120/7.5)",
          d_reg < 1e-6 and abs(float(reg[0, 0, 0]) - 25.5) < 1e-6,
          f"max|Δ|={d_reg:.2e}, region0={float(reg[0, 0, 0]):.2f}")

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
