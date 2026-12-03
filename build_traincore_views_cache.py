"""D1 前置: train_core 样本的多视图概念响应缓存 (clean + 7 种 PIL 扰动, 与 build_split_aug_cache 同参)。

用途: compute_concept_weights.py 的跨增强响应稳定性统计 (D1 ω_stability)。
与 heldout_val 增强缓存 (train_aug) 完全独立 —— ω 只从 train_core 构建 (P0 划分纪律)。
扰动参数与 CUB meta 完全一致: solarize 128 / equalize / posterize 3 / autocontrast / grayscale /
blur(7, σ=4.0 固定) / colorjitter(0.4,0.4,0.4,0.2, 逐样本 seed=20261126+index)。

用法: python build_traincore_views_cache.py --dataset CUB [--batch 32]
产物: cache/{ds}_traincore_views.pt {views(8,N,768) fp16 L2归一化, labels, augs, meta}
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

SEED_BASE = 20261126
AUGS = ["clean", "solarize", "equalize", "posterize", "autocontrast", "grayscale", "blur", "colorjitter"]


def perturb(name, pil, idx):
    if name == "clean":
        return pil
    if name == "solarize":
        return ImageOps.solarize(pil, threshold=128)
    if name == "equalize":
        return ImageOps.equalize(pil)
    if name == "posterize":
        return ImageOps.posterize(pil, 3)
    if name == "autocontrast":
        return ImageOps.autocontrast(pil)
    if name == "grayscale":
        return pil.convert("L").convert("RGB")
    if name == "blur":
        return T.GaussianBlur(kernel_size=7, sigma=4.0)(pil)
    if name == "colorjitter":
        torch.manual_seed(SEED_BASE + int(idx))
        return T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2)(pil)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    out_path = os.path.join("cache", f"{a.dataset}_traincore_views.pt")
    if os.path.exists(out_path):
        print(f"[拒绝覆盖] {out_path} 已存在; 如需重建请先手动删除")
        return 1

    sys.argv = [sys.argv[0], "--dataset", a.dataset, "--CLIP_type",
                os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), "--epochs", "1"]
    from args import get_args as _get_args
    from data import get_dataset_classes
    args = _get_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = get_dataset_classes(args)[0]
    sys.argv = [sys.argv[0]]

    split_path = os.path.join("cache", f"{a.dataset}_train_aug.pt")
    assert os.path.exists(split_path), f"需要划分缓存 {split_path} (先跑 build_split_aug_cache.py)"
    sp = torch.load(split_path, map_location="cpu", weights_only=False)
    idx = torch.as_tensor(sp["split"]["train_core"], dtype=torch.long)
    cache_labels = torch.load(os.path.join("cache", f"{a.dataset}_train.pt"),
                              map_location="cpu")["labels"].long()
    assert torch.equal(torch.as_tensor(sp["labels"]).long(), cache_labels), "划分缓存与训练缓存标签不一致"
    print(f"[{a.dataset}] train_core {idx.numel()} 样本 × {len(AUGS)} 视图编码...", flush=True)

    import clip
    clip_model, preprocess = clip.load(os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")),
                                       device=args.device)
    clip_model.eval()
    N = idx.numel()
    D = 768
    views = torch.zeros(len(AUGS), N, D, dtype=torch.float16)
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for s in range(0, N, a.batch):
            chunk_pos = list(range(s, min(s + a.batch, N)))   # views 数组的行位置
            chunk_idx = idx[s:s + a.batch].tolist()           # 对应的原始缓存下标
            pils, ids, poss = [], [], []
            for pos, i in zip(chunk_pos, chunk_idx):
                line = ds.annos[i]
                p = os.path.join(ds.data_root, line.split(",")[0])
                try:
                    pils.append(Image.open(p).convert("RGB"))
                    ids.append(i)
                    poss.append(pos)
                except OSError:
                    continue
            if not pils:
                continue
            for vi, name in enumerate(AUGS):
                batch = torch.stack([preprocess(perturb(name, p, i)) for p, i in zip(pils, ids)])
                fk = clip_model.encode_image(batch.to(args.device)).float()
                fk = (fk / fk.norm(dim=-1, keepdim=True)).half().cpu()
                for j, pos in enumerate(poss):
                    views[vi, pos] = fk[j]
            done += len(ids)
            if (s // a.batch) % 20 == 0:
                print(f"  {done}/{N}  {time.time() - t0:.0f}s", flush=True)

    # P1 (外审 a7a5444): 缓存完整性检查 —— 图片加载失败会静默留下全零特征行, 禁止静默
    zero_rows = [int(pos) for pos in range(N)
                 if all(float(views[vi, pos].norm()) == 0.0 for vi in range(len(AUGS)))]
    if zero_rows:
        raise RuntimeError(f"{len(zero_rows)} 个 train_core 样本所有视图均为全零特征 (加载/编码失败), "
                           f"位置 {zero_rows[:10]}{'...' if len(zero_rows) > 10 else ''}; "
                           "请检查源图像后重跑 (拒绝写出不完整缓存)")

    torch.save({"views": views, "labels": cache_labels[idx], "augs": AUGS,
                "train_core": idx,
                "meta": {"perturb_params": "与 build_split_aug_cache.py 完全一致 (σ 固定/逐样本 colorjitter seed)",
                         "normalization": "L2-normalized fp16",
                         "integrity_check": f"zero_rows=0 (P1 检查通过, {N} 行全部非零)"}}, out_path)
    meta = {"dataset": a.dataset, "n": N, "n_views": len(AUGS),
            "cache_sha256": hashlib.sha256(open(out_path, "rb").read()).hexdigest(),
            "elapsed_seconds": round(time.time() - t0, 1)}
    with open(os.path.join("cache", f"{a.dataset}_traincore_views_meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"[done] {out_path}  ({meta['elapsed_seconds']}s, sha {meta['cache_sha256'][:16]})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
