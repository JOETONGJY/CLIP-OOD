"""算法 C 前置: 扰动视觉子空间 B_aug 预计算 (每数据集一次, 串行)

对源域图像采样, 池化 7 种 PIL 级扰动的特征位移 (f(T(x))−f(x)),
SVD 取同秩 32 维 → cache/aug_subspace_{ds}.pt (B_aug: 768×32, 列正交)

两种采样协议 (2026-11-30 P0: 历史采样不受 train_core 划分约束, GPT 代码审查发现):
  默认          历史协议: 直接遍历源域图片目录 (SRC_DIRS), 输出 aug_subspace_{ds}.pt —— 行为不变
  --traincore   划分协议: 只从 cache/{ds}_train_aug.pt 的 split["train_core"] 内采样 (经数据集 annos
                映射回文件路径, 密度沿用 SRC_DIRS 的 (类数上限, 每类文件数)), 输出 aug_subspace_{ds}_
                traincore.pt, 不覆盖历史文件; full_align 侧以 --aug_subspace_file 指向它。

用法: python precompute_aug_subspace.py CUB AWA2 ... (默认全部七数据集串行)
"""
import os
import sys

import torch
import clip
import torchvision.transforms as T
from PIL import Image, ImageOps

from args import get_args
from reliability import compute_domain_diffs_and_scores  # noqa: F401 (确保 import 链可用)

args = get_args()
args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = args.device
model, preprocess = clip.load(args.CLIP_type, device=device)
model.eval()

PERTURBS_PIL = {
    "solarize":     lambda im: ImageOps.solarize(im, threshold=128),
    "equalize":     ImageOps.equalize,
    "posterize":    lambda im: ImageOps.posterize(im, 3),
    "autocontrast": ImageOps.autocontrast,
    "grayscale":    lambda im: im.convert("L").convert("RGB"),
    "blur":         T.GaussianBlur(kernel_size=7, sigma=(3.0, 5.0)),
    "colorjitter":  T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
}

# 源域图片根目录与采样密度 (不依赖类名, 直接遍历子目录)
SRC_DIRS = {
    "CUB":        ("data/CUB/CUB_200_2011/images", 120, 6),
    "AwA2":       ("data/awa2/AwA2-data/JPEGImages", 50, 8),
    "LADA":       ("data/LAD_animal/animals", 50, 8),
    "LADV":       ("data/LAD_vehicle/vehicles", 40, 8),
    "PACS":       ("data/pacs/PACS/photo", 7, 20),
    "OfficeHome": ("data/pacs/OfficeHome/Real_World", 65, 8),
    "DomainNet":  ("data/domainnet/images/real", 200, 4),
}
RANK = 32


@torch.no_grad()
def collect_deltas_from_paths(paths):
    """对给定文件路径逐张编码: 干净特征 + 7 种扰动位移 (与历史 collect_deltas 同一编码方式)。"""
    deltas = []
    for p in paths:
        try:
            pil = Image.open(p).convert("RGB")
            img = preprocess(pil).unsqueeze(0).to(device)
            f0 = model.encode_image(img).float()[0]
        except Exception:
            continue
        for name, tf in PERTURBS_PIL.items():
            try:
                img_k = preprocess(tf(pil)).unsqueeze(0).to(device)
                fk = model.encode_image(img_k).float()[0]
                dv = fk - f0
                deltas.append(dv / (dv.norm() + 1e-8))
            except Exception:
                continue
    return torch.stack(deltas) if deltas else None


@torch.no_grad()
def collect_deltas(img_root, max_dirs, per_class):
    subs = sorted([d for d in os.listdir(img_root)
                   if os.path.isdir(os.path.join(img_root, d))])[:max_dirs]
    paths = []
    for sub in subs:
        d = os.path.join(img_root, sub)
        files = sorted([f for f in os.listdir(d)
                        if f.lower().endswith((".jpg", ".jpeg", ".png"))])[:per_class]
        paths.extend(os.path.join(d, f) for f in files)
    return collect_deltas_from_paths(paths)


def select_traincore_paths(annos, data_root, labels, core_idx, max_classes, per_class_cap):
    """划分协议的纯选择逻辑 (可离线单测): train_core 下标 → 文件路径 (annos 顺序 = 缓存顺序,
    与 build_split_aug_cache.py 的核对方式一致)。按类分组, 逐类取缓存顺序的前 per_class_cap 个,
    最多 max_classes 个类 —— 与历史目录遍历的密度语义对应。"""
    paths_by_class = {}
    for i in core_idx.tolist():
        lab = int(labels[i])
        paths_by_class.setdefault(lab, []).append(os.path.join(data_root, annos[i].split(",")[0]))
    picked = []
    for lab in sorted(paths_by_class.keys())[:max_classes]:
        picked.extend(paths_by_class[lab][:per_class_cap])
    return picked


def main():
    datasets = os.environ.get("PRECOMP_DS", ",").split(",") if os.environ.get("PRECOMP_DS") else list(SRC_DIRS.keys())
    for ds in datasets:
        img_root, max_dirs, per_class = SRC_DIRS[ds]
        n_files = None
        split_path = None
        if args.traincore:
            out_path = f"cache/aug_subspace_{ds}_traincore.pt"
            # SRC_DIRS 键与 data.py / 划分缓存的规范数据集名存在大小写差异 (AwA2 vs AWA2):
            # 数据侧查规范名, 输出文件名保持 SRC_DIRS 键 (与历史 aug_subspace_*.pt 一致)
            ds_canon = {"AwA2": "AWA2"}.get(ds, ds)
            split_path = os.path.join("cache", f"{ds_canon}_train_aug.pt")
            if os.path.exists(out_path):
                print(f"[skip] {out_path} 已存在")
                continue
            if not os.path.exists(split_path):
                print(f"[err] {ds}: 划分缓存不存在 {split_path} (先运行 build_split_aug_cache.py --dataset {ds})")
                continue
            # 与 build_split_aug_cache.py 同一条构建链, 保证 annos 顺序 = 缓存顺序
            _argv_backup = sys.argv
            sys.argv = [sys.argv[0], "--dataset", ds_canon, "--CLIP_type",
                        os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), "--epochs", "1"]
            from args import get_args as _get_args
            from data import get_dataset_classes
            ds_args = _get_args()
            ds_args.device = device
            ds_obj = get_dataset_classes(ds_args)[0]
            sys.argv = _argv_backup
            split = torch.load(split_path, map_location="cpu", weights_only=False)
            cache_labels = torch.load(os.path.join("cache", f"{ds_canon}_train.pt"),
                                      map_location="cpu")["labels"].long()
            assert torch.equal(torch.as_tensor(split["labels"]).long(), cache_labels), \
                "划分缓存与训练缓存的标签不一致: annos 顺序映射不成立"
            core_idx = torch.as_tensor(split["split"]["train_core"], dtype=torch.long)
            paths = select_traincore_paths(ds_obj.annos, ds_obj.data_root, cache_labels,
                                           core_idx, max_dirs, per_class)
            n_files = len(paths)
            print(f"[{ds}] train_core 协议: {len(core_idx)} 个 train_core 样本中取 {n_files} 个文件 "
                  f"(≤{max_dirs} 类 × {per_class}) 采样扰动位移...", flush=True)
            D = collect_deltas_from_paths(paths)
        else:
            out_path = f"cache/aug_subspace_{ds}.pt"
            if os.path.exists(out_path):
                print(f"[skip] {out_path} 已存在")
                continue
            if not os.path.isdir(img_root):
                print(f"[err] {ds}: 源目录不存在 {img_root}")
                continue
            print(f"[{ds}] 采样扰动位移 ({img_root})...", flush=True)
            D = collect_deltas(img_root, max_dirs, per_class)
        if D is None or len(D) < 64:
            print(f"[err] {ds}: 位移样本不足 ({0 if D is None else len(D)})")
            continue
        U, S, Vh = torch.linalg.svd(D, full_matrices=False)
        ev = S ** 2
        cum = torch.cumsum(ev, 0) / ev.sum()
        m = int(torch.searchsorted(cum, torch.tensor(0.95, device=cum.device)).item()) + 1
        m = min(m, RANK)
        B_aug = Vh[:m].T.contiguous().cpu()      # (768, m)
        rec = {"B_aug": B_aug, "m": m, "n_deltas": len(D),
               "source": "train_core" if args.traincore else "source_dir_walk"}
        if args.traincore:
            rec.update({"split_cache": split_path.replace(os.sep, "/"), "n_files": n_files})
        torch.save(rec, out_path)
        print(f"[done] {ds}: {len(D)} 个位移 → B_aug {tuple(B_aug.shape)} → {out_path}", flush=True)


if __name__ == "__main__":
    main()
