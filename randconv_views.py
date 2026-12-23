# -*- coding: utf-8 -*-
"""RandConv 离线视图缓存 (Ch3-Supplement B 臂): 按官方实现 (third_party/RandConv, ICLR 2021)
对全训练集每张图生成 K 个随机卷积视图并重编码, 存 cache/{ds}_train_aug_randconv.pt。

配置 (登记, 对齐官方 exp_mnist10k.sh 的 RC_mix 推荐):
  - kernel_size = (1, 3, 5, 7) 多尺度, mixing=True, distribution=kaiming_normal,
    identity_prob=0.0, clamp_output=True (数据 mean/std = CLIP 归一化常数)
  - 每视图每样本独立种子: torch.manual_seed(SEED_BASE + view*1000003 + idx), random.seed(同值)
    (模块的 alpha ~ U(0,1) 走 python random; 核权重走 torch 全局随机数, 均被种子覆盖)
  - 前向流: x01 (Resize224+CenterCrop+ToTensor) → whiten((x-mean)/std) → RandConvModule(mixing)
    → 输出即 CLIP 归一化形态, 直接编码
实现版本: third_party/RandConv @ clone 2026-12-23 (wildphoton/RandConv, ICLR 2021 原作者)

用法:
  python randconv_views.py --dataset LADA            # 全训练集 × 2 视图
  python randconv_views.py --dataset PACS --smoke    # 前 40 样本冒烟
产物: cache/{ds}_train_aug_randconv.pt (+ _meta.json; 不覆盖已存在文件, --overwrite 可强制)
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.transforms as T  # noqa: E402

# py3.10+ 兼容 shim: 官方模块用 collections.Sequence (3.10 起移入 collections.abc)
import collections  # noqa: E402
import collections.abc  # noqa: E402

if not hasattr(collections, "Sequence"):
    collections.Sequence = collections.abc.Sequence

# 直接按文件路径加载官方模块 (绕开 lib 包的 __init__ —— 其 resnet 分支依赖旧版 torchvision API)
import importlib.util  # noqa: E402

_RC_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "third_party", "RandConv", "lib", "networks", "rand_conv.py")
_rc_spec = importlib.util.spec_from_file_location("official_rand_conv", _RC_PATH)
_rc_mod = importlib.util.module_from_spec(_rc_spec)
_rc_spec.loader.exec_module(_rc_mod)
RandConvModule = _rc_mod.RandConvModule

from run_status import git_info  # noqa: E402

SEED_BASE = 20261223
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
KERNELS = (1, 3, 5, 7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="")
    ap.add_argument("--n_views", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="只做前 40 个样本 (其余行保持 0)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        ok = True
        m = RandConvModule(kernel_size=KERNELS, in_channels=3, out_channels=3, mixing=True,
                           identity_prob=0.0, distribution="kaiming_normal",
                           data_mean=CLIP_MEAN, data_std=CLIP_STD, clamp_output=True)
        x = torch.rand(2, 3, 224, 224)
        xw = (x - torch.tensor(CLIP_MEAN).reshape(3, 1, 1)) / torch.tensor(CLIP_STD).reshape(3, 1, 1)
        random.seed(0); torch.manual_seed(0)
        y1 = m(xw.clone())
        random.seed(0); torch.manual_seed(0)
        y2 = m(xw.clone())
        ok &= bool(torch.allclose(y1, y2))
        random.seed(1); torch.manual_seed(1); m.randomize()
        y3 = m(xw.clone())
        ok &= not bool(torch.allclose(y1, y3))
        ok &= bool(torch.isfinite(y1).all()) and bool(torch.isfinite(y3).all())
        lo = ((torch.zeros(3).reshape(3, 1, 1) - torch.tensor(CLIP_MEAN).reshape(3, 1, 1))
              / torch.tensor(CLIP_STD).reshape(3, 1, 1))
        up = ((torch.ones(3).reshape(3, 1, 1) - torch.tensor(CLIP_MEAN).reshape(3, 1, 1))
              / torch.tensor(CLIP_STD).reshape(3, 1, 1))
        ok &= bool((y1 >= lo - 1e-4).all() and (y1 <= up + 1e-4).all())
        print("SELFTEST:", "PASS" if ok else "FAIL", f"(复现 {torch.allclose(y1, y2)}, 异核不同 {not torch.allclose(y1, y3)})")
        return 0 if ok else 1

    cache_aug = os.path.join("cache", f"{a.dataset}_train_aug.pt")
    cache_train = os.path.join("cache", f"{a.dataset}_train.pt")
    for p in (cache_aug, cache_train):
        assert os.path.exists(p), f"缺少 {p}"
    base = torch.load(cache_aug, map_location="cpu", weights_only=False)
    labels = torch.load(cache_train, map_location="cpu")["labels"].long()
    N = len(labels)
    use = list(range(min(40, N))) if a.smoke else list(range(N))

    sys.argv = [sys.argv[0], "--dataset", a.dataset, "--CLIP_type",
                os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), "--epochs", "1"]
    from args import get_args
    from data import get_dataset_classes
    import clip

    args = get_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = get_dataset_classes(args)[0]
    assert len(ds) == N, f"数据集 {len(ds)} 与缓存 {N} 长度不一致"
    # annos 顺序 = 缓存顺序 逐位抽查 (与 build_split_aug_cache.py 同款探针; 防视图静默配错标签)。
    # 类号约定双兼容: CUB 的 annos 是 1-based (001.Black_footed... → 1), 其余数据集 0-based。
    rng = np.random.default_rng(0)
    probe = rng.choice(N, size=min(64, N), replace=False)
    bad = [int(i) for i in probe
           if int(ds.annos[int(i)].split(",")[1]) - 1 != int(labels[int(i)])
           and int(ds.annos[int(i)].split(",")[1]) != int(labels[int(i)])]
    assert not bad, f"annos 与缓存的标签顺序不一致（前几个: {bad[:5]}）"

    clip_model, _ = clip.load(os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), device=args.device)
    clip_model.eval()
    mean_t = torch.tensor(CLIP_MEAN).reshape(3, 1, 1)
    std_t = torch.tensor(CLIP_STD).reshape(3, 1, 1)
    rc = RandConvModule(kernel_size=KERNELS, in_channels=3, out_channels=3, mixing=True,
                        identity_prob=0.0, distribution="kaiming_normal",
                        data_mean=CLIP_MEAN, data_std=CLIP_STD, clamp_output=True).to(args.device)
    to01 = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                      T.CenterCrop(224), T.ToTensor()])

    views = {f"rc{v}": torch.zeros(N, 768, dtype=torch.float16) for v in range(a.n_views)}
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for s in range(0, len(use), a.batch):
            chunk = use[s:s + a.batch]
            pils, ids = [], []
            for i in chunk:
                line = ds.annos[i]
                p = os.path.join(ds.data_root, line.split(",")[0])
                try:
                    pils.append(Image_open(p))
                    ids.append(i)
                except OSError:
                    continue
            if not pils:
                continue
            x01 = torch.stack([to01(p) for p in pils]).to(args.device)
            xw = (x01 - mean_t.to(args.device)) / std_t.to(args.device)
            for v in range(a.n_views):
                # 官方行为: 核权重/mixing alpha 逐 iteration 随机化、批内共享 —— 这里逐 (视图, 批) 固定种子
                seed_v = SEED_BASE + v * 1000003 + int(ids[0])
                random.seed(seed_v); torch.manual_seed(seed_v)
                rc.randomize()
                fv = clip_model.encode_image(rc(xw)).float()
                fv = (fv / fv.norm(dim=-1, keepdim=True)).half().cpu()
                for j, i in enumerate(ids):
                    views[f"rc{v}"][i] = fv[j]
            done += len(ids)
            if (s // a.batch) % 10 == 0:
                print(f"  {done}/{len(use)}  {time.time() - t0:.0f}s", flush=True)

    out = os.path.join("cache", f"{a.dataset}_train_aug_randconv.pt")
    if a.smoke:
        # 冒烟写独立文件, 绝不触碰正式缓存; 冒烟缓存含零行, 不可用于训练 (RandPair 零行 assert 会拦)
        out = os.path.join("cache", f"{a.dataset}_train_aug_randconv_smoke.pt")
    elif os.path.exists(out) and not a.overwrite:
        print(f"[拒绝覆盖] {out} 已存在 (--overwrite 可强制)")
        return 1
    torch.save({"clean_feats": torch.zeros(N, 768, dtype=torch.float16),
                "aug_feats": views, "labels": labels, "split": base.get("split", {})}, out)
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": a.dataset, "n_samples": N,
            "n_views": a.n_views, "view_names": list(views.keys()),
            "config": {"implementation": "third_party/RandConv (wildphoton/RandConv, ICLR 2021 原作者)",
                       "kernel_size": list(KERNELS), "mixing": True, "distribution": "kaiming_normal",
                       "identity_prob": 0.0, "clamp_output": True,
                       "data_mean_std": "CLIP ViT-L/14 归一化常数",
                       "per_batch_seed_rule": f"torch/random seed = {SEED_BASE} + view*1000003 + 批首样本 idx "
                                              "(核与 alpha 批内共享, 对齐官方逐 iteration 随机化)",
                       "preprocess": "Resize224(bicubic)+CenterCrop224+ToTensor → whiten → RandConv(mixing, clamp) → 直接编码"},
            "computed_rows": ("前 40 (冒烟)" if a.smoke else "全训练集"),
            "git": git_info(), "elapsed_seconds": round(time.time() - t0, 1),
            "cache_sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}
    with open(os.path.join("cache", f"{a.dataset}_train_aug_randconv_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"[done] {out}  ({meta['elapsed_seconds']}s, {done} 样本 × {a.n_views} 视图)")
    return 0


def Image_open(p):
    from PIL import Image
    return Image.open(p).convert("RGB")


if __name__ == "__main__":
    sys.exit(main())
