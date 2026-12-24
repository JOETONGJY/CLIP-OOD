"""P2-A 前置: 源域训练集的真实 JPEG 重编码视图缓存 (RandPair 格式, 供 --aug_cache_path)。

按 protocol.md v1.2 P2-A 预注册: 5 个质量视图 q∈{30,45,60,75,90}, PIL 固定
4:2:0 非 progressive, 真实重编码 → 与训练一致的 CLIP 预处理 → 冻结 ViT-L/14 →
L2 归一化 fp16 (与 train_aug 同式)。训练期每次访问均匀随机取一视图 (视图随机
来自 RandPair 的 view_gen, seed*1000003+11, 与既有公平性约定一致; 编码本身确定性)。

产物: cache/{ds}_train_aug_jpeg.pt  {clean_feats(zeros), aug_feats{q{Q}: (N,768)},
       labels, split} + _meta.json (不覆盖已存在文件; --smoke 写独立 _smoke 文件)

用法: python nossdav_build_jpeg_views.py --dataset CUB [--smoke] [--overwrite]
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

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from nossdav_build_conditions import ConditionDataset, gpu_exclusive_or_die  # noqa: E402
from nossdav_common import CLIP_PATH, load_split_list, sha256_file  # noqa: E402
from run_status import git_info  # noqa: E402

JPEG_AUG_QUALITIES = [30, 45, 60, 75, 90]   # protocol v1.2 P2-A 预注册, 不得改动
assert JPEG_AUG_QUALITIES == [30, 45, 60, 75, 90], "P2-A 质量集合被改动 — 违反 protocol v1.2 预注册"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["PACS", "CUB"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="前 40 样本, 产物带 _smoke 后缀 (含零行, 不可训练)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--allow_shared_gpu", action="store_true")
    a = ap.parse_args()
    gpu_exclusive_or_die(a.allow_shared_gpu)

    import clip  # noqa: PLC0415
    clip_model, preprocess = clip.load(CLIP_PATH, device="cuda" if torch.cuda.is_available() else "cpu")
    clip_model.eval()

    paths, labels = load_split_list(a.dataset, "train")
    n = len(paths)
    if a.smoke:
        paths, labels = paths[:40], labels[:40]
        n_use = len(paths)
    else:
        n_use = n
    suf = "_smoke" if a.smoke else ""
    out = os.path.join("cache", f"{a.dataset}_train_aug_jpeg{suf}.pt")
    meta_path = os.path.join("cache", f"{a.dataset}_train_aug_jpeg{suf}_meta.json")
    if os.path.exists(out) and not (a.smoke or a.overwrite):
        print(f"[拒绝覆盖] {out} 已存在 (--overwrite 可强制)")
        return 1
    if a.overwrite and os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("qualities") != JPEG_AUG_QUALITIES:
            print("[拒绝] 已存在缓存的 qualities 与预注册不符 — 人工确认后再覆盖")
            return 1
    # 样本级对齐硬闸 (审查 major): txt 行序必须与训练缓存逐位一致, 否则视图静默配错行
    # (RandPair 的标签断言对错位免疫, 因为 labels 从缓存复制)。仓库有 CUBtrain.pkl 错位前科。
    full = torch.load(os.path.join("cache", f"{a.dataset}_train.pt"), map_location="cpu",
                      weights_only=False)["labels"].long()
    if a.smoke:
        assert torch.equal(labels, full[:n_use]), f"{a.dataset} 训练 txt 前 {n_use} 行与缓存标签不一致"
    else:
        assert torch.equal(labels, full), f"{a.dataset} 训练 txt 顺序与缓存标签不一致 (行错位风险)"

    views = {f"q{q}": torch.zeros(n, 768, dtype=torch.float16) for q in JPEG_AUG_QUALITIES}
    vbytes = {f"q{q}": np.zeros(n, dtype=np.int64) for q in JPEG_AUG_QUALITIES}
    t0, done = time.time(), 0
    # 逐质量建数据集 (编码在主进程 GPU, PIL+JPEG 在 worker)
    from nossdav_common import jpeg_roundtrip  # noqa: PLC0415
    for q in JPEG_AUG_QUALITIES:
        ds = ConditionDataset(paths, labels, f"q{q}", preprocess)
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=True)
        with torch.no_grad():
            for x, _lab, idx, meta in loader:
                f = clip_model.encode_image(x.to(next(clip_model.parameters()).device)).float()
                f = (f / f.norm(dim=-1, keepdim=True)).half().cpu()
                ii = torch.as_tensor(idx, dtype=torch.long)
                views[f"q{q}"][ii] = f
                vbytes[f"q{q}"][ii.numpy()] = meta[:, 0].numpy().astype(np.int64)
                done += int(x.size(0))
        print(f"[view q{q}] 完成 ({done}/{n_use * len(JPEG_AUG_QUALITIES)} 累计)", flush=True)

    for name, v in views.items():
        if not a.smoke:
            assert bool(torch.isfinite(v.float()).all()) and int((v.float().norm(dim=-1) == 0).sum()) == 0, \
                f"视图 {name} 含非有限/零行"
        assert len(v) == len(full)

    tmp = out + ".tmp"
    torch.save({"clean_feats": torch.zeros(len(full), 768, dtype=torch.float16),
                "aug_feats": views, "labels": full,
                "jpeg_bytes": vbytes if not a.smoke else {},
                "split": {}}, tmp)
    os.replace(tmp, out)
    import PIL  # noqa: PLC0415
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": a.dataset, "n_samples": len(full),
            "computed_rows": ("前 40 (冒烟)" if a.smoke else "全训练集"),
            "qualities": JPEG_AUG_QUALITIES, "view_names": list(views.keys()),
            "clip_sha16": sha256_file(CLIP_PATH)[:16], "clip_path": CLIP_PATH,
            "labels_sha256": hashlib.sha256(full.numpy().tobytes()).hexdigest()[:16],
            "versions": {"PIL": PIL.__version__, "torch": torch.__version__},
            "encoding": {"subsampling": 2, "progressive": False, "impl": "PIL JPEG",
                         "pipeline": "原图→JPEG 重编码→CLIP preprocess→ViT-L/14→L2 归一化 fp16"},
            "mean_bytes_kb": {k: round(float(v[:n_use].mean()) / 1024, 2) for k, v in vbytes.items()},
            "smoke": bool(a.smoke), "git": git_info(),
            "elapsed_seconds": round(time.time() - t0, 1),
            "cache_sha256": hashlib.sha256(open(out, "rb").read()).hexdigest()}
    tmpj = meta_path + ".tmp"
    with open(tmpj, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    os.replace(tmpj, meta_path)
    print(f"[done] {out} ({meta['elapsed_seconds']}s, {n_use} 样本 × {len(JPEG_AUG_QUALITIES)} 视图)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
