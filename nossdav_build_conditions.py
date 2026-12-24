"""E1/E2 前置: 逐条件 (clean / JPEG 质量 / 分辨率) 的 CLIP 特征缓存构建。

对每个 (数据集 × 条件 × 子集) 把图像按条件变换后在原始图像层面处理, 再过与训练
完全一致的 CLIP 预处理 + 冻结 ViT-L/14, 存 encode_image 原始 fp16 未归一化输出
(与 cache/{ds}_target_test.pt 同口径, main_cached.py:20-22)。

JPEG 逐图记录实际编码字节数 (E1/E4/E5 的成本轴); clean 记录原图盘上字节数;
分辨率条件记录 原始/最终 尺寸与是否降采样。字节为方法无关量 (所有方法共享同一编码)。

产物 (不覆盖 cache/ 既有文件; 条件文件存在且指纹一致则跳过 = 断点续跑):
  cache/nossdav2027/{ds}/{split}_index.pt          {paths, labels}
  cache/nossdav2027/{ds}/{split}_{cond}.pt         {feats, labels, attrs}
  cache/nossdav2027/{ds}/{split}_{cond}_meta.npz   {bytes, orig_bytes, w, h, fw, fh, down}
  cache/nossdav2027/{ds}/{split}_{cond}_meta.json  条件参数 + 指纹 (含 CLIP 权重 sha256 前 16 位)

用法:
  python nossdav_build_conditions.py --dataset PACS
  python nossdav_build_conditions.py --dataset CUB --conditions clean q95 --splits target_test
  python nossdav_build_conditions.py --dataset PACS --smoke
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from nossdav_common import (CACHE_DIR, CLIP_PATH, RES_SHORTS, JPEG_QUALITIES,  # noqa: E402
                            condition_names, cond_kind, dense_jpeg_names, joint_names,
                            downscale_short, jpeg_roundtrip, load_split_list, n_concepts,
                            sha256_file)
from run_status import git_info  # noqa: E402


def gpu_exclusive_or_die(allow_shared):
    """与 bench_ch3_overhead 同一纪律: 同卡有 python 计算进程时拒绝开跑。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=process_name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        print("[warn] 无法查询 nvidia-smi, 跳过独占检查")
        return
    procs = [x for x in out.splitlines() if x.strip() and "python" in x.lower()]
    if procs and not allow_shared:
        print("[拒绝] 同卡存在 python 计算进程, 需要独占 GPU: " + "; ".join(procs[:4]))
        sys.exit(4)
    if procs:
        print("[warn] 同卡存在 python 计算进程 (--allow_shared_gpu 豁免): " + "; ".join(procs[:4]))


class ConditionDataset(Dataset):
    """PIL 打开 -> 条件变换(在原始图像层面) -> CLIP 预处理。返回 (tensor, label, idx, meta6)。"""

    def __init__(self, paths, labels, cond, preprocess):
        self.paths, self.labels, self.cond, self.preprocess = paths, labels, cond, preprocess
        self.kind, self.param = cond_kind(cond)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        w0, h0 = img.size
        orig_bytes = os.path.getsize(self.paths[i])
        n_bytes, down = -1.0, 0.0
        if self.kind == "jpeg":
            data, img = jpeg_roundtrip(img, self.param)
            n_bytes = float(len(data))
        elif self.kind == "jpegres":
            q, r = self.param
            img, was = downscale_short(img, r)
            down = 1.0 if was else 0.0
            data, img = jpeg_roundtrip(img, q)
            n_bytes = float(len(data))
        elif self.kind == "res":
            img, was = downscale_short(img, self.param)
            down = 1.0 if was else 0.0
        else:  # clean: 参照成本 = 原图盘上字节数 (数据集本身可能已是 JPEG)
            n_bytes = float(orig_bytes)
        x = self.preprocess(img)
        meta = torch.tensor([n_bytes, float(orig_bytes), float(w0), float(h0),
                             float(img.size[0]), float(img.size[1]), down], dtype=torch.float32)
        return x, int(self.labels[i]), i, meta


def cond_fingerprint(cond, n, labels_sha, k_attrs):
    kind, param = cond_kind(cond)
    cfg = {"cond": cond, "kind": kind, "param": param, "n": int(n), "labels_sha256": labels_sha,
           "clip_sha16": sha256_file(CLIP_PATH)[:16], "jpeg_subsampling": 2,
           "jpeg_progressive": False, "res_interp": "LANCZOS_only_downscale",
           "k_attrs": k_attrs}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16], cfg


def build_one(ds, split, cond, batch, workers, smoke, overwrite):
    ddir = os.path.join(CACHE_DIR, ds)
    os.makedirs(ddir, exist_ok=True)
    suf = "_smoke" if smoke else ""
    idx_path = os.path.join(ddir, f"{split}_index.pt")
    paths, labels = load_split_list(ds, split)
    if smoke:
        paths, labels = paths[:16], labels[:16]
    if not os.path.exists(idx_path):
        torch.save({"paths": paths, "labels": labels}, idx_path)
    labels_sha = hashlib.sha256(labels.numpy().tobytes()).hexdigest()[:16]

    feat_path = os.path.join(ddir, f"{split}_{cond}{suf}.pt")
    npz_path = os.path.join(ddir, f"{split}_{cond}{suf}_meta.npz")
    json_path = os.path.join(ddir, f"{split}_{cond}{suf}_meta.json")
    fp, cfg = cond_fingerprint(cond, len(paths), labels_sha, n_concepts(ds))
    if (os.path.exists(feat_path) and os.path.exists(json_path) and os.path.exists(npz_path)
            and not overwrite):
        with open(json_path, encoding="utf-8") as f:
            old = json.load(f)
        if old.get("fingerprint") == fp:
            # 跳过路径复验特征 sha (审查 minor: 防 新特征+旧字节元数据 的静默配对)
            if old.get("feat_sha256") == sha256_file(feat_path):
                print(f"[skip] {ds}/{split}/{cond}{suf} 已存在且指纹一致")
                return 0.0
            print(f"[redo] {ds}/{split}/{cond}{suf} feat_sha256 与 meta 不符, 重建")
        else:
            print(f"[redo] {ds}/{split}/{cond}{suf} 指纹不一致 ({old.get('fingerprint')} != {fp}), 重建")
    if overwrite and os.path.exists(feat_path):
        os.remove(feat_path)

    import clip  # noqa: PLC0415
    clip_model, preprocess = clip.load(CLIP_PATH, device="cuda" if torch.cuda.is_available() else "cpu")
    clip_model.eval()
    data = ConditionDataset(paths, labels, cond, preprocess)
    loader = DataLoader(data, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)

    n, d_dim = len(paths), 768
    feats = torch.zeros(n, d_dim, dtype=torch.float16)
    metas = torch.zeros(n, 7, dtype=torch.float32)
    t0, done = time.time(), 0
    with torch.no_grad():
        for x, lab, idx, meta in loader:
            f = clip_model.encode_image(x.to(next(clip_model.parameters()).device))
            feats[idx] = f.cpu().to(torch.float16)
            metas[idx] = meta
            done += int(x.size(0))
    assert done == n and bool(torch.isfinite(feats.float()).all()), f"{ds}/{split}/{cond} 编码不完整或含非有限值"
    assert torch.isfinite(metas).all(), f"{ds}/{split}/{cond} 元数据含非有限值"
    if cond_kind(cond)[0] != "res":
        assert bool((metas[:, 0] > 0).all()), f"{ds}/{split}/{cond} 存在未记录字节的样本"

    tmp = feat_path + ".tmp"
    torch.save({"feats": feats, "labels": labels,
                "attrs": torch.zeros(n, cfg["k_attrs"])}, tmp)
    os.replace(tmp, feat_path)
    tmpn = npz_path + ".tmp.npz"   # np.savez_compressed 对非 .npz 后缀会自动追加扩展名
    np.savez_compressed(tmpn, metas=metas.numpy())
    os.replace(tmpn, npz_path)
    meta_json = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": ds, "split": split,
                 "cond": cond, "smoke": bool(smoke), "fingerprint": fp, "config": cfg,
                 "feat_sha256": sha256_file(feat_path), "elapsed_seconds": round(time.time() - t0, 1),
                 "bytes_mean": float(metas[:, 0].mean()), "git": git_info()}
    tmpj = json_path + ".tmp"
    with open(tmpj, "w", encoding="utf-8") as f:
        json.dump(meta_json, f, ensure_ascii=False, indent=1)
    os.replace(tmpj, json_path)
    kb = metas[:, 0].mean() / 1024
    print(f"[done] {ds}/{split}/{cond}{suf}: n={n} 平均 {kb:.1f} KB/图  ({meta_json['elapsed_seconds']}s)")
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["PACS", "CUB", "LADV", "LADA"])
    ap.add_argument("--conditions", nargs="*", default=condition_names(),
                    help="条件名; 也可用 --phase2_conditions 整组传入")
    ap.add_argument("--phase2_conditions", action="store_true",
                    help="Phase 2 P2-B 全集: 密集质量轴 (19 档) + 20 个联合配置 (不含 clean)")
    ap.add_argument("--splits", nargs="*", default=["target_test", "source_test", "heldout_val"])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="每子集只编码前 16 张, 产物带 _smoke 后缀")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--allow_shared_gpu", action="store_true")
    a = ap.parse_args()

    if a.phase2_conditions:
        dense, joint = dense_jpeg_names(), joint_names()
        assert len(dense) == 19 and len(joint) == 20, \
            f"P2-B 清单异常: dense={len(dense)} joint={len(joint)} (应为 19/20)"
        a.conditions = dense + joint
        print(f"[phase2] 条件全集: {len(dense)} 密集档 + {len(joint)} 联合 = {len(a.conditions)}")

    for c in a.conditions:
        cond_kind(c)  # 提前报错
    gpu_exclusive_or_die(a.allow_shared_gpu)
    print(f"[build] {a.dataset} conditions={a.conditions} splits={a.splits} "
          f"smoke={a.smoke} git={git_info()['commit'][:8]}")
    total = 0.0
    for split in a.splits:
        for cond in a.conditions:
            total += build_one(a.dataset, split, cond, a.batch, a.workers, a.smoke, a.overwrite)
    print(f"[build] 全部完成, 编码总耗时 {total:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
