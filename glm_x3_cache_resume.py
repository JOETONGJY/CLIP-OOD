# -*- coding: utf-8 -*-
"""GLM X3 Session A · DomainNet 增强缓存分块续跑封装 (经 3 审查员复核修复)。

外审任务 (doc/GPT/第四章_X3双路概念判别头与GLM任务.md §5 Session A) 允许:
  "缓存生成如需分块续跑可另写脚本, 保持划分与增强一致" (glm_x3_ 前缀)。
官方 build_split_aug_cache.py 单进程内存驻留、一次性落盘 —— 96.7 万次编码 (~6-13h)
中途崩溃即全部重来。本封装:
  - 复用官方的 stratified_split / perturb / AUGS (划分与增强逐位一致, 审查员已核);
  - 相同的数据集解析 (get_dataset_classes + DomainNet)、相同的 batch 32 顺序遍历、
    相同的逐样本 colorjitter 种子 (SEED_BASE + idx)、相同的 OSError 跳行规则;
  - 每 CHUNK_SAVE 个图像原子落盘部分状态 (tmp + os.replace; 损坏 PARTIAL 自动
    隔离重开并保留诊断);
  - 完成后以官方结构原子写入 cache/DomainNet_train_aug.pt, meta 含
    git / cache_sha256 / skipped 索引 (与仓库审计链对齐)。
运行: D:/anaconda3/envs/trl4060/python.exe -I glm_x3_cache_resume.py [--batch 32]
"""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from build_split_aug_cache import AUGS, perturb, stratified_split  # noqa: E402
from run_status import git_info  # noqa: E402

PARTIAL = os.path.join("cache", "DomainNet_train_aug_partial.pt")
FINAL = os.path.join("cache", "DomainNet_train_aug.pt")
META = os.path.join("cache", "DomainNet_train_aug_meta.json")
CHUNK_SAVE = 250          # 每 250 个 batch (~8000 图) 原子落盘一次


def load_any(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        pass
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        print(f"[resume] PARTIAL 损坏 ({e}) —— 删除 {path} 重开 (已编码进度丢失)", flush=True)
        return None


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    batch = 32
    if "--batch" in sys.argv:
        batch = int(sys.argv[sys.argv.index("--batch") + 1])

    # 数据集解析与官方脚本完全一致
    sys.argv = [sys.argv[0], "--dataset", "DomainNet", "--CLIP_type",
                os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), "--epochs", "1"]
    from args import get_args
    from data import get_dataset_classes
    import clip

    args = get_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = get_dataset_classes(args)[0]
    annos, data_root = ds.annos, ds.data_root
    labels = torch.load(os.path.join("cache", "DomainNet_train.pt"),
                        map_location="cpu")["labels"].long()
    del ds                                     # 释放数据集内置 CLIP 实例 (审查 R2)
    assert len(annos) == len(labels), f"数据集 {len(annos)} 与缓存 {len(labels)} 长度不一致"
    rng = np.random.default_rng(0)
    probe = rng.choice(len(labels), size=min(64, len(labels)), replace=False)
    bad = [int(i) for i in probe if int(annos[int(i)].split(",")[1]) != int(labels[int(i)])]
    assert not bad, f"annos 与缓存标签顺序不一致 {bad[:5]}"

    tr, va = stratified_split(labels, 0.8, 42)
    N, D = len(labels), 768
    print(f"[resume] DomainNet N={N} → train_core {len(tr)} / heldout {len(va)}", flush=True)

    skip_idx = []                              # OSError 跳过的索引 (落盘追溯, 审查 R2)
    skipped_oserror = 0
    restored = False

    if os.path.exists(FINAL):
        # 完成阶段中断窗口补偿 (审查 R2-low): 补 META、清陈旧 PARTIAL
        if not os.path.exists(META):
            meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": "DomainNet",
                    "n_samples": N, "n_classes": int(labels.max()) + 1,
                    "feature_dim": D, "feature_dtype": "float16",
                    "normalization": "L2-normalized (unit norm per feature vector)",
                    "computed_rows": "全训练集 (train_core+heldout_val, §2o 配对视图训练)",
                    "zero_rows": "", "augmentations": AUGS,
                    "split": {"ratio": 0.8, "seed": 42, "method": "stratified by class"},
                    "writer": "glm_x3_cache_resume.py",
                    "git": git_info(), "cache_sha256": sha256_file(FINAL)}
            with open(META, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=1)
            print("[resume] 补写缺失的 META (FINAL 已存在)", flush=True)
        if os.path.exists(PARTIAL):
            os.remove(PARTIAL)
            print("[resume] 清理陈旧 PARTIAL", flush=True)
        print("[resume] 官方缓存已存在 —— 无需续跑 (拒绝覆盖)", flush=True)
        return 0

    clean = None
    aug = None
    mask = torch.zeros(N, dtype=torch.bool)
    if os.path.exists(PARTIAL):
        st = load_any(PARTIAL)
        if st is None:
            print("[resume] 忽略损坏的 PARTIAL, 从头重编 (OSError 行将重试)", flush=True)
        else:
            try:
                st_tr, st_va = st["split"]
                assert torch.equal(st_tr, tr) and torch.equal(st_va, va), "split 变更"
                clean, aug = st["clean"], st["aug"]
                mask = st["encoded_mask"]
                skipped_oserror = int(st.get("skipped_oserror", 0))
                skip_idx = list(st.get("skip_idx", []))
                restored = True
                print(f"[resume] 恢复已编码 {int(mask.sum())} 图 "
                      f"(历史 skipped_oserror={skipped_oserror})", flush=True)
            except KeyError as e:
                print(f"[resume] PARTIAL 缺键 {e} —— 视为损坏, 从头重编", flush=True)
                clean, aug, mask = None, None, torch.zeros(N, dtype=torch.bool)
    if clean is None:
        clean = torch.zeros(N, D, dtype=torch.float16)
        aug = {k: torch.zeros(N, D, dtype=torch.float16) for k in AUGS}

    import clip
    clip_model, preprocess = clip.load(
        os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), device=args.device)
    clip_model.eval()

    todo = torch.nonzero(~mask).flatten().tolist()
    print(f"[resume] 待编码 {len(todo)} 图 (batch {batch})", flush=True)
    t0 = time.time()
    done_local = 0
    since_save = 0

    def save_partial():
        tmp = PARTIAL + ".tmp"
        st = {"clean": clean, "aug": aug, "encoded_mask": mask, "split": (tr, va),
              "skipped_oserror": skipped_oserror, "skip_idx": skip_idx}
        torch.save(st, tmp)
        os.replace(tmp, PARTIAL)               # 原子: 崩溃不损坏旧状态
        print(f"  [partial] 已编码 {int(mask.sum())}/{N} "
              f"(本进程 {time.time() - t0:.0f}s)", flush=True)

    with torch.no_grad():
        for s in range(0, len(todo), batch):
            chunk = todo[s:s + batch]
            pils, ids = [], []
            for i in chunk:
                line = annos[i]
                p = os.path.join(data_root, line.split(",")[0])
                try:
                    pils.append(Image.open(p).convert("RGB"))
                    ids.append(i)
                except OSError:
                    skipped_oserror += 1       # 官方规则: 跳行保持 0
                    skip_idx.append(int(i))
                    continue
            if not pils:
                continue
            f0 = clip_model.encode_image(
                torch.stack([preprocess(p) for p in pils]).to(args.device)).float()
            f0 = (f0 / f0.norm(dim=-1, keepdim=True)).half().cpu()
            for j, i in enumerate(ids):
                clean[i] = f0[j]
            for name in AUGS:
                fk = clip_model.encode_image(
                    torch.stack([preprocess(perturb(name, p, i))
                                 for p, i in zip(pils, ids)]).to(args.device)).float()
                fk = (fk / fk.norm(dim=-1, keepdim=True)).half().cpu()
                for j, i in enumerate(ids):
                    aug[name][i] = fk[j]
            for i in ids:
                mask[i] = True
            done_local += len(ids)
            since_save += len(ids)
            if since_save >= CHUNK_SAVE * batch:
                save_partial()
                since_save = 0
            if (s // batch) % 20 == 0:
                rate = done_local / max(time.time() - t0, 1)
                eta_h = len(todo) / max(rate, 1) / 3600
                print(f"  本进程 {done_local}/{len(todo)}  {time.time()-t0:.0f}s  "
                      f"~{rate:.0f} img/s  ETA {eta_h:.1f}h  (累计 {int(mask.sum())}/{N})",
                      flush=True)
        save_partial()                         # 收尾前最后一次原子落盘

    # ---- 完成: 官方结构原子落盘 + 完整 meta (含 git/sha256/skip 索引) ----
    if os.path.exists(FINAL + ".tmp"):
        os.remove(FINAL + ".tmp")
    torch.save({"clean_feats": clean, "aug_feats": aug, "labels": labels,
                "split": {"train_core": tr, "heldout_val": va}}, FINAL + ".tmp")
    os.replace(FINAL + ".tmp", FINAL)
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": "DomainNet",
            "n_samples": N, "n_classes": int(labels.max()) + 1, "feature_dim": D,
            "feature_dtype": "float16",
            "normalization": "L2-normalized (unit norm per feature vector)",
            "computed_rows": "全训练集 (train_core+heldout_val, §2o 配对视图训练)",
            "zero_rows": f"OSError 跳行 {skipped_oserror} 行保持 0",
            "augmentations": AUGS,
            "split": {"ratio": 0.8, "seed": 42, "method": "stratified by class",
                      "n_train_core": len(tr), "n_heldout_val": len(va)},
            "writer": "glm_x3_cache_resume.py (分块续跑封装; 与官方 build_split_aug_cache "
                      "同 split/perturb/归一化/OSError 跳行规则)",
            "git": git_info(), "cache_sha256": sha256_file(FINAL),
            "skipped_oserror": skipped_oserror, "skipped_idx": skip_idx}
    with open(META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    if os.path.exists(PARTIAL):
        os.remove(PARTIAL)
    print(f"[resume] 完成: {FINAL} (skipped_oserror={skipped_oserror}, "
          f"cache_sha256={meta['cache_sha256'][:16]}...)", flush=True)
    return 0


from PIL import Image            # noqa: E402  # main() 内 Image.open 使用

if __name__ == "__main__":
    sys.exit(main())
