"""§2r P2: CUB 语义评价 — 每臂/每 seed: 目标域概念漂移 (L2/余弦) + 源域类级属性对齐 (Pearson)。

读取实际进入不变头的概念向量 (forward 第一返回 = z̃@E_effᵀ):
  - 目标域 (CUB-P): c_model vs c_frozen (同一 E_eff, 残差加入前后) → mean L2 / mean cos;
  - 源域照片测试集: 类级连续属性 (原版 CUB class_attribute_labels_continuous, 200×312)
    按样本类别标签广播 → 与概念向量逐列 Pearson。
    属性列与 312 概念的同序假设未验证 —— 同时报告 对角线(同序假设) 与 最优列(免排列上界)。

用法: python eval_srda_plus_semantic.py [--arms I1,I2,I3,I4,I5,I6] [--suffix r2]
输出: logs/results/srdaP_semantic_cub.json
"""
import argparse
import glob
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
import torch.nn.functional as tf  # noqa: E402

from eval_srda_plus_targets import wire_model, sha256_file  # noqa: E402

CLIP = os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt"))


def build_per_image_attrs(st_dataset, st_labels, device):
    """§2r 升级 (外审指示): CUB 逐图片属性映射。
    images.txt (id→relpath) + image_attribute_labels.txt (id×312 is_present) →
    按 annos 路径 basename 匹配缓存样本 → (N, 312) 二值逐图片属性矩阵。
    返回 None 表示映射失败 (覆盖不足时回退类级属性)。"""
    attr_dir = os.path.join("data", "CUB", "CUB_200_2011", "attributes")
    images_txt = os.path.join("data", "CUB", "CUB_200_2011", "images.txt")
    id2path = {}
    for line in open(images_txt, encoding="utf-8"):
        i, p = line.strip().split(" ", 1)
        id2path[os.path.basename(p)] = int(i)
    n_img = len(id2path)
    per_img = torch.zeros(n_img, 312)
    n_lines = 0
    for line in open(os.path.join(attr_dir, "image_attribute_labels.txt"), encoding="utf-8"):
        parts = line.split()
        if len(parts) < 3:
            continue
        i, a, present = int(parts[0]), int(parts[1]), int(parts[2])
        if 1 <= i <= n_img and 1 <= a <= 312:
            per_img[i - 1, a - 1] = float(present)
            n_lines += 1
    # 缓存样本路径 → image_id (basename 匹配)
    rows, missed = [], []
    for j, anno in enumerate(st_dataset.annos):
        base = os.path.basename(anno.split(",")[0])
        i = id2path.get(base)
        if i is None:
            missed.append(base)
        rows.append(i)
    if missed:
        print(f"[per-image] 警告: {len(missed)} 个样本路径未匹配 images.txt (示例 {missed[:3]})")
        return None
    idx = torch.tensor([r if r is not None else 1 for r in rows], dtype=torch.long)
    attrs = per_img[idx - 1]                                     # (N, 312) 二值
    coverage = float((attrs.sum(1) > 0).float().mean())
    print(f"[per-image] 属性覆盖: {n_lines} 条标注, 样本属性非零率 {coverage:.3f}")
    if coverage < 0.5:
        return None
    return attrs.to(device)


def build_ds_assets(device):
    argv_backup = sys.argv
    sys.argv = [sys.argv[0], "--dataset", "CUB", "--CLIP_type", CLIP, "--epochs", "1"]
    from args import get_args as _get_args
    from data import get_dataset_classes
    ds_args = _get_args()
    ds_args.device = device
    ds_objs = get_dataset_classes(ds_args)
    ds_obj = ds_objs[0]
    st_dataset = ds_objs[2]                                   # 源域测试集 (annos 与 source 缓存同序)
    sys.argv = argv_backup
    if getattr(ds_obj, "clip_model", None) is not None:
        ds_obj.clip_model = None
        torch.cuda.empty_cache()
    import clip  # noqa: E402
    cm, _ = __import__("clip").load(CLIP, device=device)
    with torch.no_grad():
        E = cm.encode_text(clip.tokenize(list(ds_obj.concept2id.keys())).to(device)).float()
    del cm
    torch.cuda.empty_cache()
    E = E / E.norm(dim=-1, keepdim=True)
    diffs = ds_obj.domain_diffs.detach().float()

    st = torch.load(os.path.join("cache", "CUB_source_test.pt"), map_location="cpu",
                    weights_only=False)
    sf = st["feats"].float()
    st_feats = (sf / sf.norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(device)
    st_labels = st["labels"].long()
    ca = np.loadtxt(os.path.join("data", "CUB", "CUB_200_2011", "attributes",
                                 "class_attribute_labels_continuous.txt"), delimiter=" ")
    ca = torch.from_numpy(ca.astype(np.float32))            # (200, 312)
    st_attrs = ca[st_labels].to(device)
    per_image = build_per_image_attrs(st_dataset, st_labels, device)
    # 类标签从 0 开始 (dataset __getitem__ label = class_id-1), 直接索引
    t = torch.load(os.path.join("cache", "CUB_target_test.pt"), map_location="cpu",
                   weights_only=False)
    tf_ = t["feats"].float()
    t_feats = (tf_ / tf_.norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(device)
    t_labels = t["labels"].long().to(device)
    return {"E": E, "diffs": diffs, "st_feats": st_feats, "st_attrs": st_attrs,
            "st_attrs_per_image": per_image, "st_labels_dev": st_labels.to(device),
            "t_feats": t_feats, "t_labels": t_labels}


@torch.no_grad()
def concept_readings(m, feats, bs=4096):
    """不变头实际读取的概念向量 (z̃@E_effᵀ) 与冻结读数 (z@E_effᵀ)。"""
    cs, cs0 = [], []
    for s in range(0, feats.size(0), bs):
        z = feats[s:s + bs]
        c_inv = m(z)[0]                                       # forward 第一返回
        z_inv = z                                             # 冻结读数用原始特征
        cs.append(c_inv)
        E_eff = m._effective_E() if hasattr(m, "_effective_E") else m.concept_embeddings
        cs0.append(z @ E_eff.T)
    return torch.cat(cs), torch.cat(cs0)


@torch.no_grad()
def drift(m, feats):
    c1, c0 = concept_readings(m, feats)
    return (float((c1 - c0).norm(dim=-1).mean()),
            float(tf.cosine_similarity(c1, c0, dim=-1).mean()))


def pearson_diag(c, a):
    """逐列 Pearson (对角线=同序假设)。c/a: (N, K)。返回 (mean, median, 每列数组)。"""
    cc = c - c.mean(0, keepdim=True)
    aa = a - a.mean(0, keepdim=True)
    num = (cc * aa).sum(0)
    den = cc.norm(dim=0) * aa.norm(dim=0)
    r = torch.where(den > 1e-8, num / den.clamp_min(1e-8),
                    torch.full_like(num, float("nan")))
    valid = r[~torch.isnan(r)]
    return float(valid.mean()), float(valid.median()), r


def pearson_bestcol(c, a):
    """免排列上界: 每概念取与任意属性列的最大 |Pearson| 的符号化值。"""
    cc = c - c.mean(0, keepdim=True)
    aa = a - a.mean(0, keepdim=True)
    corr = (cc.T @ aa) / (cc.norm(dim=0, keepdim=True).T * aa.norm(dim=0, keepdim=True) + 1e-8)
    best = corr.max(0).values
    valid = best[~torch.isnan(best)]
    return float(valid.mean()), float(valid.median())


def attr_auroc(c, a):
    """连续类级属性按中位数二值化后的 rank-AUROC (免 sklearn)。"""
    med = a.median(0, keepdim=True).values
    ab = (a > med).float()
    aucs = []
    for k in range(c.size(1)):
        pos = ab[:, k] == 1
        neg = ~pos
        n_pos, n_neg = int(pos.sum()), int(neg.sum())
        if n_pos == 0 or n_neg == 0:
            continue
        ranks = c[:, k].argsort().argsort().float() + 1.0
        aucs.append(float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)))
    return float(np.mean(aucs)), len(aucs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="I0,I1,I2,I3,I4,I5,I6,I7ddo")
    ap.add_argument("--suffix", default="r2")
    ap.add_argument("--out", default=os.path.join("logs", "results", "srdaP_semantic_cub.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    assets = build_ds_assets(device)
    print(f"[setup] K={assets['E'].size(0)} 源测试 {assets['st_feats'].shape[0]} "
          f"目标 {assets['t_feats'].shape[0]} ({round(time.time()-t0,1)}s)", flush=True)

    acc_map = {}
    ev_path = os.path.join("logs", "results", "srdaP_r2_target_eval.json")
    if os.path.exists(ev_path):
        for r in json.load(open(ev_path, encoding="utf-8"))["runs"]:
            acc_map[r["run"]] = r["target_acc"]

    rows = []
    for arm in [a.strip() for a in args.arms.split(",")]:
        for seed in (1, 2, 3):
            jp = os.path.join("logs", "results", f"CUB_{arm}_{args.suffix}_seed{seed}.json")
            if not os.path.exists(jp):
                print(f"[skip] {arm} seed{seed} (无结果 json)", flush=True)
                continue
            meta = json.load(open(jp, encoding="utf-8"))
            m, head, dual = wire_model(meta, assets, device)
            dl2, dcos = drift(m, assets["t_feats"])
            with torch.no_grad():
                c_src, _ = concept_readings(m, assets["st_feats"])
            a_src = assets["st_attrs"]
            p_mean, p_med, _ = pearson_diag(c_src, a_src)
            b_mean, b_med = pearson_bestcol(c_src, a_src)
            auc, n_used = attr_auroc(c_src, a_src)
            a_pi = assets.get("st_attrs_per_image")
            if a_pi is not None:
                pi_mean, pi_med, _ = pearson_diag(c_src, a_pi)
                pi_auc, pi_n = attr_auroc(c_src, a_pi)
            else:
                pi_mean = pi_auc = None
                pi_n = 0
            run = f"CUB_{arm}_{args.suffix}_seed{seed}"
            row = {"run": run, "arm": arm, "seed": seed,
                   "target_acc": acc_map.get(run),
                   "drift_l2_tgt": round(dl2, 4), "drift_cos_tgt": round(dcos, 4),
                   "pearson_diag_mean": round(p_mean, 4), "pearson_diag_median": round(p_med, 4),
                   "pearson_bestcol_mean": round(b_mean, 4), "pearson_bestcol_median": round(b_med, 4),
                   "attr_auroc_mean": round(auc, 4), "auroc_concepts_used": n_used,
                   "pearson_img_mean": (round(pi_mean, 4) if pi_mean is not None else None),
                   "attr_auroc_img_mean": (round(pi_auc, 4) if pi_auc is not None else None),
                   "ckpt_sha256": sha256_file(meta["checkpoints"]["final"].replace("\\", "/"))}
            rows.append(row)
            print(f"  [{run}] drift_l2={dl2:.3f} cos={dcos:.4f} | "
                  f"P_diag={p_mean:.4f} P_best={b_mean:.4f} AUROC={auc:.4f}", flush=True)

    agg = {}
    for r in rows:
        agg.setdefault(r["arm"], []).append(r)
    table = {}
    for arm, v in sorted(agg.items()):
        table[arm] = {k: round(sum(x[k] for x in v) / len(v), 4)
                      for k in ("target_acc", "drift_l2_tgt", "drift_cos_tgt", "pearson_diag_mean",
                                "pearson_bestcol_mean", "attr_auroc_mean",
                                "pearson_img_mean", "attr_auroc_img_mean")}
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "protocol": "§2r P2: 不变头概念向量 (z̃@E_effᵀ); 属性=原版 CUB 类级连续属性按标签广播 "
                       "(概念↔属性列同序假设未验证, 同时报 bestcol 上界); 漂移基准=同一 E_eff 冻结读数",
           "runs": rows, "table": table}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[saved] {args.out} ({round(time.time()-t0,1)}s)", flush=True)
    print("\n==== 汇总 (per-arm 均值) ====")
    for k, v in table.items():
        print(f"  {k}: acc={v['target_acc']} drift_l2={v['drift_l2_tgt']} cos={v['drift_cos_tgt']} "
              f"P_diag={v['pearson_diag_mean']} P_img={v['pearson_img_mean']} "
              f"AUROC_img={v['attr_auroc_img_mean']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
