"""第四章 · 知识库构建 (训练与事后目标域评估共用的单一来源; 外审 P0-F)

严格要求 (外审 V2.2.1 实现验收指令):
  - CDG: Σ_c = Σ_c^train + β·Σ_c^aug-diff, β = median_c[tr(Σ^train)/tr(Σ^aug-diff)]
    (迹匹配, 全局共享; 零分母/小样本守卫; 逐类迹写入审计); 低秩近似消重复计数
    (σ_c² = 尾部特征值均值, CDG 内部对 top-r 特征值减 σ_c² —— lowrank_L 传入原始特征值,
    只减一次)
  - MPG: 球面 k-means 固定种子; 逐类样本数/空簇重初始化/中心单位范数偏差写入审计
  - VTJ: 视觉原型 = train_core 类均值; 文本嵌入由外部 encode_text_fn 提供 (prompt/类别
    索引/嵌入 SHA256 写入审计)
  - 全部: 严格 train_core (划分文件 SHA256 + train 缓存 SHA256 入审计); 类别排序与标签一致
"""
import hashlib
import json
import os

import torch


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_tensor(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _load_train_core(train_cache, subset_path):
    """返回 (feats 归一化 fp32, labels, train_core idx, split_sha)。"""
    d = torch.load(train_cache, map_location="cpu", weights_only=False)
    feats = d["feats"].float()
    labels = torch.as_tensor(d["labels"]).long()
    split_sha = None
    if subset_path:
        split = torch.load(subset_path, map_location="cpu", weights_only=False)["split"]
        idx = torch.as_tensor(split["train_core"], dtype=torch.long)
        assert torch.equal(torch.as_tensor(d["labels"])[idx], labels[idx]), \
            "train_core 子集标签与训练缓存不一致"
        assert idx.numel() + len(split["heldout_val"]) == labels.numel(), \
            "train_core + heldout_val != 完整训练集"
        split_sha = _sha256_file(subset_path)
    else:
        idx = torch.arange(labels.size(0))
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return feats[idx], labels[idx], idx, split_sha


def build_knowledge_bank(kt, train_cache, subset_path, dataset,
                         knowledge_k=4, knowledge_rank=8, bank_seed=42,
                         encode_text_fn=None, class_names=None, aug_cache=None,
                         text_embeddings=None, text_class_ids=None, write_audit=True):
    """构建知识库 kwargs + 审计记录。返回 (kwd, audit, audit_path)。

    vtj 文本来源二选一: encode_text_fn(class_names) 现场编码 (训练侧,
    传 model.encode_class_text), 或 text_embeddings 直接给归一化 (C,768) 张量
    (评估侧 CLIP 同源预编码)。
    write_audit=False 供评估侧 wire 重建使用 (audit workflow 实锤: 评估重写训练期
    审计 json 会掩盖训练期证据, 尤其 vtj 的 text_emb_sha256 是设备相关的)。"""
    train_sha = _sha256_file(train_cache)
    feats, labels, idx, split_sha = _load_train_core(train_cache, subset_path)
    classes = sorted(int(c) for c in labels.unique().tolist())
    cls_idx = {c: (labels == c).nonzero(as_tuple=True)[0] for c in classes}
    counts = {c: int(cls_idx[c].numel()) for c in classes}
    means = torch.stack([feats[cls_idx[c]].mean(0) for c in classes])       # (C, 768)
    D = feats.size(1)
    audit = {
        "dataset": dataset, "knowledge_type": kt, "dim": D,
        "train_cache": train_cache, "train_cache_sha256": train_sha,
        "subset_cache": subset_path or "(全量, 无划分)", "split_sha256": split_sha,
        "n_train_core": int(idx.numel()), "n_classes": len(classes),
        "class_counts_min": min(counts.values()), "class_counts_max": max(counts.values()),
        "per_class_counts": counts, "bank_seed": int(bank_seed),
        "train_core_subset_sha256": hashlib.sha256(idx.numpy().tobytes()).hexdigest(),
    }
    kwd = {}
    if kt == "cdg":
        # --- Σ_c^train (clean, 逐类: 样本数不等不能 stack 差分) ---
        covs_train = torch.stack([_cov(feats[cls_idx[c]] - means[i])
                                  for i, c in enumerate(classes)])
        tr_train = torch.diagonal(covs_train, dim1=-2, dim2=-1).sum(-1)     # (C,)
        # --- Σ_c^aug-diff (配对视图差分, 设计 A2): Δ_{i,v} = norm(z_{i,v}) − norm(z_i) ---
        aug_path = aug_cache or subset_path or \
            os.path.join("cache", f"{dataset}_train_aug.pt")
        aug = torch.load(aug_path, map_location="cpu", weights_only=False)
        clean = aug["clean_feats"].float()
        clean = clean / clean.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        assert torch.equal(torch.as_tensor(aug["labels"])[idx], labels), \
            "aug 缓存与 train 缓存样本顺序/标签不一致"
        covs_diff = []
        for i, c in enumerate(classes):
            sel = idx[cls_idx[c]]                    # train_core 局部下标 → 全局原始下标
            d_parts = []                             # (clean/aug 均为完整训练集索引空间)
            for _vn, v in aug["aug_feats"].items():
                zv = v[sel].float()
                zv = zv / zv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                d_parts.append(zv - clean[sel])
            Dc = torch.cat(d_parts, dim=0)                                  # (n_c*V, 768)
            covs_diff.append(_cov(Dc))
        covs_diff = torch.stack(covs_diff)
        tr_diff = torch.diagonal(covs_diff, dim1=-2, dim2=-1).sum(-1)
        # --- β 迹匹配: median_c tr(train)/tr(diff), 全局共享; 零分母/小样本守卫 ---
        ok = tr_diff > 1e-12
        ratios = torch.where(ok, tr_train / tr_diff.clamp_min(1e-12),
                             torch.ones_like(tr_train))
        beta = float(ratios[ok].median()) if bool(ok.any()) else 1.0
        if not bool(ok.all()):
            audit["beta_zero_denom_classes"] = int((~ok).sum())
        covs = covs_train + beta * covs_diff
        assert torch.isfinite(covs).all(), "CDG 协方差出现非有限值"
        evals, evecs = torch.linalg.eigh(covs)                              # 升序
        tail = evals[:, :-knowledge_rank].clamp_min(0)
        sigma_c = tail.mean(dim=1).clamp_min(0).sqrt()
        kwd = {"class_means": means.contiguous(),
               "lowrank_U": evecs[:, :, -knowledge_rank:].contiguous(),
               "lowrank_L": evals[:, -knowledge_rank:].clamp_min(0).contiguous(),
               "sigma_c": sigma_c.contiguous()}
        audit.update({
            "beta_trace_match": beta, "beta_rule": "median_c tr(train)/tr(aug-diff)",
            "tr_train_median": float(tr_train.median()),
            "tr_augdiff_median": float(tr_diff[ok].median()) if bool(ok.any()) else None,
            "knowledge_rank": int(knowledge_rank),
            "sigma_c_min": float(sigma_c.min()), "sigma_c_max": float(sigma_c.max()),
            "aug_cache": aug_path, "aug_cache_sha256": _sha256_file(aug_path),
            "lowrank_L_note": "原始 top-r 特征值 (未减 σ_c²); CDG 模块内 sqrt(clamp(λ−σ_c²,0)) 只减一次",
        })
    elif kt == "mpg":
        from model.knowledge_modules import spherical_kmeans
        K = int(knowledge_k)
        protos, reinit_total, max_dev = [], 0, 0.0
        for c in classes:
            fc = feats[cls_idx[c]]
            fc = fc / fc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            stats = {}
            protos.append(spherical_kmeans(fc, K, seed=bank_seed + c, stats=stats))
            reinit_total += stats["reinit_count"]
            dev = (protos[-1].norm(dim=-1) - 1.0).abs().max()
            max_dev = max(max_dev, float(dev))
        kwd = {"prototypes": torch.cat(protos, dim=0).contiguous()}          # (C*K, 768)
        audit.update({"K": K, "kmeans_empty_reinit_total": int(reinit_total),
                      "center_unit_norm_max_dev": max_dev,
                      "n_prototypes": int(kwd["prototypes"].size(0)),
                      "min_class_count_vs_K_ok": min(counts.values()) >= K})
    elif kt == "vtj":
        if text_embeddings is not None:                   # 评估侧: CLIP 同源预编码张量
            assert class_names is not None and text_class_ids is not None, \
                "text_embeddings 路径需 class_names (审计) + text_class_ids (对齐断言)"
            assert [int(c) for c in text_class_ids] == classes, \
                "text_embeddings 类别顺序与 train_core 类别不一致 (会静默错位检索)"
            t_c = text_embeddings.float()
        else:                                             # 训练侧: model.encode_class_text
            assert encode_text_fn is not None and class_names is not None, \
                "vtj 需要 encode_text_fn 与 class_names (id 升序)"
            t_c = encode_text_fn(class_names).float()
        t_c = t_c / t_c.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        assert torch.isfinite(t_c).all() and t_c.size(0) == len(classes)
        kwd = {"visual_prototypes": means.contiguous(), "text_embeddings": t_c.contiguous()}
        audit.update({
            "prompt_style": "class_name_mvp (首轮; GPT 逐类域不变描述列为后续扩展)",
            "prompts": list(class_names), "class_ids": classes,
            "text_emb_sha256": _sha256_tensor(t_c),
            "visual_proto_sha256": _sha256_tensor(means),
        })
    else:                                    # identity / capacity: 无知识库
        kwd = {}
    audit["bank_tensors_sha256"] = {k: _sha256_tensor(v) for k, v in kwd.items()}
    if not write_audit:
        return kwd, audit, None                  # 评估侧: 重建比对用, 不落盘
    os.makedirs("cache", exist_ok=True)
    # MPG 的 K 三档 (K2/K4/K8) 共用 kt="mpg", 审计文件必须按 K 独立命名, 防止互相覆盖
    k_suffix = f"_K{int(knowledge_k)}" if kt == "mpg" else ""
    audit_path = os.path.join("cache", f"knowledge_bank_{dataset}_{kt}{k_suffix}.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    return kwd, audit, audit_path


def _cov(X):
    """样本协方差 (n-1 归一; n=1 时零矩阵守卫)。"""
    n = X.size(0)
    if n <= 1:
        return torch.zeros(X.size(1), X.size(1))
    Xc = X - X.mean(0, keepdim=True)
    return Xc.T @ Xc / (n - 1)
