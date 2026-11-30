"""B6 (GPT Phase 1): SPDA 类别保护子空间诊断 —— PACS 秩饥饿与 Q_joint 矛盾的定量刻画 (零训练)。

回答交叉评审提出的四个问题:
  1. PACS 只有 7 类: 中心化类原型 M ∈ R^{7×768} 秩 ≤ 6, τ_c=0.9 下实际保护维数 k 是多少 (秩饥饿证据)?
  2. 保护维数增大时, 语言域子空间的剩余可抑制能量衰减多快 (Q_joint 矛盾 "EB_safe=0 ⇒ 抑制失效" 的定量版)?
  3. 同维数下, 语义保护 (类别原型) 与随机保护对视觉扰动子空间的移除能力有无差别 (语义保护的特定价值)?
  4. 全量缓存 vs train_core 划分的类原型保护子空间差多远 (P0 修复后的口径影响)?

方法 (与模型同一构造, float64):
  B   = 类平均语言域方向 SVD 前 m(τ=0.8) 维 (cbm_models.clip_cbm_subspace 同式);
  Q   = 中心化类原型 SVD 前 k(τ_c) 维 (main_spda.spda_setup 同式); 对照: 随机正交基 / 概念行空间联合;
  指标:
    remain_lang  = ||(I−QQᵀ)B||_F² / ||B||_F²   语言子空间剩余可抑制能量占比 (↓=保护吃掉越多抑制能力);
    domain_kept  = ||Bsafeᵀ B_aug||_F² / ||B_aug||_F²   视觉扰动子空间经软抑制后残留能量 (Bsafe=orth((I−QQᵀ)B));
    proto_kept   = ||M(I−QQᵀ)||_F² / ||M||_F²   类原型能量保留 (语义保护的直接目的);
    concept_coupl= ||E Bsafe||_F² / ||E B||_F²   概念响应仍可被语言子空间改变的比例 (Q_joint 矛盾读数)。
用法: python spda_protection_diagnosis.py
产物: experiment_results/SPDA-Protection/spda_protection_diagnosis.{json,md}
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402

DATASETS = ("PACS", "CUB", "AWA2", "LADA")
TAU = 0.8                      # 语言子空间能量阈值 (与模型一致)
TAU_C_SWEEP = (0.6, 0.7, 0.8, 0.9, 0.95)
TAU_C = 0.9                    # spda 默认
JOINT_SWEEP = (16, 64, 128, 312)   # Q_joint 概念保护维数扫描
OUT_DIR = os.path.join("experiment_results", "SPDA-Protection")


def orth_cols(X):
    """列空间的标准正交基 (丢掉数值零列)。"""
    Qr = torch.linalg.qr(X)[0]
    norms = Qr.norm(dim=0)
    return Qr[:, norms > 1e-6]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    _argv_backup = sys.argv

    import clip  # noqa: E402

    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "tau": TAU, "tau_c": TAU_C,
           "note": "B6 零训练诊断: SPDA 类别保护子空间的秩饥饿 / Q_joint 矛盾 / 随机保护对照。",
           "per_dataset": {}}

    for ds in DATASETS:
        print(f"[{ds}] 构建数据集 (文本侧 domain_diffs)...", flush=True)
        sys.argv = [sys.argv[0], "--dataset", ds, "--CLIP_type",
                    os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), "--epochs", "1"]
        from args import get_args as _get_args
        from data import get_dataset_classes
        ds_args = _get_args()
        ds_args.device = device
        ds_obj = get_dataset_classes(ds_args)[0]
        sys.argv = _argv_backup

        # E: 概念嵌入 (与 cbm_models 同一构造); B: 语言子空间 (类平均方向 SVD)
        with torch.no_grad():
            clip_model, _ = clip.load(os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")),
                                      device=device)
            texts = clip.tokenize(list(ds_obj.concept2id.keys())).to(device)
            E = clip_model.encode_text(texts).float().cpu()
            del clip_model
            torch.cuda.empty_cache()
        E = (E / E.norm(dim=-1, keepdim=True)).double()
        K = E.size(0)

        diffs = ds_obj.domain_diffs.double().cpu()          # (N, C, 768)
        dirs = diffs.mean(dim=1)
        dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)
        _, S_svd, Vh = torch.linalg.svd(dirs, full_matrices=False)
        cum = torch.cumsum(S_svd ** 2, 0) / (S_svd ** 2).sum()
        m = int(torch.searchsorted(cum, torch.tensor(float(TAU))).item()) + 1
        B = Vh[:m].T.contiguous()                            # (768, m)
        n_classes = diffs.size(1)

        # 类原型 (全量缓存 / train_core 划分)
        def protos_from(feats, labels):
            C = int(labels.max().item()) + 1
            P = torch.stack([feats[labels == c].mean(0) for c in range(C)])
            P = P / P.norm(dim=-1, keepdim=True)
            return (P - P.mean(0, keepdim=True)).double()

        d_full = torch.load(os.path.join("cache", f"{ds}_train.pt"), map_location="cpu")
        f_full = d_full["feats"].float()
        f_full = f_full / f_full.norm(dim=-1, keepdim=True)
        y_full = d_full["labels"].long()
        M_full = protos_from(f_full, y_full)

        split_path = os.path.join("cache", f"{ds}_train_aug.pt")
        M_core = None
        if os.path.exists(split_path):
            sp = torch.load(split_path, map_location="cpu", weights_only=False)
            idx = torch.as_tensor(sp["split"]["train_core"], dtype=torch.long)
            M_core = protos_from(f_full[idx], y_full[idx])

        # 视觉扰动子空间 (域信息代理, 历史 B_aug)
        aug = torch.load(os.path.join("cache", f"aug_subspace_{ds}.pt"), map_location="cpu",
                         weights_only=False)
        Baug = aug["B_aug"].double()                          # (768, 32)

        def q_of_protos(M, tau_c):
            _, S, VhM = torch.linalg.svd(M, full_matrices=False)
            cumM = torch.cumsum(S ** 2, 0) / (S ** 2).sum()
            k = int(torch.searchsorted(cumM, torch.tensor(float(tau_c))).item()) + 1
            return VhM[:k].T.contiguous(), k

        def metrics(Q):
            P = torch.eye(768, dtype=torch.float64) - Q @ Q.T
            remain_lang = float((P @ B).norm() ** 2 / B.norm() ** 2)
            Bfilt = B - Q @ (Q.T @ B)
            Bsafe = orth_cols(Bfilt)
            domain_kept = float((Bsafe.T @ Baug).norm() ** 2 / Baug.norm() ** 2) if Bsafe.size(1) else 1.0
            concept_coupl = float((E @ Bfilt).norm() ** 2 / (E @ B).norm() ** 2) if Bsafe.size(1) else 0.0
            proto_kept = float((M_full - M_full @ (Q @ Q.T)).norm() ** 2 / M_full.norm() ** 2)
            return {"dims": int(Q.size(1)), "remain_lang": round(remain_lang, 4),
                    "domain_kept": round(domain_kept, 4), "proto_kept": round(proto_kept, 4),
                    "concept_coupling": round(concept_coupl, 4)}

        rec = {"n_classes": n_classes, "m_lang": m,
               "rank_centered_protos_full": int(torch.linalg.matrix_rank(M_full).item())}

        # ① τ_c 扫描: PACS 秩饥饿证据
        rec["k_vs_tau_c"] = {}
        for tc in TAU_C_SWEEP:
            _, k = q_of_protos(M_full, tc)
            rec["k_vs_tau_c"][str(tc)] = k

        # ②③ Q 候选对照
        Q_cls, k_cls = q_of_protos(M_full, TAU_C)
        g = torch.Generator().manual_seed(42)
        R = torch.randn(768, k_cls, generator=g, dtype=torch.float64)
        Q_rand = torch.linalg.qr(R)[0]
        rec["q_cls"] = metrics(Q_cls)
        rec["q_rand"] = metrics(Q_rand)
        if M_core is not None:
            Q_core, k_core = q_of_protos(M_core, TAU_C)
            rec["q_core"] = metrics(Q_core)
            # full vs core 原型子空间的主轴一致性 (子空间维数可能不同, 取较小维数投影比较)
            k_min = min(Q_cls.size(1), Q_core.size(1))
            s = torch.linalg.svdvals(Q_cls.T @ Q_core)
            rec["q_cls_vs_core_mean_cos"] = round(float(s[:k_min].mean()), 4)
            rec["q_core_dims"] = int(Q_core.size(1))

        # ② Q_joint 矛盾: 概念行空间保护维数扫描
        _, _, VhE = torch.linalg.svd(E, full_matrices=False)
        rec["q_joint_sweep"] = {}
        for j in JOINT_SWEEP:
            j = min(j, K)
            Q_E = VhE[:j].T.contiguous()
            Q_joint = orth_cols(torch.cat([Q_cls, Q_E], dim=1))
            rec["q_joint_sweep"][str(j)] = metrics(Q_joint)

        out["per_dataset"][ds] = rec
        print(f"[{ds}] m_lang={m} k(τ_c={TAU_C})={rec['q_cls']['dims']} "
              f"remain_lang cls/rand {rec['q_cls']['remain_lang']}/{rec['q_rand']['remain_lang']} "
              f"domain_kept {rec['q_cls']['domain_kept']}/{rec['q_rand']['domain_kept']}", flush=True)

    sys.argv = _argv_backup
    os.makedirs(OUT_DIR, exist_ok=True)
    out["all_checks"] = {"elapsed_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(OUT_DIR, "spda_protection_diagnosis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)

    # md 摘要
    lines = [f"# B6 SPDA 类别保护子空间诊断 (零训练, τ={TAU}, τ_c={TAU_C})", ""]
    for ds, rec in out["per_dataset"].items():
        lines.append(f"## {ds} (类数 {rec['n_classes']}, m_lang {rec['m_lang']}, "
                     f"中心化原型秩 {rec['rank_centered_protos_full']})")
        lines.append("")
        lines.append("τ_c 扫描 k: " + ", ".join(f"{k}:{v}" for k, v in rec["k_vs_tau_c"].items()))
        lines.append("")
        lines.append("| Q 候选 | 维数 | 语言子空间剩余可抑制 | 视觉扰动残留 | 类原型保留 | 概念耦合比例 |")
        lines.append("|---|---|---|---|---|---|")
        for name in ("q_cls", "q_rand", "q_core"):
            if name in rec:
                r = rec[name]
                lines.append(f"| {name} | {r['dims']} | {r['remain_lang']} | {r['domain_kept']} | "
                             f"{r['proto_kept']} | {r['concept_coupling']} |")
        lines.append("")
        lines.append("Q_joint (类别 + 概念行空间) 扫描:")
        lines.append("")
        lines.append("| 概念保护维数 j | 联合维数 | 语言剩余可抑制 | 概念耦合比例 |")
        lines.append("|---|---|---|---|")
        for j, r in rec["q_joint_sweep"].items():
            lines.append(f"| {j} | {r['dims']} | {r['remain_lang']} | {r['concept_coupling']} |")
        lines.append("")
    with open(os.path.join(OUT_DIR, "spda_protection_diagnosis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[saved] {OUT_DIR}/spda_protection_diagnosis.{{json,md}}  "
          f"({out['all_checks']['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
