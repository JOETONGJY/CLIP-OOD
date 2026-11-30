"""B6 (GPT Phase 1, v2 修正版 2026-11-30): SPDA 类别保护子空间诊断 —— 指标定义按外审 P0 修正。

v1 的三处指标错误 (GPT 审查 f9f2a0b 发现, 全部修正):
  1. domain_kept = ||BsafeᵀBaug||² 实为 Baug 在抑制子空间上的投影能量 = γ=1 时**被移除**的比例
     (数值验证: removed + residual = total), v1 误读为"残留"并把结论写反 —— 更名 domain_overlap,
     并新增真实残留 domain_residual (γ=1 上界; 训练后实际 γ 无权重存档, 留待补测);
  2. proto_kept 实为类原型落在 Q 之外的能量 —— 更名 proto_outside_Q, 补 proto_protected 与
     抑制算子造成的原型能量损失 proto_removed_gamma1;
  3. concept_coupling 应用 QR 正交化后的 Bsafe 而非 Bfilt; orth_cols 改 SVD + 相对奇异值阈值
     (QR 对秩亏输入的列范数恒为 1, 无法剔除秩亏列)。
另: 类原型从均值计算起全程 float64 (v1 float32 中心化导致 PACS 数值秩 7 > 理论上限 6),
秩判定用相对奇异值阈值。

四个问题 (与 v1 相同):
  1. PACS 7 类的原型保护维数 k(τ_c) —— 秩饥饿证据;
  2. 保护维数增大时语言域子空间剩余可抑制能量衰减 (Q_joint 矛盾定量);
  3. 同维数下语义保护 vs 随机保护: 对视觉扰动子空间的移除能力 与 对类原型的保全;
  4. 全量 vs train_core 原型保护子空间差异 (P0 口径审计)。
重要边界: B 取 B_text (ΔB=0 初始近似); γ=1 为上界读数 —— 本诊断不支持对训练后 SRDA
抑制能力的任何结论, 训练后 B_adapt/B_safe/γ 几何待有权重存档后补测 (B4/B5 均为 --no_save_model)。
用法: python spda_protection_diagnosis.py
产物: experiment_results/SPDA-Protection/spda_protection_diagnosis.{json,md} (覆盖 v1)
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
TAU = 0.8
TAU_C_SWEEP = (0.6, 0.7, 0.8, 0.9, 0.95)
TAU_C = 0.9
JOINT_SWEEP = (16, 64, 128, 312)
REL_TOL = 1e-6                  # 相对奇异值阈值 (秩判定)
OUT_DIR = os.path.join("experiment_results", "SPDA-Protection")


def orth_cols(X):
    """列空间的正交基 (SVD + 相对奇异值阈值, 可靠剔除秩亏列; v1 的 QR 列范数判定失效)。"""
    U, S, _ = torch.linalg.svd(X, full_matrices=False)
    tol = float(S.max()) * REL_TOL if S.numel() else 0.0
    return U[:, S > tol]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    import clip  # noqa: E402

    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "tau": TAU, "tau_c": TAU_C,
           "rel_tol": REL_TOL,
           "note": "B6 v2 (外审 P0 修正): overlap=γ=1 可移除比例; residual=真实残留; "
                   "原型/耦合指标按 Bsafe 与 Q 外能量重定义。B=B_text 初始近似, γ=1 为上界, "
                   "不支持训练后抑制能力结论。",
           "per_dataset": {}}

    for ds in DATASETS:
        print(f"[{ds}] 构建数据集 (文本侧 domain_diffs)...", flush=True)
        _argv_backup = sys.argv
        sys.argv = [sys.argv[0], "--dataset", ds, "--CLIP_type",
                    os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")), "--epochs", "1"]
        from args import get_args as _get_args
        from data import get_dataset_classes
        ds_args = _get_args()
        ds_args.device = device
        ds_obj = get_dataset_classes(ds_args)[0]
        sys.argv = _argv_backup

        with torch.no_grad():
            clip_model, _ = clip.load(os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")),
                                      device=device)
            texts = clip.tokenize(list(ds_obj.concept2id.keys())).to(device)
            E = clip_model.encode_text(texts).float().cpu()
            del clip_model
            torch.cuda.empty_cache()
        E = (E / E.norm(dim=-1, keepdim=True)).double()
        K = E.size(0)

        diffs = ds_obj.domain_diffs.double().cpu()
        dirs = diffs.mean(dim=1)
        dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)
        _, S_svd, Vh = torch.linalg.svd(dirs, full_matrices=False)
        cum = torch.cumsum(S_svd ** 2, 0) / (S_svd ** 2).sum()
        m = int(torch.searchsorted(cum, torch.tensor(float(TAU))).item()) + 1
        B = Vh[:m].T.contiguous()

        # 类原型: 全程 float64 (P0 第 6 项; v1 float32 中心化的数值秩伪影)
        def protos_from(feats, labels):
            f = feats.double()
            f = f / f.norm(dim=-1, keepdim=True)
            C = int(labels.max().item()) + 1
            P = torch.stack([f[labels == c].mean(0) for c in range(C)])
            P = P / P.norm(dim=-1, keepdim=True)
            return P - P.mean(0, keepdim=True)

        d_full = torch.load(os.path.join("cache", f"{ds}_train.pt"), map_location="cpu")
        f_full = d_full["feats"].float()
        y_full = d_full["labels"].long()
        M_full = protos_from(f_full, y_full)
        S_M = torch.linalg.svdvals(M_full)
        rank_M = int((S_M > float(S_M.max()) * REL_TOL).sum().item())

        split_path = os.path.join("cache", f"{ds}_train_aug.pt")
        M_core = None
        if os.path.exists(split_path):
            sp = torch.load(split_path, map_location="cpu", weights_only=False)
            idx = torch.as_tensor(sp["split"]["train_core"], dtype=torch.long)
            M_core = protos_from(f_full[idx], y_full[idx])

        aug = torch.load(os.path.join("cache", f"aug_subspace_{ds}.pt"), map_location="cpu",
                         weights_only=False)
        Baug = aug["B_aug"].double()
        Baug_n2 = float(Baug.norm() ** 2)

        def q_of_protos(M, tau_c):
            _, S, VhM = torch.linalg.svd(M, full_matrices=False)
            cumM = torch.cumsum(S ** 2, 0) / (S ** 2).sum()
            k = int(torch.searchsorted(cumM, torch.tensor(float(tau_c))).item()) + 1
            return VhM[:k].T.contiguous(), k

        def metrics(Q):
            Q = Q.double()
            Bfilt = B - Q @ (Q.T @ B)
            Bsafe = orth_cols(Bfilt)
            remain_lang = float((B - Q @ (Q.T @ B)).norm() ** 2 / B.norm() ** 2)
            overlap = float((Bsafe.T @ Baug).norm() ** 2 / Baug_n2) if Bsafe.size(1) else 0.0
            residual = float((Baug - Bsafe @ (Bsafe.T @ Baug)).norm() ** 2 / Baug_n2) \
                if Bsafe.size(1) else 1.0
            proto_out = float((M_full - M_full @ (Q @ Q.T)).norm() ** 2 / M_full.norm() ** 2)
            proto_removed = float(((M_full @ Bsafe) @ Bsafe.T).norm() ** 2 / M_full.norm() ** 2) \
                if Bsafe.size(1) else 0.0
            concept_coupl = float((E @ Bsafe).norm() ** 2 / (E @ B).norm() ** 2) \
                if Bsafe.size(1) else 0.0
            return {"dims_protected": int(Q.size(1)), "dims_bsafe": int(Bsafe.size(1)),
                    "remain_lang": round(remain_lang, 4),
                    "domain_overlap_gamma1_removed": round(overlap, 4),
                    "domain_residual_gamma1": round(residual, 4),
                    "proto_outside_Q": round(proto_out, 4),
                    "proto_protected": round(1.0 - proto_out, 4),
                    "proto_removed_gamma1": round(proto_removed, 4),
                    "concept_coupling_bsafe": round(concept_coupl, 4)}

        rec = {"n_classes": int(diffs.size(1)), "n_concepts": int(K), "m_lang": m,
               "rank_centered_protos_float64": rank_M}

        rec["k_vs_tau_c"] = {}
        for tc in TAU_C_SWEEP:
            _, k = q_of_protos(M_full, tc)
            rec["k_vs_tau_c"][str(tc)] = k

        Q_cls, _ = q_of_protos(M_full, TAU_C)
        g = torch.Generator().manual_seed(42)
        R = torch.randn(768, Q_cls.size(1), generator=g, dtype=torch.float64)
        Q_rand = torch.linalg.qr(R)[0]
        rec["q_cls"] = metrics(Q_cls)
        rec["q_rand"] = metrics(Q_rand)
        if M_core is not None:
            Q_core, k_core = q_of_protos(M_core, TAU_C)
            rec["q_core"] = metrics(Q_core)
            k_min = min(Q_cls.size(1), Q_core.size(1))
            s = torch.linalg.svdvals(Q_cls.T @ Q_core)
            rec["q_cls_vs_core_mean_cos"] = round(float(s[:k_min].mean()), 4)
            rec["q_core_dims"] = int(Q_core.size(1))

        _, _, VhE = torch.linalg.svd(E, full_matrices=False)
        rec["q_joint_sweep"] = {}
        for j in JOINT_SWEEP:
            j = min(j, K)
            Q_E = VhE[:j].T.contiguous()
            Q_joint = orth_cols(torch.cat([Q_cls, Q_E], dim=1))
            rec["q_joint_sweep"][str(j)] = metrics(Q_joint)

        out["per_dataset"][ds] = rec
        print(f"[{ds}] K={K} m_lang={m} rank(M)={rank_M} "
              f"overlap cls/rand {rec['q_cls']['domain_overlap_gamma1_removed']}/"
              f"{rec['q_rand']['domain_overlap_gamma1_removed']} "
              f"coupling cls={rec['q_cls']['concept_coupling_bsafe']}", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT_DIR, "spda_protection_diagnosis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)

    lines = [f"# B6 v2 SPDA 类别保护子空间诊断 (零训练, τ={TAU}, τ_c={TAU_C}; 外审 P0 修正版)", "",
             "指标口径 (v2): domain_overlap = γ=1 时可移除的扰动子空间能量占比 (v1 误读为残留);",
             "domain_residual = 真实残留; proto_outside_Q = 类原型在 Q 外能量 (v1 误名为保留);",
             "concept_coupling_bsafe 按正交化后的 Bsafe 计算。B=B_text 初始近似, γ=1 为上界,",
             "不支持训练后 SRDA 抑制能力结论 (训练后几何待有权重存档补测)。", ""]
    for ds, rec in out["per_dataset"].items():
        lines.append(f"## {ds} (类数 {rec['n_classes']}, 概念数 K {rec['n_concepts']}, "
                     f"m_lang {rec['m_lang']}, 中心化原型 float64 秩 {rec['rank_centered_protos_float64']})")
        lines.append("")
        lines.append("τ_c 扫描 k: " + ", ".join(f"{k}:{v}" for k, v in rec["k_vs_tau_c"].items()))
        lines.append("")
        lines.append("| Q 候选 | 保护维数 | Bsafe维数 | 语言剩余可抑制 | 扰动可移除(γ=1) | 扰动残留(γ=1) | "
                     "原型在Q外 | 原型被抑制移除 | 概念耦合(Bsafe) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for name in ("q_cls", "q_rand", "q_core"):
            if name in rec:
                r = rec[name]
                lines.append(f"| {name} | {r['dims_protected']} | {r['dims_bsafe']} | {r['remain_lang']} | "
                             f"{r['domain_overlap_gamma1_removed']} | {r['domain_residual_gamma1']} | "
                             f"{r['proto_outside_Q']} | {r['proto_removed_gamma1']} | "
                             f"{r['concept_coupling_bsafe']} |")
        lines.append("")
        lines.append("Q_joint (类别 + 概念行空间) 扫描:")
        lines.append("")
        lines.append("| 概念保护维数 j | 联合维数 | 语言剩余可抑制 | 概念耦合(Bsafe) |")
        lines.append("|---|---|---|---|")
        for j, r in rec["q_joint_sweep"].items():
            lines.append(f"| {j} | {r['dims_protected']} | {r['remain_lang']} | {r['concept_coupling_bsafe']} |")
        lines.append("")
    with open(os.path.join(OUT_DIR, "spda_protection_diagnosis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[saved] {OUT_DIR}/spda_protection_diagnosis.{{json,md}}  ({out['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
