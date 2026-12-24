# -*- coding: utf-8 -*-
"""Ch4-Supplement Task B: 二阶统计分量消融 (P0 重点; 事后受控消融, 不改变默认配置)。

实现基准: experiment_results/Ch4-Supplement/B_statistics_ablation/math_implementation.md
(经独立审查员逐条核对修正后的版本)。要点:
  - 两路 (角度=原始概念白化余弦 / 距离=适配概念马氏判别) 的统计部分 Σ̂ = S/τ(S)+D/τ(D)
    (迹=2, τ(B)=max(tr,1e-10)) 套同一组变体: B0 尺度匹配单位阵 / B1 仅类内 / B2 仅增强变化 /
    B3 仅对角 / B4 完整(=正式 X3) / B5 同谱随机 (Λ=eig(Σ̂_B4), 随机正交基, 3 个随机化种子)。
  - 每分支正则保持正式配置: 角度路 λ_A=0.01 以 m.diagonal().add_(strength/K) 施加;
    距离路 λ_D=1 以 solve(M + I/K) 施加。
  - B4 组装逐算子复刻官方实现 (JointReadout.head / ConceptMetric.fit 的累加顺序与 clamp),
    内置逐位等价断言: 角度路 / 距离路 / 融合后 argmax 与官方 ReferenceHead 前向逐位相同。
    任何一条失败 => 不写任何产物, 退出码 1。
  - 概念构造直接复用 run_ch4_candidates.projectors (官方 Adapter 还原); 另断言自算角路中心
    与官方 ReferenceHead.center 逐位一致。
  - 尺度不变性 (math doc §5): 变体统一迹归一到 2, 使统计:正则比例与正式 X3 一致;
    两路得分均经 unit_scores, 整体尺度不进入比较。

规模: 6 数据集 x 5 seeds x 8 变体 (B0-B4 + B5 x 3 随机化种子) x 全部 split。
输出: experiment_results/Ch4-Supplement/B_statistics_ablation/{results.json, per_seed.csv,
      summary.md} (任一已存在即拒绝启动)。
运行: D:/anaconda3/envs/trl4060/python.exe ch4_supp_b_statistics.py [--allow_shared_gpu]
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

OUT_DIR = os.path.join("experiment_results", "Ch4-Supplement", "B_statistics_ablation")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA", "OfficeHome"]
SEEDS = [1, 2, 3, 4, 5]
CORE_VARIANTS = ["B0", "B1", "B2", "B3", "B4"]
RAND_SEEDS = [101, 202, 303]
VARIANTS = CORE_VARIANTS + [f"B5_r{r}" for r in RAND_SEEDS]
LAMBDA_ANGULAR = 0.01          # 正式配置 strength (ReferenceHead.fit 默认)
TOL_SPEC = 1e-9                # B5 与 B4 的谱一致性 (相对偏差)
STRENGTH_ANGULAR = LAMBDA_ANGULAR


def gpu_context(allow_shared):
    def q(fields, kind):
        r = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader"],
                           capture_output=True, text=True)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]

    def is_own(ln):
        return ln.split(",")[0].strip() == str(os.getpid())

    listed = [ln for ln in q("pid,process_name,used_memory", "compute-apps") if not is_own(ln)]
    apps = [ln for ln in listed if "python" in ln.lower()]
    if apps and not allow_shared:
        print("拒绝启动: 同卡有其它 python 计算进程 ——\n  " + "\n  ".join(apps)
              + "\n(确要继续加 --allow_shared_gpu)")
        return None
    return {"other_python_compute_apps": apps, "gpu": q("name,memory.total", "gpu")}


def acc(scores, y):
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite variant scores")
    return float((scores.argmax(1) == y).double().mean() * 100)


def make_variant(variant, stats_full, sw, sc, dim, rand_q=None):
    """由 (迹=2 的) 统计部分构造变体。sw/sc 为迹归一到 1 的两个分量。"""
    if variant == "B4":
        return stats_full
    if variant == "B1":
        return 2.0 * sw
    if variant == "B2":
        return 2.0 * sc
    if variant == "B3":
        return torch.diag(torch.diagonal(stats_full))
    if variant == "B0":
        return 2.0 * torch.eye(dim, device=stats_full.device,
                               dtype=stats_full.dtype) / dim
    if variant.startswith("B5"):
        lam, V = torch.linalg.eigh(stats_full)                 # 升序
        lam = lam.clamp_min(0).flip(0)
        V = V.flip(1)
        q = rand_q.to(device=stats_full.device, dtype=stats_full.dtype)
        return (q * lam) @ q.T                                 # Q diag(λ) Qᵀ
    raise ValueError(variant)


def angular_branch(raw_views, labels, n_cls):
    """角度路统计 —— 逐算子复刻 JointReadout(raw,raw,labels,'raw') 的构造。
    raw_views: [clean, *views] 的 train_core 原始概念 (DEVICE)。返回 (mu, within, change, center)。"""
    center = raw_views[0].mean(0)                              # 官方 means[0] (JointReadout mode='raw')
    u = [torch.nn.functional.normalize(x - center) for x in raw_views]
    clean = u[0]
    y = torch.nn.functional.one_hot(labels, n_cls).to(clean)
    mu = y.T @ clean / y.sum(0)[:, None]
    residual = clean - mu[labels]
    within = residual.T @ residual
    change = torch.zeros_like(within)
    for x in u[1:]:
        delta = x - clean
        change += delta.T @ delta
    return mu, within, change, center


def angular_weights(mu, within, change, variant, dim, rand_q=None):
    """角度路权重 —— 逐算子复刻 JointReadout.head(strength, control='paired', angular=True)。"""
    sw = within / within.trace().clamp_min(1e-10)
    sc = change / change.trace().clamp_min(1e-10)
    stats_full = sw + sc
    stats = make_variant(variant, stats_full, sw, sc, dim, rand_q)
    m = stats.clone()
    m.diagonal().add_(STRENGTH_ANGULAR / m.size(0))
    w = torch.linalg.solve(m, mu.T).T
    norm2 = (w * mu).sum(1)
    return w / norm2.clamp_min(1e-10).sqrt()[:, None], m, stats_full


def disc_branch(ada_views, labels, n_cls):
    """距离路统计 —— 逐算子复刻 ConceptMetric.fit(..., mode='paired') (不含正则)。
    ada_views: [clean, *views] 的 train_core 适配概念 (DEVICE, 不做中心化/归一化)。
    返回 (mu, sw, sc): sw/sc 为各自迹归一到 1 的分量 (官方 M = sw + sc 后加 I/K 求解)。"""
    clean = ada_views[0]
    y = torch.nn.functional.one_hot(labels, n_cls).to(clean)
    counts = y.sum(0)
    if (counts == 0).any():
        raise ValueError("missing class")
    mu = (y.T @ clean) / counts[:, None]
    residual = clean - mu[labels]
    scatter = residual.T @ residual
    scale = scatter.trace().clamp_min(1e-10)
    sw = scatter / scale
    delta = torch.zeros_like(scatter)
    for v in ada_views[1:]:
        diff = v - clean
        delta += diff.T @ diff
    sc = delta / delta.trace().clamp_min(1e-10)
    return mu, sw, sc


def disc_weights(mu, sw, sc, variant, dim, rand_q=None):
    """距离路权重 —— 复刻 ConceptMetric.solve(M + I/K, mu.T) 与 bias。"""
    stats_full = sw + sc                                       # 与官方 scatter(+delta) 逐位同序
    stats = make_variant(variant, stats_full, sw, sc, dim, rand_q)
    eye = torch.eye(dim, device=stats.device, dtype=stats.dtype)
    w = torch.linalg.solve(stats + eye / dim, mu.T).T
    bias = -0.5 * (mu * w).sum(1)
    return w, bias, stats, stats_full


def rand_orthogonal(dim, seed):
    g = torch.Generator().manual_seed(int(seed))
    q = torch.linalg.qr(torch.randn(dim, dim, generator=g))[0]
    return q


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow_shared_gpu", action="store_true")
    a = ap.parse_args()
    ROOT = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(ROOT, "run_joint_readout.py")):
        print("拒绝启动: 脚本目录异常")
        return 1
    if not os.path.isdir("cache"):
        print("拒绝启动: 请在仓库根目录运行 (当前工作目录下没有 cache/)")
        return 1
    if gpu_context(a.allow_shared_gpu) is None:
        return 2
    for fn in ("results.json", "per_seed.csv", "summary.md"):
        if os.path.exists(os.path.join(OUT_DIR, fn)):
            print(f"拒绝启动: {os.path.join(OUT_DIR, fn)} 已存在")
            return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    from torch.nn import functional as F
    from model.concept_metric import unit_scores
    from model.reference_head import ReferenceHead
    from probe_concept_metric import DEVICE, embeddings, load
    from run_ch4_candidates import EXTRA, projectors
    from run_status import git_info

    rows = []                       # {ds,seed,split,variant[,rand_seed],acc}
    conds = []                      # {ds,seed,variant,branch,cond}
    spec_check = 0.0                # B5 谱一致性 (float64 构造级; 硬闸)
    spec_check_f32 = 0.0            # B5 float32 求解矩阵的谱偏差 (软指标, 不设闸)
    fail = []                       # 等价性断言失败清单 (任何一条 => 不写产物)
    score_diffs = []                # B4 融合分数与官方的最大绝对差 (软指标, 逐 ds/seed)
    dom = {}                        # dom[variant][ds] = [逐 seed 目标域均值]

    for ds in DSS:
        E = embeddings([ds])[ds]
        data = load(f"cache/{ds}_train_aug.pt")
        targets = {"original": load(f"cache/{ds}_target_test.pt")}
        for d in EXTRA.get(ds, ()):
            targets[d] = load(f"cache/{ds}_metric_{d}_v1.pt")
        domain_keys = ["original", *EXTRA.get(ds, ())]
        labels = data["labels"].long().to(DEVICE)
        n_cls = int(labels.max().item()) + 1
        Kc = int(E.size(0))
        for seed in SEEDS:
            head, project = projectors(ds, "I7ddo", seed, E)
            tr, va = (torch.as_tensor(data["split"][s]).long()
                      for s in ("train_core", "heldout_val"))
            assert torch.equal(torch.cat((tr, va)).sort().values,
                               torch.arange(len(labels))), "invalid split"

            def pair(x):
                return F.normalize(x.float().to(DEVICE)) @ E.T, project(x)

            train, split_scores = [], {}
            for i, x in enumerate([data["clean_feats"], *data["aug_feats"].values()]):
                train.append(pair(x[tr]))
                split_scores["clean" if not i else f"view{i}"] = (*pair(x[va]), labels[va])
            for key, t in targets.items():
                split_scores[key] = (*pair(F.normalize(t["feats"].float())), t["labels"].to(DEVICE))
            raw_list, ada_list = zip(*train)
            y_tr = labels[tr]

            # 官方 X3 (断言锚点)
            joint = ReferenceHead.fit(raw_list, ada_list, y_tr, control="paired")

            # 两路统计 (B4 复刻官方)
            mu_a, within, change, center = angular_branch(list(raw_list), y_tr, n_cls)
            if not torch.equal(center, joint.center):
                fail.append(f"{ds}/s{seed}: 角路中心与官方 ReferenceHead.center 不一致")
            mu_d, sw_d, sc_d = disc_branch(list(ada_list), y_tr, n_cls)

            # 逐 split 的两路输入与官方分数 (raw 一并携带: B4 官方锚点必须用当前 split 的 r)
            split_io = {}
            for key, (r, c, y) in split_scores.items():
                split_io[key] = (r, F.normalize(r - center), c, y)

            per_variant_scores = {}
            for variant in VARIANTS:
                rand_q = rand_orthogonal(Kc, variant.split("_r")[1]) if variant.startswith("B5") else None
                # ---- 角度路 ----
                w_a, m_a, stats_a = angular_weights(mu_a, within, change, variant, Kc, rand_q)
                # ---- 距离路 ----
                w_d, b_d, stats_d, stats_d_full = disc_weights(mu_d, sw_d, sc_d, variant, Kc, rand_q)
                # ---- 谱一致性 (仅 B5): float64 构造级断言 + float32 软指标 ----
                if variant.startswith("B5"):
                    rand_seed = int(variant.split("_r")[1])
                    # 构造级断言 (float64): B5 公式 (Λ 取迹=2 统计部分) 的谱与 B4 一致。
                    # 若 Λ 误取含正则的完整 M_B4, 偏差 ~λ/K ≈ 1e-5, 1e-9 容差可抓。
                    # (float32 求解矩阵的谱底噪 ~5e-7, 不能用 1e-9 硬闸 —— 审查员实测)
                    g64 = torch.Generator().manual_seed(rand_seed)
                    q64 = torch.linalg.qr(torch.randn(Kc, Kc, generator=g64,
                                                      dtype=torch.float64))[0].to(DEVICE)
                    eye64 = torch.eye(Kc, dtype=torch.float64, device=DEVICE)
                    for stats_full, reg64 in ((stats_a, STRENGTH_ANGULAR / Kc),
                                              (stats_d_full, 1.0 / Kc)):
                        lam64 = torch.linalg.eigvalsh(stats_full.double()).clamp_min(0)
                        m5_64 = (q64 * lam64) @ q64.T + reg64 * eye64
                        m4_64 = stats_full.double() + reg64 * eye64
                        e5 = torch.linalg.eigvalsh(m5_64)
                        e4 = torch.linalg.eigvalsh(m4_64)
                        rel = float((e5 - e4).abs().max() / e4.abs().max().clamp_min(1e-30))
                        spec_check = max(spec_check, rel)
                    # float32 求解矩阵的实际谱偏差 (软指标, 记录不设闸)
                    eye = torch.eye(Kc, device=DEVICE, dtype=stats_d.dtype)
                    m4_a32 = stats_a.clone()
                    m4_a32.diagonal().add_(STRENGTH_ANGULAR / Kc)
                    for m5_32, m4_32 in ((m_a, m4_a32),
                                         (stats_d + eye / Kc, stats_d_full + eye / Kc)):
                        e5 = torch.linalg.eigvalsh(m5_32.double())
                        e4 = torch.linalg.eigvalsh(m4_32.double())
                        spec_check_f32 = max(spec_check_f32, float(
                            (e5.sort().values - e4.sort().values).abs().max()
                            / e4.abs().max().clamp_min(1e-30)))
                # ---- 条件数 (float64, 实际求解的矩阵) ----
                eye_c = torch.eye(Kc, device=DEVICE, dtype=torch.float64)
                conds.append({"ds": ds, "seed": seed, "variant": variant,
                              "cond_angular": float(torch.linalg.cond(m_a.double())),
                              "cond_disc": float(torch.linalg.cond(
                                  stats_d.double() + eye_c / Kc))})
                # ---- 逐 split 评估 ----
                for key, (r, u_t, c, y) in split_io.items():
                    ang = F.linear(u_t, w_a)
                    disc = F.linear(c, w_d, b_d)
                    fused = unit_scores(ang) + unit_scores(disc)
                    if variant == "B4":
                        off_ang = unit_scores(joint.angular(u_t))
                        off_disc = unit_scores(joint.discriminant(c))
                        off = joint(r, c)
                        if not torch.equal(ang.argmax(1), off_ang.argmax(1)):
                            fail.append(f"{ds}/s{seed}/{key}: B4 角度路 argmax 与官方不一致")
                        if not torch.equal(disc.argmax(1), off_disc.argmax(1)):
                            fail.append(f"{ds}/s{seed}/{key}: B4 距离路 argmax 与官方不一致")
                        if not torch.equal(fused.argmax(1), off.argmax(1)):
                            fail.append(f"{ds}/s{seed}/{key}: B4 融合 argmax 与官方不一致")
                        score_diffs.append(float((fused - off).abs().max()))
                    rows.append({"ds": ds, "seed": seed, "split": key, "variant": variant,
                                 "rand_seed": (int(variant.split("_r")[1])
                                               if variant.startswith("B5") else None),
                                 "acc": acc(fused, y)})
                    per_variant_scores.setdefault(variant, {})[key] = rows[-1]["acc"]
            for variant in VARIANTS:
                dom.setdefault(variant, {}).setdefault(ds, []).append(
                    statistics.mean(per_variant_scores[variant][k] for k in domain_keys))
            print(f"[B] {ds} seed{seed}: " + " ".join(
                f"{v}={dom[v][ds][-1]:.2f}" for v in CORE_VARIANTS), flush=True)
        del head, project

    if fail:
        print(f"[B] 等价性断言失败 ({len(fail)} 条) —— 不写任何产物:")
        for f_ in fail[:20]:
            print("  " + f_)
        return 1
    if spec_check > TOL_SPEC:
        print(f"[B] B5 谱一致性失败: 最差相对偏差 {spec_check:.3e} > {TOL_SPEC:g} —— 不写产物")
        return 1

    # ---- 配对差: B4 相对各变体 (逐种子, 30 对/变体) ----
    paired = {}
    for variant in VARIANTS:
        if variant == "B4":
            continue
        diffs = [x - y for ds in DSS for x, y in zip(dom["B4"][ds], dom[variant][ds])]
        paired[variant] = {"n_pairs": len(diffs), "n_pos": sum(d > 0 for d in diffs),
                           "n_tie": sum(d == 0 for d in diffs), "n_neg": sum(d < 0 for d in diffs),
                           "mean": statistics.mean(diffs)}

    macro = {v: statistics.mean(statistics.mean(dom[v][ds]) for ds in DSS) for v in VARIANTS}
    with open(os.path.join(OUT_DIR, "results.json"), "x", encoding="utf8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
                   "note": "事后受控消融: 变体仅替换统计部分 (迹归一到 2), 正则保持正式配置; "
                           "B4 逐位等价断言 + B5 谱一致性断言全部通过后才写产物",
                   "variants": VARIANTS, "rand_seeds": RAND_SEEDS,
                   "equivalence": {"fail_count": 0,
                                   "max_fused_score_abs_diff": max(score_diffs),
                                   "b5_spectrum_max_rel_dev_float64": spec_check,
                                   "b5_spectrum_max_rel_dev_float32_soft": spec_check_f32,
                                   "tolerance_float64": TOL_SPEC,
                                   "solve_failure_policy": "fatal (无回退; 异常即中止, 不产生部分产物)"},
                   "rows": rows, "cond_numbers": conds,
                   "per_seed_domain_mean": {v: dom[v] for v in VARIANTS},
                   "macro": macro, "paired_B4_minus_variant": paired}, f, indent=2)
    with open(os.path.join(OUT_DIR, "per_seed.csv"), "x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "rand_seed", "ds", "seed", "target_domain_mean"])
        for v in VARIANTS:
            for i, ds in enumerate(DSS):
                for s_i, seed in enumerate(SEEDS):
                    w.writerow([v, (v.split("_r")[1] if v.startswith("B5") else ""),
                                ds, seed, dom[v][ds][s_i]])

    L = ["# Task B: 二阶统计分量消融 (事后受控消融; 变体仅替换统计部分, 迹=2, 正则保持正式配置)", "",
         f"- 等价性断言: B4 与官方 X3 逐位一致 (角度/距离/融合 argmax; 全部通过); "
         f"B4 融合分数与官方最大绝对差 {max(score_diffs):.2e}。",
         f"- B5 谱一致性: 与 B4 完整矩阵的最大特征值相对偏差 {spec_check:.2e} (容差 {TOL_SPEC:g})。", "",
         "| 变体 | " + " | ".join(DSS) + " | 六集宏平均 | B4−变体 (逐种子 30 对均值; 正/平/负) |",
         "|---|" + "---:|" * (len(DSS) + 2)]
    for v in VARIANTS:
        p = paired.get(v)
        ptxt = "—" if p is None else (
            f"{p['mean']:+.2f} ({p['n_pos']}/{p['n_tie']}/{p['n_neg']})")
        L.append(f"| {v} | " + " | ".join(f"{statistics.mean(dom[v][ds]):.2f}" for ds in DSS)
                 + f" | **{macro[v]:.2f}** | {ptxt} |")
    L += ["", "逐数据集配对差 (B4 − 变体, 逐种子均值, pp):", "",
          "| 变体 | " + " | ".join(DSS) + " |", "|---|" + "---:|" * len(DSS)]
    for v in VARIANTS:
        if v == "B4":
            continue
        cells = []
        for ds in DSS:
            d = [x - y for x, y in zip(dom["B4"][ds], dom[v][ds])]
            cells.append(f"{statistics.mean(d):+.2f}")
        L.append(f"| {v} | " + " | ".join(cells) + " |")
    L += ["", "## 条件数概览 (float64, 逐变体在 30 个 (ds,seed) 上的最大值)", "",
          "| 变体 | 角路 max cond | 距离路 max cond |", "|---|---:|---:|"]
    for v in VARIANTS:
        ca = max(c["cond_angular"] for c in conds if c["variant"] == v)
        cd = max(c["cond_disc"] for c in conds if c["variant"] == v)
        L.append(f"| {v} | {ca:.3e} | {cd:.3e} |")
    L += ["", "边界: 消融同时作用于两路 (单一变量 = 统计矩阵方向结构); 分支级拆解留作可选补充; "
              "不预设 B4 最优, 负结果如实报告。", ""]
    with open(os.path.join(OUT_DIR, "summary.md"), "x", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")

    print(f"\n[B] 宏平均: " + " ".join(f"{v}:{macro[v]:.2f}" for v in VARIANTS))
    print(f"[B] B4≡官方 逐位断言通过; 谱偏差 {spec_check:.2e}; 分数最大差 {max(score_diffs):.2e} "
          f"-> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
