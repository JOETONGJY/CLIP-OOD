# -*- coding: utf-8 -*-
"""Ch4-Supplement Task D: 最终 X3 方法的概念解释性验证 (P0; 仅 CUB; 只读源域, 不碰目标域)。

三个子任务 (任务书 §Task D):

D1 概念表示层语义保持 (类级, 描述性):
  人工属性 = data/CUB/class_avg_attribute.pkl 的 200 类 x 312 属性矩阵 (CUB 官方类级属性)。
  概念-属性按【索引对齐】(GLM_D 已核实: 312 概念行 = 官方属性总数、组块结构一致; 官方
  attributes.txt 名表不在仓库, 逐项【文本】对齐不可验证 —— 全部结论带此 caveat)。
  指标 (原始概念 vs 适配概念的类均值激活 vs 属性列; 适配侧 5 seeds 均值±std):
    m1 逐概念 Spearman 相关 (200 类) 中位数 + 逐概念配对差 (adapted - raw) 的中位数与升降计数;
    m2 类级 top-K 重合率 K∈{10,25,50};
    m3 多输出 ridge 逐属性 R² 均值 (类级 200 样本, trace-scaled 正则, 描述性)。

D2 最终分类决策干预 (K∈{1,5,10,20}; 四头; 5 seeds; 各头读自己的原生输入):
  base     = I0 分类头 读 原始概念   (干预条件: r)
  free     = I7ddo 分类头 读 适配概念 (干预条件: c)
  x3_alone = 双路都读原始概念 (确定性) (干预条件: r_only / c_only / both)
  x3_free  = 角度路读原始 + 判别路读适配    (干预条件: r_only / c_only / both)
  概念重要性 = Codex 补实验协议 (避免"用干预效果定义重要性"的循环):
    贡献_k = mean_i | ∂(top1−top2 margin)/∂c_ik × (c_ik − μ_k) |, train_core 上计算;
    μ_k = 该输入的 train_core 逐概念均值 (= 干预替代值); 逐头独立排序;
    x3 的 both 条件重要性 = |g_r·Δr| + |g_c·Δc| 逐概念和。
  干预定义 (mirror GLM_D): 子集 T 内概念维替换为 μ_k, 其余不动; 源域 heldout_val 评估。
  随机对照: 每个 k 50 个随机子集 (generator seed=42 顺序抽取), 记录均值±样本 std。
  记录: 干预前 acc / 重要概念干预后 acc / 随机后 acc / 正确类得分变化 / 正确类−最大竞争类间隔变化。

D3 真实样本候选导出 (四类各 ≤20 候选 + 全集比例; seed 1 明细, 各 seed 记录比例):
  1) 角度对/判别错/融合对  2) 角度错/判别对/融合对  3) 两路均对  4) 融合失败
  字段: image_path (data/CUB/cub_train.txt, annos 顺序 = 缓存顺序), sample_id, ground_truth,
  angular/distance/fusion_prediction, branch_scores, top_concepts (两路激活 top-5 + 概念文本),
  attribute_mapping (caveat)。

输出: experiment_results/Ch4-Supplement/D_interpretability/{results.json, summary.md,
  d2_intervention.csv, case_studies/candidates_seed1.json} (任一已存在即拒绝启动)。
运行: D:/anaconda3/envs/trl4060/python.exe ch4_supp_d_interpretability.py [--allow_shared_gpu]
"""
import argparse
import csv
import json
import os
import pickle
import statistics
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # 模块级: restore_head 等函数引用
OUT_DIR = os.path.join("experiment_results", "Ch4-Supplement", "D_interpretability")
SEEDS = [1, 2, 3, 4, 5]
K_LIST = [1, 5, 10, 20]
N_RANDOM = 50
KS_OVERLAP = [10, 25, 50]
TOPK_CASE = 5
X3_CONDITIONS = ("r_only", "c_only", "both")
CAVEAT = ("概念-属性按索引对齐 (312 行 = CUB 官方属性总数, 组块结构一致, GLM_D 核实); "
          "官方 attributes.txt 名表不在仓库, 逐项文本对齐不可验证")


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


def spearman(x, y):
    """平均秩 Spearman (并列取平均秩); 常数向量返回 nan。numpy 实现。"""
    import numpy as np

    def rank(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=float)
        sv = v[order]
        i = 0
        while i < len(sv):
            j = i
            while j + 1 < len(sv) and sv[j + 1] == sv[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0 if j > i else float(i)
            i = j + 1
        return r

    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def restore_head(sd, K, n_cls):
    head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LayerNorm(K),
                               torch.nn.Linear(K, n_cls))
    head.load_state_dict({k[len("classifier."):]: v
                          for k, v in sd.items() if k.startswith("classifier.")})
    return head.eval().to(DEVICE)


def acc_of(s, y):
    if not torch.isfinite(s).all():
        raise ValueError("non-finite scores in D2")
    return float((s.argmax(1) == y).double().mean() * 100)


def intervene(c, dims, mu):
    out = c.clone()
    out[:, dims] = mu[dims][None, :]
    return out


@torch.enable_grad()
def grad_importance(score_of_leaf, c_train, mu):
    """Codex 协议: 贡献_k = mean_i |g_ik * (c_ik - mu_k)|。score_of_leaf(c) -> (B, C) 分数。"""
    c = c_train.detach().clone().requires_grad_(True)
    s = score_of_leaf(c)
    top2 = s.topk(2, dim=1).values
    (top2[:, 0] - top2[:, 1]).sum().backward()
    g = c.grad.detach()
    return (g * (c.detach() - mu)).abs().mean(dim=0).cpu()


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
    for fn in ("results.json", "summary.md", "d2_intervention.csv",
               os.path.join("case_studies", "candidates_seed1.json")):
        if os.path.exists(os.path.join(OUT_DIR, fn)):
            print(f"拒绝启动: {os.path.join(OUT_DIR, fn)} 已存在")
            return 1
    os.makedirs(os.path.join(OUT_DIR, "case_studies"), exist_ok=True)

    import numpy as np
    from torch.nn import functional as F
    from model.concept_metric import unit_scores
    from model.reference_head import ReferenceHead
    from probe_concept_metric import DEVICE, embeddings, load
    from run_ch4_candidates import projectors
    from run_status import git_info

    # ---- CUB 资产 ----
    E = embeddings(["CUB"])["CUB"]
    K = int(E.size(0))
    data = load("cache/CUB_train_aug.pt")
    labels = data["labels"].long().to(DEVICE)
    n_cls = int(labels.max().item()) + 1
    assert n_cls == 200, f"CUB 类数应为 200, 实际 {n_cls}"
    tr, va = (torch.as_tensor(data["split"][s]).long() for s in ("train_core", "heldout_val"))
    assert torch.equal(torch.cat((tr, va)).sort().values, torch.arange(len(labels)))
    y_tr, y_va = labels[tr], labels[va]
    with open("data/CUB/cub_train.txt", encoding="utf8") as f:
        annos = f.readlines()
    assert len(annos) == len(labels), "annos 与缓存长度不一致"
    rng_probe = np.random.default_rng(0)
    for i in rng_probe.choice(len(labels), size=min(64, len(labels)), replace=False):
        assert int(annos[int(i)].split(",")[1]) - 1 == int(labels[int(i)]), f"annos 标签错位 @{i}"
    with open("data/CUB/class_avg_attribute.pkl", "rb") as f:
        attr_map = pickle.load(f)
    attr = torch.stack([attr_map[c].float() for c in range(n_cls)]).to(DEVICE)   # (200, 312)
    assert attr.shape == (200, K), f"类级属性矩阵形状 {tuple(attr.shape)} != (200, {K})"
    with open("data/CUB/cub_concepts.txt", encoding="utf8") as f:
        names = list(dict.fromkeys(ln.rstrip() for ln in f if ln.strip()))
    assert len(names) == K, "概念名数与 K 不一致"
    attr_np = attr.cpu().numpy()

    # ---- 原始概念 (不依赖 seed) ----
    raw_all = F.normalize(data["clean_feats"].float().to(DEVICE)) @ E.T          # (N, K)
    raw_tr, raw_va = raw_all[tr], raw_all[va]
    mu_r = raw_tr.mean(0)
    raw_tr_views = [raw_all[tr]] + [F.normalize(v.float().to(DEVICE))[tr] @ E.T
                                    for v in data["aug_feats"].values()]
    onehot = F.one_hot(y_tr, n_cls).to(raw_tr)
    assert bool((onehot.sum(0) == 0).any()) is False, "train_core 缺类"
    cm_raw = onehot.T @ raw_tr / onehot.sum(0)[:, None]                          # (200, K)

    # ---- X3 Alone (确定性) ----
    joint_alone = ReferenceHead.fit(raw_tr_views, raw_tr_views, y_tr, control="paired")

    # ---- D1 ----
    def d1_metrics(cm):
        sp = [spearman(attr_np[:, k], cm[:, k].cpu().numpy()) for k in range(K)]
        sp_valid = [x for x in sp if x == x]
        out = {"spearman_median": statistics.median(sp_valid),
               "spearman_q25": float(np.quantile(sp_valid, 0.25)),
               "spearman_q75": float(np.quantile(sp_valid, 0.75)),
               "n_valid_concepts": len(sp_valid),
               "overlap_at_k": {}, "ridge_r2": None}
        for kk in KS_OVERLAP:
            ovs = []
            for ci in range(n_cls):
                top_attr = set(np.argsort(-attr_np[ci])[:kk].tolist())
                top_con = set(torch.topk(cm[ci], kk).indices.cpu().tolist())
                ovs.append(len(top_attr & top_con) / kk)
            out["overlap_at_k"][f"K={kk}"] = float(np.mean(ovs))
        X, Y = cm.double(), attr.double()
        g = X.T @ X
        lam = 0.1 * g.diagonal().mean().clamp_min(1e-6)
        W = torch.linalg.solve(g + lam * torch.eye(K, dtype=torch.float64, device=DEVICE), X.T @ Y)
        sse = ((Y - X @ W) ** 2).sum(0)
        sst = ((Y - Y.mean(0)) ** 2).sum(0).clamp_min(1e-30)
        out["ridge_r2"] = float((1 - sse / sst).mean())
        return out, sp

    d1_raw, sp_raw = d1_metrics(cm_raw)
    d1_ada_seeds, sp_ada_seeds = {}, []
    for seed in SEEDS:
        _, project = projectors("CUB", "I7ddo", seed, E)
        ada_tr_s = project(data["clean_feats"].float().to(DEVICE))[tr]
        cm_ada_s = onehot.T @ ada_tr_s / onehot.sum(0)[:, None]
        m, sp_s = d1_metrics(cm_ada_s)
        d1_ada_seeds[seed] = m
        sp_ada_seeds.append(sp_s)
        del project
    sp_ada_arr = np.array(sp_ada_seeds)                                          # (5, K)
    sp_raw_arr = np.array(sp_raw)                                                # (K,)
    valid = ~np.isnan(sp_ada_arr).any(0) & ~np.isnan(sp_raw_arr)                 # NaN 概念剔除
    sp_diff = sp_ada_arr.mean(0)[valid] - sp_raw_arr[valid]                      # 逐概念 adapted-raw
    d1 = {"caveat": CAVEAT,
          "raw": d1_raw,
          "adapted_per_seed": {str(s): d1_ada_seeds[s] for s in SEEDS},
          "adapted_mean": {
              "spearman_median": statistics.mean(d1_ada_seeds[s]["spearman_median"]
                                                 for s in SEEDS),
              "ridge_r2": statistics.mean(d1_ada_seeds[s]["ridge_r2"] for s in SEEDS),
              **{f"K={k}": statistics.mean(d1_ada_seeds[s]["overlap_at_k"][f"K={k}"]
                                           for s in SEEDS) for k in KS_OVERLAP}},
          "paired_spearman_adapted_minus_raw": {
              "n_valid_concepts": int(valid.sum()), "n_invalid": int((~valid).sum()),
              "median": float(np.median(sp_diff)), "n_up": int((sp_diff > 0).sum()),
              "n_down": int((sp_diff < 0).sum())}}

    # ---- D2 / D3 逐 seed ----
    d2_rows, d2, d3_counts, case_candidates = [], {}, {}, None
    for seed in SEEDS:
        _, project = projectors("CUB", "I7ddo", seed, E)
        ada_all = project(data["clean_feats"].float().to(DEVICE))
        ada_tr, ada_va = ada_all[tr], ada_all[va]
        mu_c = ada_tr.mean(0)
        head_free = restore_head(load(f"checkpoints/CUB_I7ddo_r2_seed{seed}_final.pth"), K, n_cls)
        head_base = restore_head(load(f"checkpoints/CUB_I0_r2_seed{seed}_final.pth"), K, n_cls)
        # clean + 7 增强, 与 raw_tr_views 的 [clean]+aug 结构镜像对齐 (ReferenceHead.fit 守卫)
        ada_tr_views = [ada_tr] + [project(v.float().to(DEVICE))[tr]
                                   for v in data["aug_feats"].values()]
        joint_free = ReferenceHead.fit(raw_tr_views, ada_tr_views, y_tr, control="paired")

        # 分数函数 (统一签名 (r, c); 各头读自己的原生输入)
        s_base = lambda r, c: head_base(r)                                       # noqa: E731
        s_free = lambda r, c: head_free(c)                                       # noqa: E731
        s_alone = lambda r, c: joint_alone(r, c)                                 # noqa: E731
        s_xfree = lambda r, c: joint_free(r, c)                                  # noqa: E731

        # 重要性 (逐头独立; Codex 协议; x3 单路条件的另一路输入固定为 train_core 原始值,
        # 与 heldout 干预时另一路保持原值一致 —— 审查 P1 修正)
        imp = {
            ("base", "r"): grad_importance(lambda t: head_base(t), raw_tr, mu_r),
            ("free", "c"): grad_importance(lambda t: head_free(t), ada_tr, mu_c),
            ("x3_alone", "r_only"): grad_importance(
                lambda t: joint_alone(t, raw_tr), raw_tr, mu_r),
            ("x3_alone", "c_only"): grad_importance(
                lambda t: joint_alone(raw_tr, t), raw_tr, mu_r),
            ("x3_free", "r_only"): grad_importance(
                lambda t: joint_free(t, ada_tr), raw_tr, mu_r),
            ("x3_free", "c_only"): grad_importance(
                lambda t: joint_free(raw_tr, t), ada_tr, mu_c),
        }
        for h in ("x3_alone", "x3_free"):
            ir = imp[(h, "r_only")]
            ic = imp[(h, "c_only")]
            imp[(h, "both")] = ir + ic

        # D2
        heads = {
            "base": {"score": s_base, "inputs": (raw_va, None), "mus": (mu_r, None),
                     "conds": ("r",)},
            "free": {"score": s_free, "inputs": (None, ada_va), "mus": (None, mu_c),
                     "conds": ("c",)},
            "x3_alone": {"score": s_alone, "inputs": (raw_va, raw_va),
                         "mus": (mu_r, mu_r), "conds": X3_CONDITIONS},
            "x3_free": {"score": s_xfree, "inputs": (raw_va, ada_va),
                        "mus": (mu_r, mu_c), "conds": X3_CONDITIONS},
        }
        gen = torch.Generator().manual_seed(42)
        d2[seed] = {}
        for hname, hd in heads.items():
            r_in0 = hd["inputs"][0]
            c_in0 = hd["inputs"][1]
            mu_r_h, mu_c_h = hd["mus"]
            s_before = hd["score"](r_in0, c_in0)
            acc0 = acc_of(s_before, y_va)
            rows_c = s_before.gather(1, y_va[:, None]).squeeze(1)
            comp = s_before.clone()
            comp.scatter_(1, y_va[:, None], float("-inf"))
            marg0 = rows_c - comp.max(1).values
            d2[seed][hname] = {}
            for cond in hd["conds"]:
                imp_vec = imp[(hname, cond if hname.startswith("x3") else cond)]
                if hname in ("base", "free"):
                    imp_vec = imp[(hname, cond)]
                r_mu = mu_r_h if (hname.startswith("x3") or hname == "base") else None
                c_mu = mu_c_h if (hname.startswith("x3") or hname == "free") else None

                def apply(dims):
                    r_t, c_t = r_in0, c_in0
                    if r_mu is not None and (hname == "base" or cond in ("r_only", "both")):
                        r_t = intervene(r_t, dims, r_mu)
                    if c_mu is not None and (hname == "free" or cond in ("c_only", "both")):
                        c_t = intervene(c_t, dims, c_mu)
                    return r_t, c_t

                d2[seed][hname][cond] = {}
                for kk in K_LIST:
                    dims = torch.topk(imp_vec, kk).indices.to(DEVICE)
                    r_t, c_t = apply(dims)
                    s_t = hd["score"](r_t, c_t)
                    acc_t = acc_of(s_t, y_va)
                    rows_t = s_t.gather(1, y_va[:, None]).squeeze(1)
                    comp_t = s_t.clone()
                    comp_t.scatter_(1, y_va[:, None], float("-inf"))
                    marg_t = rows_t - comp_t.max(1).values
                    rnd, rnd_dm = [], []
                    for _ in range(N_RANDOM):
                        dims_r = torch.randperm(K, generator=gen)[:kk].to(DEVICE)
                        r_r, c_r = apply(dims_r)
                        s_r = hd["score"](r_r, c_r)
                        rnd.append(acc_of(s_r, y_va))
                        rows_r = s_r.gather(1, y_va[:, None]).squeeze(1)
                        comp_r = s_r.clone()
                        comp_r.scatter_(1, y_va[:, None], float("-inf"))
                        rnd_dm.append(float((rows_r - comp_r.max(1).values - marg0).mean()))
                    entry = {"acc_before": acc0, "acc_targeted": acc_t,
                             "acc_random_mean": statistics.mean(rnd),
                             "acc_random_std": statistics.stdev(rnd),
                             "margin_delta_targeted": float((marg_t - marg0).mean()),
                             "margin_delta_random_mean": statistics.mean(rnd_dm),
                             "correct_score_delta_targeted":
                                 float((s_t.gather(1, y_va[:, None]).squeeze(1) - rows_c).mean())}
                    d2[seed][hname][cond][f"K{kk}"] = entry
                    d2_rows.append({"seed": seed, "head": hname, "condition": cond, "K": kk,
                                    **entry})
            print(f"[D2] seed{seed} {hname}: done", flush=True)

        # ---- D3 ----
        ang = unit_scores(joint_free.angular(F.normalize(raw_va - joint_free.center, dim=-1)))
        disc = unit_scores(joint_free.discriminant(ada_va))
        fuse = joint_free(raw_va, ada_va)
        ang_p, disc_p, fus_p = ang.argmax(1), disc.argmax(1), fuse.argmax(1)
        ang_c, disc_c, fus_c = (ang_p == y_va), (disc_p == y_va), (fus_p == y_va)
        d3_counts[seed] = {
            "frac_ang_only_correct": float((ang_c & ~disc_c).float().mean()),
            "frac_disc_only_correct": float((~ang_c & disc_c).float().mean()),
            "frac_both_correct": float((ang_c & disc_c).float().mean()),
            "frac_both_wrong": float((~ang_c & ~disc_c).float().mean()),
            "frac_fusion_wrong": float((~fus_c).float().mean()),
            "frac_type1_angC_discW_fuseC": float((ang_c & ~disc_c & fus_c).float().mean()),
            "frac_type2_angW_discC_fuseC": float((~ang_c & disc_c & fus_c).float().mean())}
        if seed == 1:
            ang_s0 = ang.max(1).values
            disc_s0 = disc.max(1).values
            fus_s0 = fuse.max(1).values
            marg_f = fus_s0 - fuse.scatter(1, fus_p[:, None], float("-inf")).max(1).values

            def case_record(i):
                i = int(i)
                gi = int(va[i].item())
                return {"sample_id": gi,
                        "image_path": annos[gi].split(",")[0],
                        "ground_truth": int(y_va[i].item()),
                        "angular_prediction": int(ang_p[i].item()),
                        "distance_prediction": int(disc_p[i].item()),
                        "fusion_prediction": int(fus_p[i].item()),
                        "branch_scores": {"angular_top": float(ang_s0[i]),
                                          "disc_top": float(disc_s0[i]),
                                          "fusion_top": float(fus_s0[i]),
                                          "fusion_margin": float(marg_f[i])},
                        "top_concepts": {
                            "angular": [{"idx": int(j), "concept": names[j],
                                         "activation": float(raw_va[i, j])}
                                        for j in torch.topk(raw_va[i], TOPK_CASE).indices.cpu()],
                            "disc": [{"idx": int(j), "concept": names[j],
                                      "activation": float(ada_va[i, j])}
                                     for j in torch.topk(ada_va[i], TOPK_CASE).indices.cpu()]},
                        "attribute_mapping": "index-aligned (名表不可验证)"}

            buckets = [("type1_ang_ok_disc_wrong_fuse_ok", ang_c & ~disc_c & fus_c),
                       ("type2_ang_wrong_disc_ok_fuse_ok", ~ang_c & disc_c & fus_c),
                       ("type3_both_correct", ang_c & disc_c),
                       ("type4_fusion_failed", ~fus_c)]
            case_candidates = {b: [case_record(i) for i in
                                   torch.nonzero(m).flatten()[:20].tolist()]
                               for b, m in buckets}
        del head_free, head_base, project

    # ---- 产物 ----
    with open(os.path.join(OUT_DIR, "results.json"), "x", encoding="utf8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
                   "note": "仅 CUB; 只读源域 (train_core 拟合 / heldout_val 评估), 目标域未触碰; "
                           "D2 重要性 = Codex 梯度贡献协议 (逐头独立, 避免干预效果自定义重要性的循环); "
                           "X3 Alone 确定性; 干预替代值 = 该输入的 train_core 逐概念均值",
                   "D1": d1,
                   "D2": {str(k): v for k, v in d2.items()},
                   "D2_protocol": {"K_list": K_LIST, "n_random": N_RANDOM,
                                   "random_seed_rule": "单 generator seed=42 顺序抽取, 逐 k 50 个子集",
                                   "importance": "mean_i |grad(top1-top2 margin)*(c-mu_train)|"},
                   "D3_counts": {str(k): v for k, v in d3_counts.items()}}, f, indent=2)
    with open(os.path.join(OUT_DIR, "d2_intervention.csv"), "x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "head", "condition", "K", "acc_before",
                                          "acc_targeted", "acc_random_mean", "acc_random_std",
                                          "margin_delta_targeted", "margin_delta_random_mean",
                                          "correct_score_delta_targeted"])
        w.writeheader()
        for r in d2_rows:
            w.writerow(r)
    with open(os.path.join(OUT_DIR, "case_studies", "candidates_seed1.json"), "x",
              encoding="utf8") as f:
        json.dump(case_candidates, f, ensure_ascii=False, indent=1)

    L = ["# Task D: 概念解释性验证 (CUB; 源域 heldout_val; 索引对齐 caveat)", "",
         "## D1 概念表示层语义保持 (类级, 描述性)", "",
         f"- raw: spearman 中位 {d1['raw']['spearman_median']:.4f}, ridge R² {d1['raw']['ridge_r2']:.4f}, "
         + ", ".join(f"K={k} 重合 {d1['raw']['overlap_at_k'][f'K={k}']:.3f}" for k in KS_OVERLAP) + ";",
         f"- adapted (5 seeds 均值): spearman 中位 {d1['adapted_mean']['spearman_median']:.4f}, "
         f"ridge R² {d1['adapted_mean']['ridge_r2']:.4f}, "
         + ", ".join(f"K={k} 重合 {d1['adapted_mean'][f'K={k}']:.3f}" for k in KS_OVERLAP) + ";",
         f"- 逐概念 Spearman 配对差 (adapted−raw, 5 seeds 均值): 中位 "
         f"{d1['paired_spearman_adapted_minus_raw']['median']:+.4f}, "
         f"升 {d1['paired_spearman_adapted_minus_raw']['n_up']} / "
         f"降 {d1['paired_spearman_adapted_minus_raw']['n_down']}。",
         "- 判读注意: 适配会改变类均值激活的分布, D1 的配对差描述'语义对应结构的变化', "
         "不单独构成'语义保持/丢失'的结论 —— 结合 D2/D3 的行为证据共同解读。", "",
         "## D2 概念干预 (K∈{1,5,10,20}; 50 随机对照; 逐头独立梯度重要性)", "",
         "| 头 | 条件 | K | 干预前 | 重要概念干预后 | 随机对照 (均值±std) | 超额 |",
         "|---|---|---|---:|---:|---:|---:|"]
    for seed in SEEDS:
        for hname, hd in (("base", None), ("free", None), ("x3_alone", None), ("x3_free", None)):
            for cond in heads[hname]["conds"]:
                for kk in K_LIST:
                    e = d2[seed][hname][cond][f"K{kk}"]
                    L.append(f"| {hname} (s{seed}) | {cond} | {kk} | {e['acc_before']:.2f} | "
                             f"{e['acc_targeted']:.2f} | {e['acc_random_mean']:.2f}±"
                             f"{e['acc_random_std']:.2f} | "
                             f"{e['acc_targeted'] - e['acc_random_mean']:+.2f} |")
    L += ["", "## D3 分支互补四类样本比例 (5 seeds)", "", "| 比例 | 均值 |", "|---|---:|"]
    for k in next(iter(d3_counts.values())):
        L.append(f"| {k} | {statistics.mean(d3_counts[s][k] for s in SEEDS):.4f} |")
    L += ["", "案例候选: case_studies/candidates_seed1.json (四类各 ≤20 条)。", ""]
    with open(os.path.join(OUT_DIR, "summary.md"), "x", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[D] 完成 -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
