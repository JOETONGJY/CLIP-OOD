# -*- coding: utf-8 -*-
"""Ch4-Supplement Task E: 二阶统计正则化强度敏感性 (P1; 事后分析, 不改变默认配置)。

X3 的两个正则量 (math_implementation.md §2/§3):
  角度路 λ_A = 0.01  以 m.diagonal().add_(λ_A/K) 施加 (strength)
  距离路 λ_D = 1     以 solve(M + λ_D·I/K) 施加
两路独立扫描 (单变量): multiplier ∈ {0.125, 0.25, 0.5, 1, 2, 4, 8}
  sweep_angular: λ_A = 0.01·mult, λ_D 固定 1×
  sweep_disc:    λ_D = 1·mult,   λ_A 固定 1×
1× 配置 = 正式 X3, 内置逐位断言 (与官方 ReferenceHead 融合 argmax 逐位相同, 任何失败不写产物)。
统计矩阵 (S/D) 在每个 (ds, seed) 只构建一次, 各 multiplier 只改正则项后重新求解 —— 复用 B 脚本
的逐算子复刻实现 (angular_branch / disc_branch)。

记录: 目标域均值曲线 + 六集宏平均; 默认 1× 与各倍率的差值; 每分支 cond(M) (float64);
非有限值计数; solve 异常计数 (发生即记录该格 acc=None 并继续, 不静默回退)。
输出: experiment_results/Ch4-Supplement/E_regularization/{results.json, per_seed.csv, summary.md}
运行: D:/anaconda3/envs/trl4060/python.exe ch4_supp_e_regularization.py [--allow_shared_gpu]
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

OUT_DIR = os.path.join("experiment_results", "Ch4-Supplement", "E_regularization")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA", "OfficeHome"]
SEEDS = [1, 2, 3, 4, 5]
MULTS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
LAMBDA_A = 0.01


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


def acc_of(s, y):
    if not torch.isfinite(s).all():
        raise ValueError("non-finite scores in E")
    return float((s.argmax(1) == y).double().mean() * 100)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow_shared_gpu", action="store_true")
    a = ap.parse_args()
    ROOT = os.path.dirname(os.path.abspath(__file__))
    if not os.path.exists(os.path.join(ROOT, "ch4_supp_b_statistics.py")):
        print("拒绝启动: 脚本目录异常 (需要 ch4_supp_b_statistics.py 的复刻实现)")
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
    from ch4_supp_b_statistics import angular_branch, disc_branch

    rows = []                  # {ds,seed,split,sweep,mult,acc}
    dom = {}                   # dom[(sweep, mult)][ds] = [逐 seed 目标域均值]
    conds = []                 # 条件数
    solve_fails = 0
    solve_error_reprs = []     # solve 失败明细 (审计用)
    nonfinite_count = 0
    n_1x_asserts = 0           # 1× 逐位断言实际执行次数 (期望 2 sweep × 6 ds × 5 seeds)
    fail = []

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

            joint = ReferenceHead.fit(raw_list, ada_list, y_tr, control="paired")
            mu_a, within, change, center = angular_branch(list(raw_list), y_tr, n_cls)
            if not torch.equal(center, joint.center):
                fail.append(f"{ds}/s{seed}: 角路中心与官方不一致")
            mu_d, sw_d, sc_d = disc_branch(list(ada_list), y_tr, n_cls)
            stats_a_full = (within / within.trace().clamp_min(1e-10)
                            + change / change.trace().clamp_min(1e-10))
            stats_d_full = sw_d + sc_d

            per_cfg = {}
            for sweep in ("angular", "disc"):
                for mult in MULTS:
                    try:
                        if sweep == "angular":
                            m = stats_a_full.clone()
                            m.diagonal().add_(LAMBDA_A * mult / Kc)
                            w = torch.linalg.solve(m, mu_a.T).T
                            norm2 = (w * mu_a).sum(1)
                            w_a = w / norm2.clamp_min(1e-10).sqrt()[:, None]
                            eye_d = torch.eye(Kc, device=DEVICE, dtype=stats_d_full.dtype)
                            w_d = torch.linalg.solve(stats_d_full + eye_d / Kc, mu_d.T).T
                            b_d = -0.5 * (mu_d * w_d).sum(1)
                            c_m = m
                            c_md = stats_d_full + eye_d / Kc
                        else:
                            m_a = stats_a_full.clone()
                            m_a.diagonal().add_(LAMBDA_A / Kc)
                            w_a_m = torch.linalg.solve(m_a, mu_a.T).T
                            norm2_a = (w_a_m * mu_a).sum(1)
                            w_a = w_a_m / norm2_a.clamp_min(1e-10).sqrt()[:, None]
                            md = stats_d_full + mult * torch.eye(Kc, device=DEVICE,
                                                                 dtype=stats_d_full.dtype) / Kc
                            w_d = torch.linalg.solve(md, mu_d.T).T
                            b_d = -0.5 * (mu_d * w_d).sum(1)
                            c_m, c_md = m_a, md
                        conds.append({"ds": ds, "seed": seed, "sweep": sweep, "mult": mult,
                                      "cond_angular": float(torch.linalg.cond(c_m.double())),
                                      "cond_disc": float(torch.linalg.cond(c_md.double()))})
                    except torch.linalg.LinAlgError as e:
                        # 仅奇异/求解类异常走回退计数; 其它异常 (代码缺陷/OOM) 直接上抛 (审查 P2)
                        solve_fails += 1
                        solve_error_reprs.append({"ds": ds, "seed": seed, "sweep": sweep,
                                                  "mult": mult, "error": repr(e)})
                        for key, (r, c, y) in split_scores.items():
                            rows.append({"ds": ds, "seed": seed, "split": key, "sweep": sweep,
                                         "mult": mult, "acc": None})
                        per_cfg[(sweep, mult)] = {k: None for k in split_scores}
                        print(f"[E] {ds}/s{seed}/{sweep}/{mult}: solve 失败 {e!r}", flush=True)
                        continue
                    for key, (r, c, y) in split_scores.items():
                        u_t = F.normalize(r - center)
                        ang = F.linear(u_t, w_a)
                        disc = F.linear(c, w_d, b_d)
                        fused = unit_scores(ang) + unit_scores(disc)
                        try:
                            acc = acc_of(fused, y)
                        except ValueError:
                            nonfinite_count += 1
                            acc = None
                        rows.append({"ds": ds, "seed": seed, "split": key, "sweep": sweep,
                                     "mult": mult, "acc": acc})
                        per_cfg.setdefault((sweep, mult), {})[key] = acc
                    if sweep == "angular" and mult == 1.0:
                        for key, (r, c, y) in split_scores.items():
                            off = joint(r, c)
                            u_t = F.normalize(r - center)
                            ang1 = F.linear(u_t, w_a)
                            disc1 = F.linear(c, w_d, b_d)
                            fused1 = unit_scores(ang1) + unit_scores(disc1)
                            if not torch.equal(fused1.argmax(1), off.argmax(1)):
                                fail.append(f"{ds}/s{seed}/{key}: 1× 配置与官方 argmax 不一致 (angular sweep)")
                        n_1x_asserts += 1
                    if sweep == "disc" and mult == 1.0:
                        for key, (r, c, y) in split_scores.items():
                            off = joint(r, c)
                            u_t = F.normalize(r - center)
                            ang1 = F.linear(u_t, w_a)
                            disc1 = F.linear(c, w_d, b_d)
                            fused1 = unit_scores(ang1) + unit_scores(disc1)
                            if not torch.equal(fused1.argmax(1), off.argmax(1)):
                                fail.append(f"{ds}/s{seed}/{key}: 1× 配置与官方 argmax 不一致 (disc sweep)")
                        n_1x_asserts += 1
            for sweep in ("angular", "disc"):
                for mult in MULTS:
                    vals = per_cfg.get((sweep, mult), {})
                    if all(vals.get(k) is not None for k in domain_keys):
                        dom.setdefault((sweep, mult), {}).setdefault(ds, []).append(
                            statistics.mean(vals[k] for k in domain_keys))
            print(f"[E] {ds} seed{seed}: done", flush=True)
        del head, project

    if fail:
        print(f"[E] 断言失败 ({len(fail)} 条) —— 不写产物:")
        for f_ in fail[:10]:
            print("  " + f_)
        return 1
    # 1× 断言计数硬闸: 若 1× 自身 solve 失败, 断言被跳过而 fail 为空 —— 不允许"断言全部通过"
    # 的声明在未执行时写出 (审查 P2)
    n_1x_expect = 2 * len(DSS) * len(SEEDS)
    if n_1x_asserts != n_1x_expect:
        print(f"[E] 1× 断言执行 {n_1x_asserts}/{n_1x_expect} 次 (有 1× 配置未求解) —— 不写产物")
        return 1
    # dom 覆盖硬闸: 任何 (sweep,mult) 有回退/非有限格时该 (ds,seed) 缺席, 稠密假设失效
    # (macro 静默降 seeds / zip 截断 / CSV 错位) —— 写任何产物前先断言 (审查 P1)
    for key, by_ds in dom.items():
        if set(by_ds.keys()) != set(DSS) or any(len(v) != len(SEEDS) for v in by_ds.values()):
            print(f"[E] {key}: dom 覆盖不完整 (回退发生) —— 不写产物")
            return 1

    macro = {}
    for sweep in ("angular", "disc"):
        for mult in MULTS:
            key = (sweep, mult)
            if key in dom:
                macro[key] = statistics.mean(statistics.mean(dom[key][ds]) for ds in DSS)

    paired = {}
    for sweep in ("angular", "disc"):
        base = dom.get((sweep, 1.0))
        for mult in MULTS:
            key = (sweep, mult)
            if key not in dom or base is None:
                continue
            diffs = [x - y for ds in DSS for x, y in zip(dom[(sweep, 1.0)][ds], dom[key][ds])]
            paired[f"{sweep}_{mult:g}"] = {"n_pairs": len(diffs),
                                           "n_pos": sum(d > 0 for d in diffs),
                                           "mean": statistics.mean(diffs)}

    with open(os.path.join(OUT_DIR, "results.json"), "x", encoding="utf8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
                   "note": "两路正则独立扫描 (单变量); 1× = 正式配置且逐位断言通过; "
                           "统计矩阵每 (ds,seed) 只构建一次, 各倍率仅改正则后重解",
                   "mults": MULTS, "lambda_angular_1x": LAMBDA_A, "lambda_disc_1x": 1.0,
                   "solve_fail_count": solve_fails, "solve_errors": solve_error_reprs,
                   "nonfinite_count": nonfinite_count,
                   "n_1x_asserts": n_1x_asserts,
                   "paired_direction": "1× − 倍率 (正值 = 默认 1× 更高)",
                   "rows": rows, "cond_numbers": conds,
                   "per_seed_domain_mean": {f"{s}_{m:g}": dom[(s, m)]
                                            for s in ("angular", "disc") for m in MULTS
                                            if (s, m) in dom},
                   "macro": {f"{s}_{m:g}": v for (s, m), v in macro.items()},
                   "paired_vs_1x": paired}, f, indent=2)
    with open(os.path.join(OUT_DIR, "per_seed.csv"), "x", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sweep", "mult", "ds", "seed", "target_domain_mean"])
        for (sweep, mult), by_ds in dom.items():
            for i, ds in enumerate(DSS):
                for s_i, seed in enumerate(SEEDS):
                    w.writerow([sweep, mult, ds, seed, by_ds[ds][s_i]])

    L = ["# Task E: 正则化强度敏感性 (两路独立扫描; 事后分析; 1× = 正式配置)", "",
         f"- solve 异常 {solve_fails} 次; 非有限值 {nonfinite_count} 次; 1× 逐位断言全部通过。", ""]
    for sweep, lname in (("angular", "角度路 λ_A (默认 0.01)"), ("disc", "距离路 λ_D (默认 1)")):
        L += [f"## {lname}", "",
              "| multiplier | " + " | ".join(DSS) + " | 六集宏平均 | 1× − 倍率 (30 对均值; 正 = 1× 更高) |",
              "|---|" + "---:|" * (len(DSS) + 2)]
        for mult in MULTS:
            key = (sweep, mult)
            if key not in dom:
                continue
            p = paired.get(f"{sweep}_{mult:g}")
            ptxt = "—" if p is None or mult == 1.0 else f"{p['mean']:+.2f} ({p['n_pos']} 正)"
            L.append(f"| {mult:g}× | " + " | ".join(f"{statistics.mean(dom[key][ds]):.2f}" for ds in DSS)
                     + f" | **{macro[key]:.2f}** | {ptxt} |")
        L.append("")
    L += ["## 条件数概览 (float64, 每 (sweep,mult) 在 30 个 (ds,seed) 上的最大值)", "",
          "| sweep | multiplier | 角路 max cond | 距离路 max cond |", "|---|---|---:|---:|"]
    for sweep in ("angular", "disc"):
        for mult in MULTS:
            cs = [c for c in conds if c["sweep"] == sweep and c["mult"] == mult]
            if cs:
                L.append(f"| {sweep} | {mult:g}× | "
                         f"{max(c['cond_angular'] for c in cs):.3e} | "
                         f"{max(c['cond_disc'] for c in cs):.3e} |")
    L += ["", "边界: 事后敏感性分析; 无论哪个倍率更高, 默认配置不变; 两路独立扫描未覆盖联合倍率。", ""]
    with open(os.path.join(OUT_DIR, "summary.md"), "x", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")
    print(f"\n[E] 完成 -> {OUT_DIR} (solve_fails={solve_fails}, nonfinite={nonfinite_count})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
