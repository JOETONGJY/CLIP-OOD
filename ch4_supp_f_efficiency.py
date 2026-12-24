# -*- coding: utf-8 -*-
"""Ch4-Supplement Task F: 参数量与计算成本分析 (P1; CUB + OfficeHome; 零训练计时)。

对照方法与数据来源:
  Base (I0, DDO α=1)     新测: 训练单轮 (零训练会话, mirror bench_ch3_overhead 方法) + 推理
  DuPO (hybrid ISDA)     新测 (CUB; OfficeHome 无 DuPO 标定 => N/A, 不做无依据估算)
  Free (I7ddo + Adapter) 新测: 训练单轮 (含配对视图 CE, 与 r2 正式配置同参) + 推理
  X3 Alone               无训练; 统计拟合计时 + 双路推理计时 + 统计量存储
  X3 + Free              = Free 训练 + X3 拟合; 推理同 X3 Alone 但判别路经 Adapter
Accuracy 全部复用已有权威结果 (reference_summary / unified_main), 不因计时重算。

计时纪律 (mirror bench_ch3_overhead): cuda.synchronize 前后取墙钟; 预热后重复;
推理只含分类头路径 (冻结 CLIP 编码对所有方法相同, 不计入, 与 bench 口径一致);
训练计时的推理路径与模型输出逐位核对; 开跑前检查同卡其它 python 计算进程。
与已有基准的交叉核对: CUB 的 DuPo/CE-Only 行与 experiment_results/Ch3-Supplement/
overhead_benchmark.json (repeats=50) 对比 (容差 25%, 环境漂移更宽, 只作漂移提示不作硬闸)。

输出: experiment_results/Ch4-Supplement/F_efficiency/{results.json, summary.md}
运行: D:/anaconda3/envs/trl4060/python.exe ch4_supp_f_efficiency.py [--allow_shared_gpu] [--repeats R]
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join("experiment_results", "Ch4-Supplement", "F_efficiency")
DSS = ["CUB", "OfficeHome"]
REPEATS_DEFAULT = 10
EVAL_REPEATS = 3
TEMPLATE = {
    "Base": "{ds}_I0_r2_seed1",
    "Free": "{ds}_I7ddo_r2_seed1",
    "DuPO": {"CUB": None, "OfficeHome": "N/A"},          # CUB 在 main() 里解析为 hybrid x{R_joint}
}
# Accuracy 复用来源 (六集宏平均; DuPO 为五集)
ACC_REUSE = {
    "Base": ("codex_ch4_five.json I0_base", 76.07, "六数据集宏平均"),
    "DuPO": ("Ch3-Supplement/unified_main.md DuPo 行", 76.74, "五数据集平均 (OfficeHome 无)"),
    "Free": ("reference_summary.json free", 78.64, "六数据集宏平均"),
    "X3 Alone": ("reference_summary.json paired_alone", 81.47, "确定性解"),
    "X3 + Free": ("reference_summary.json paired_free", 82.33, "六数据集宏平均"),
}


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
        print("拒绝启动: 同卡有其它 python 计算进程, 计时会被干扰 ——\n  " + "\n  ".join(apps)
              + "\n(确要继续加 --allow_shared_gpu)")
        return None
    return {"other_python_compute_apps": apps, "gpu": q("name,memory.total", "gpu")}


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - t0, r


def mean_std(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def make_args(ds, template_run, run_tag):
    """模板 run 的 run_config + 关闭一切落盘 (mirror bench_ch3_overhead.make_args)。"""
    sys.argv = [sys.argv[0], "--dataset", ds,
                "--CLIP_type", os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt"))]
    from args import get_args
    args = get_args()
    with open(f"logs/results/{template_run}.json", encoding="utf-8") as f:
        rc = json.load(f)["run_config"]
    for k, v in rc.items():
        setattr(args, k, v)
    args.dataset = ds
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.target_eval, args.save_model, args.save_head, args.wandb = "none", False, False, False
    args.overwrite_run, args.grad_diag, args.no_legacy_ckpt = False, False, True
    args.epochs, args.seed, args.run_tag = 100, 1, run_tag
    return args, rc


@torch.no_grad()
def infer_logits(sess, feats, adapter_path=False):
    """推理路径 mirror: Base/Free = 单路 (概念投影 + 分类头); 经缓存管线恒等编码器。"""
    m = sess.model
    f = m.clip_model.encode_image(feats).float()
    f = f / f.norm(dim=-1, keepdim=True)
    if adapter_path:                       # Free/I7ddo: Adapter 在投影前
        f, _ = m.adapter(f)
    return m.classifier(f @ m.concept_embeddings.T)


@torch.no_grad()
def train_epoch(sess):
    return sess._train_epoch(0)


def measure_training(ds, method, template_run, R):
    from main_cached import CachedTrainingSession
    args, rc = make_args(ds, template_run, f"benchf_{method.lower()}")
    torch.manual_seed(1)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    build_s, sess = timed(lambda: CachedTrainingSession(args))
    fb = sess.source_test_loader.dataset.feats[:256].to(sess.device)
    adapter_path = (method == "Free")
    with torch.no_grad():
        clean_equal = bool(torch.equal(infer_logits(sess, fb, adapter_path),
                                       sess.model(fb)[1]))
    assert clean_equal, f"{method}/{ds}: 计时用推理路径与模型输出不一致"
    pre = [timed(lambda: sess._init_ld_dro())[0] for _ in range(3)]
    steps = len(sess.train_loader)
    row = {"method": method, "dataset": ds, "template_run": template_run,
           "n_train": int(len(sess.train_loader.dataset)), "steps_per_epoch": int(steps),
           "batch_size": int(args.batch_size), "build_seconds": build_s,
           "precompute_seconds_mean": statistics.mean(pre),
           "n_trainable_params": int(sum(p.numel() for p in sess.model.parameters()
                                         if p.requires_grad)),
           "n_session_params": int(sum(p.numel() for p in sess.model.parameters())),
           "constant_numel": int(sum(b.numel() for b in sess.model.buffers())),
           "clean_inference_equals_model_logits": True}
    timed(lambda: sess._train_epoch(0))                       # 预热
    epoch_s, alloc = [], []
    for _ in range(R):
        torch.cuda.reset_peak_memory_stats()
        t, _ = timed(lambda: sess._train_epoch(0))
        epoch_s.append(t)
        alloc.append(torch.cuda.max_memory_allocated() / 2 ** 20)
    m, s = mean_std(epoch_s)
    row.update({"epoch_seconds_mean": m, "epoch_seconds_std": s,
                "epoch_seconds_median": statistics.median(epoch_s),
                "epoch100_seconds": m * 100.0,
                "peak_alloc_MiB_mean": statistics.mean(alloc),
                "steps_note": ("配对视图训练 (含 aug CE)" if rc.get("lambda_aug_ce", 0) > 0
                               else "单视图训练")})
    ld_l = getattr(sess, "ld_L", None)
    if ld_l is not None:
        row["constant_numel"] += int(ld_l.numel())
        row["ld_generator_numel"] = int(ld_l.numel())
    del sess
    torch.cuda.empty_cache()
    return row


@torch.no_grad()
def measure_x3(ds, R):
    """X3 拟合计时 + 统计量存储 + 双路推理计时 (推理需 no_grad; fit 自带 no_grad)。"""
    """X3 Alone / X3+Free: 拟合计时 + 统计量存储 + 双路推理计时 (5 seeds 的头, seed1 计时)。"""
    from model.reference_head import ReferenceHead
    from probe_concept_metric import DEVICE, embeddings, load
    from run_ch4_candidates import projectors
    E = embeddings([ds])[ds]
    K = int(E.size(0))
    data = load(f"cache/{ds}_train_aug.pt")
    labels = data["labels"].long().to(DEVICE)
    n_cls = int(labels.max().item()) + 1
    tr, va = (torch.as_tensor(data["split"][s]).long() for s in ("train_core", "heldout_val"))
    _, project = projectors(ds, "I7ddo", 1, E)
    raw_tr = F.normalize(data["clean_feats"].float().to(DEVICE))[tr] @ E.T
    ada_tr = project(data["clean_feats"].float().to(DEVICE))[tr]
    raw_tr_views = [raw_tr] + [F.normalize(v.float().to(DEVICE))[tr] @ E.T
                               for v in data["aug_feats"].values()]
    ada_tr_views = [ada_tr] + [project(v.float().to(DEVICE))[tr]
                               for v in data["aug_feats"].values()]
    y_tr = labels[tr]

    fit_s, joint = timed(lambda: ReferenceHead.fit(raw_tr_views, ada_tr_views, y_tr,
                                                   control="paired"))
    fit_s5 = []
    for seed in (2, 3, 4, 5):
        _, p2 = projectors(ds, "I7ddo", seed, E)
        a2 = [p2(data["clean_feats"].float().to(DEVICE))[tr]] + \
            [p2(v.float().to(DEVICE))[tr] for v in data["aug_feats"].values()]
        t, _ = timed(lambda: ReferenceHead.fit(raw_tr_views, a2, labels[tr], control="paired"))
        fit_s5.append(t)
        del p2
    n_weights = 2 * n_cls * K + n_cls + K                     # 两路权重/偏置 + 角路中心

    def x3_forward(feats, with_adapter=True):
        z = F.normalize(feats.float())
        r = z @ E.T
        if with_adapter:
            c = project(feats)
        else:
            c = r                                              # X3 Alone: 判别路也读原始概念
        ang = joint.angular(F.normalize(r - joint.center, dim=-1))
        from model.concept_metric import unit_scores
        return unit_scores(ang) + unit_scores(joint.discriminant(c))

    fb = data["clean_feats"].float().to(DEVICE)[:256]
    timed(lambda: x3_forward(fb))                              # 预热 (X3+Free 路径)
    ts = [timed(lambda: x3_forward(fb))[0] for _ in range(EVAL_REPEATS)]
    timed(lambda: x3_forward(fb, with_adapter=False))          # 预热 (X3 Alone 路径)
    ts_alone = [timed(lambda: x3_forward(fb, with_adapter=False))[0]
                for _ in range(EVAL_REPEATS)]
    n_proto = len(fb)
    return {"method_group": "X3", "dataset": ds,
            "fitting_seconds_seed1": fit_s,
            "fitting_seconds_seeds2_5": fit_s5,
            "fitting_seconds_mean5": statistics.mean([fit_s] + fit_s5),
            "statistical_storage_elements": int(n_weights),
            "trainable_params_added_by_x3": 0,
            "inference_batch256_seconds": ts,
            "inference_ms_per_image": statistics.mean(ts) / n_proto * 1000.0,
            "inference_ms_per_image_alone": statistics.mean(ts_alone) / n_proto * 1000.0,
            "inference_path_note": "ms_per_image = X3+Free 部署路径 (判别路经 Adapter); "
                                   "ms_per_image_alone = X3 Alone (两路均读原始概念, 无 Adapter)",
            "n_images_timed": int(n_proto)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow_shared_gpu", action="store_true")
    ap.add_argument("--repeats", type=int, default=REPEATS_DEFAULT)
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
    for fn in ("results.json", "summary.md"):
        if os.path.exists(os.path.join(OUT_DIR, fn)):
            print(f"拒绝启动: {os.path.join(OUT_DIR, fn)} 已存在")
            return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    from torch.nn import functional as F
    from run_status import git_info
    R = max(3, a.repeats)

    # DuPO CUB 模板: hybrid x{R_joint} (源域选锁)
    with open("experiment_results/Hybrid-ISDA/source_selection_CUB.json", encoding="utf-8") as f:
        rj = json.load(f)["selection"]["R_joint"]
    dupo_tag = (f"{rj:g}" if float(rj).is_integer()
                else str(rj).replace(".", "p"))
    dupo_cub = f"CUB_hybrid_isda_x{dupo_tag}_seed1"

    rows = []
    plan = [("CUB", "Base", f"CUB_I0_r2_seed1"), ("CUB", "Free", f"CUB_I7ddo_r2_seed1"),
            ("CUB", "DuPO", dupo_cub),
            ("OfficeHome", "Base", "OfficeHome_I0_r2_seed1"),
            ("OfficeHome", "Free", "OfficeHome_I7ddo_r2_seed1"),
            ("OfficeHome", "DuPO", "N/A")]
    for ds, method, tmpl in plan:
        if tmpl == "N/A":
            rows.append({"method": method, "dataset": ds, "status": "N/A",
                         "reason": "OfficeHome 无 DuPO 标定 (stage1c_calibration_OfficeHome.json "
                                   "不存在), 不做无依据估算"})
            continue
        row = measure_training(ds, method, tmpl, R)
        rows.append(row)
        print(f"[F] {ds}/{method}: 单轮 {row['epoch_seconds_mean']:.3f}±{row['epoch_seconds_std']:.3f}s "
              f"峰值 {row['peak_alloc_MiB_mean']:.0f} MiB 可训练 {row['n_trainable_params']:,}",
              flush=True)
    x3_rows = []
    for ds in DSS:
        x3 = measure_x3(ds, R)
        x3_rows.append(x3)
        print(f"[F] {ds}/X3: 拟合 {x3['fitting_seconds_mean5']:.3f}s "
              f"推理 {x3['inference_ms_per_image']:.4f} ms/图 "
              f"统计存储 {x3['statistical_storage_elements']:,} 元素", flush=True)

    # 交叉核对: CUB DuPo 与 bench_ch3_overhead (若存在)
    crosscheck = None
    bench_p = os.path.join("experiment_results", "Ch3-Supplement", "overhead_benchmark.json")
    if os.path.exists(bench_p):
        with open(bench_p, encoding="utf-8") as f:
            bench = json.load(f)
        try:
            du = next(r for r in bench["datasets"]["CUB"]["rows"] if r["method"] == "DuPo")
            mine = next(r for r in rows if r.get("method") == "DuPO" and r.get("dataset") == "CUB")
            rel = abs(mine["epoch_seconds_mean"] / du["epoch_seconds_mean"] - 1.0)
            crosscheck = {"bench_epoch_seconds_mean": du["epoch_seconds_mean"],
                          "mine": mine["epoch_seconds_mean"], "rel_diff": rel,
                          "note": "环境漂移提示 (非硬闸)"}
        except StopIteration:
            crosscheck = {"note": "bench 无 CUB/DuPo 行"}

    with open(os.path.join(OUT_DIR, "results.json"), "x", encoding="utf8") as f:
        json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
                   "repeats": R, "eval_repeats": EVAL_REPEATS,
                   "note": "零训练计时 (会话只构建不 run); 推理只含分类头路径 (冻结 CLIP 编码 "
                           "对所有方法相同, 不计入); Accuracy 复用权威结果不重算; "
                           "DuPO OfficeHome 无标定 => N/A",
                   "accuracy_reuse": {k: {"source": v[0], "macro": v[1], "scope": v[2]}
                                      for k, v in ACC_REUSE.items()},
                   "training_rows": rows, "x3_rows": x3_rows,
                   "bench_crosscheck_cub_dupo": crosscheck}, f, indent=2)

    L = ["# Task F: 参数量与计算成本 (CUB + OfficeHome; 零训练计时; 推理只含分类头路径)", "",
         f"重复次数: 单轮训练 ×{R}, 推理 ×{EVAL_REPEATS}; Accuracy 复用权威结果 (见 results.json)。", "",
         "| 方法 | 数据集 | 可训练参数 | 统计存储 (元素) | 单轮训练 (s) | 100 轮折算 (s) | "
         "拟合 (s) | 峰值显存 (MiB) | Accuracy (复用) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    acc_of_m = {k: f"{v[1]:.2f}" for k, v in ACC_REUSE.items()}
    for r in rows:
        if r.get("status") == "N/A":
            L.append(f"| {r['method']} | {r['dataset']} | — | — | — | — | — | — | N/A ({r['reason'][:18]}…) |")
            continue
        acc = acc_of_m.get(r["method"], "—")
        stat = "—" if r["method"] != "DuPO" else f"{r['constant_numel']:,}"
        L.append(f"| {r['method']} | {r['dataset']} | {r['n_trainable_params']:,} | {stat} | "
                 f"{r['epoch_seconds_mean']:.3f}±{r['epoch_seconds_std']:.3f} | "
                 f"{r['epoch100_seconds']:.1f} | — | {r['peak_alloc_MiB_mean']:.0f} | {acc} |")
    for x in x3_rows:
        L.append(f"| X3 Alone | {x['dataset']} | 0 (复用 Free 的头) | "
                 f"{x['statistical_storage_elements']:,} | — | — | "
                 f"{x['fitting_seconds_mean5']:.3f} | — | {acc_of_m['X3 Alone']} |")
        L.append(f"| X3 + Free | {x['dataset']} | = Free | "
                 f"{x['statistical_storage_elements']:,} | = Free | = Free | "
                 f"{x['fitting_seconds_mean5']:.3f} | — | {acc_of_m['X3 + Free']} |")
    L += ["", f"- X3 推理 (批 256, 含 Adapter 两路): "
              + "; ".join(f"{x['dataset']} {x['inference_ms_per_image']:.4f} ms/图" for x in x3_rows)
              + " (冻结 CLIP 编码不计入, 与第三章 bench 口径一致)。",
          "- Base 与 Free 均为配对视图训练 (r2 协议, lambda_aug_ce=0.5), 两者单轮差值即 "
            "Adapter 前向/反向的开销 (非增强 CE 开销)。",
          "- X3 Alone 与 X3+Free 的推理分别按各自部署路径计时 (后者判别路经 Adapter)。",
          "- DuPO OfficeHome 无标定文件, 标记 N/A (不做无依据估算)。", ""]
    if crosscheck:
        L.append(f"- 与 bench_ch3_overhead (CUB DuPo, repeats=50) 交叉核对: "
                 f"{json.dumps(crosscheck, ensure_ascii=False)}。")
    with open(os.path.join(OUT_DIR, "summary.md"), "x", encoding="utf8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[F] 完成 -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
