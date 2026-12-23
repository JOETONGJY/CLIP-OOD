# -*- coding: utf-8 -*-
"""第三章 · 计算开销对比 (补充实验计划 §5 P2)。零训练正式 run: 会话只构建、不 run(), 不写任何结果 json / 分类头。

在 CUB、PACS 上测 CE-Only、DDO、DDO-L2、DuPo-V、DuPo:
  预计算    LD 臂 (DuPo-V / DuPo) 开训前的一次性构造: Σ_lang、Σ_vis、椭球生成元、标定读取
            (会话已建好、特征缓存已在内存时计时); 非 LD 臂没有这一步, 记 0。重复 R 次取均值
  单轮训练  一个完整 epoch 的 _train_epoch 墙钟时间; 先跑 1 个预热 epoch, 再重复 R 次
  显存      单轮训练期间 torch.cuda.max_memory_allocated / max_memory_reserved 的峰值
  参数量    可训练参数 (分类头) 与模型总参数; LD 臂的生成元是不参与梯度的常量张量, 单列元素数
  推理延迟  源域测试集一次前向的每图毫秒数 (批大小 = 协议批大小, 以及批大小 = 1); 预热 1 次后重复 3 次
            只含概念投影与分类头 —— 冻结的 CLIP 编码对所有方法相同, 未计入
配置 = 各方法在论文口径 (R_joint 源域选参) 下选中的强度, 开跑前逐项核对选参文件。
所有计时在 torch.cuda.synchronize() 之后取墙钟。开跑前检查同卡其它计算进程, 非空则拒绝启动。

用法: D:/anaconda3/envs/trl4060/python.exe -X utf8 bench_ch3_overhead.py [--repeats R] [--smoke]
产物: experiment_results/Ch3-Supplement/overhead_benchmark.{json,md}
"""
import argparse
import gc
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from run_status import git_info  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
CLIP = os.path.join(ROOT, "clip_weights", "ViT-L-14.pt")
OUT_DIR = os.path.join(ROOT, "experiment_results", "Ch3-Supplement")
DSS = ["CUB", "PACS"]
SEED = 1
MiB = 2 ** 20
EVAL_REPEATS = 3

# 各方法在论文口径下的 run 基名 (取 seed 1 的 run_config 作模板)
TEMPLATE = {
    "CE-Only": {"CUB": "CUB_p1_dose_a0", "PACS": "PACS_p4_dose_a0"},
    "DDO": {"CUB": "CUB_p1_dose_a2", "PACS": "PACS_p4_dose_a1"},
    "DDO-L2": {"CUB": "CUB_s1b_orig_l2_a2", "PACS": "PACS_p4_l2_a1"},
    "DuPo-V": {"CUB": "CUB_viscov_isda_x4", "PACS": "PACS_viscov_isda_x1"},
    "DuPo": {"CUB": "CUB_hybrid_isda_x4", "PACS": "PACS_hybrid_isda_x2"},
}
# 补充行: 另一种 L2 实现 (CUB 的论文值来自显式实现, 跨数据集 P4-L2 用闭式实现)
EXTRA = {("CUB", "DDO-L2 (闭式)"): ("CUB_s1b_orig_l2_a2", True),
         ("PACS", "DDO-L2 (显式)"): ("PACS_p4_l2_a1", False)}
METHOD_ORDER = ["CE-Only", "DDO", "DDO-L2", "DuPo-V", "DuPo"]


def jload(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return json.load(f)


def tag_of(k):
    f = float(k)
    return str(int(f)) if f == int(f) else str(k).replace(".", "p")


def selected_strength(ds, method):
    """论文口径 (R_joint 源域选参) 下该方法的选中强度标签 (与 build_ch3_supplement.py 同源)。"""
    if method == "DDO":
        if ds == "CUB":
            return tag_of(jload("experiment_results/Stage1C-Training/s12_source_selection.json")["selection"]["ddo"]["R_joint"])
        return tag_of(jload(f"experiment_results/P4-CrossDataset/{ds}_source_selection.json")["selection"]["ddo"]["R_joint"])
    if method == "DuPo-V":
        return tag_of(jload(f"experiment_results/VisCov-ISDA/source_selection_{ds}.json")["selection"]["R_joint"])
    if method == "DuPo":
        return tag_of(jload(f"experiment_results/Hybrid-ISDA/source_selection_{ds}.json")["selection"]["R_joint"])
    if method == "DDO-L2":
        if ds == "CUB":
            cur = jload("experiment_results/Stage1B-L2/stage1b_source.json")["curves"]
            sv = {m: (cur["orig_l2"][m] + cur["orig_l2_clean"][m]) / 2 for m in cur["orig_l2"]}
            return tag_of(max(sv, key=sv.get))
        return tag_of(jload(f"experiment_results/P4-L2/p4_l2_{ds}_source_selection.json")["selection"]["R_joint"])
    return None


def check_templates():
    """模板 run 的强度标签必须等于选参文件里的 R_joint 选中强度, 否则计时的不是论文口径的配置。"""
    for method in METHOD_ORDER:
        for ds in DSS:
            base = TEMPLATE[method][ds]
            k = selected_strength(ds, method)
            if method == "CE-Only":
                assert base.endswith("_dose_a0"), base
                continue
            pre = "a" if method.startswith("DDO") else "x"
            assert base.endswith("_" + pre + k), f"{method}/{ds}: 模板 {base} 与选中强度 {k} 不符"


def gpu_context(allow_shared):
    def q(fields, kind):
        r = subprocess.run(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader"],
                           capture_output=True, text=True)
        return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]

    def is_own(ln):
        return ln.split(",")[0].strip() == str(os.getpid())

    gpu = q("name,memory.total,driver_version,utilization.gpu,memory.used", "gpu")
    listed = [ln for ln in q("pid,process_name,used_memory", "compute-apps") if not is_own(ln)]
    # Windows(WDDM) 下 nvidia-smi 会把桌面程序也列进 compute-apps (显存显示 [N/A]); 只把其它 python 进程当作计时干扰源
    apps = [ln for ln in listed if "python" in ln.lower()]
    ctx = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version(), "other_python_compute_apps": apps,
           "other_listed_apps_n": len(listed) - len(apps),
           "python": sys.version.split()[0], "numpy": np.__version__}
    if apps and not allow_shared:
        print("拒绝启动: 同卡有其它 python 计算进程, 计时会被干扰 ——\n  " + "\n  ".join(apps)
              + "\n(确要继续加 --allow_shared_gpu, 结果会被标记为 shared_gpu=True)")
        return None
    ctx["shared_gpu"] = bool(apps)
    return ctx


def make_args(ds, base, closed, run_tag):
    """当前默认参数 + 模板 run 落盘的 run_config (旧 run 没有的新参数取默认值), 再关掉一切落盘。"""
    sys.argv = [sys.argv[0], "--dataset", ds, "--CLIP_type", CLIP]     # 与训练命令行同一 CLIP 身份 (文本侧缓存键)
    from args import get_args
    args = get_args()
    for k, v in jload(f"logs/results/{base}_seed1.json")["run_config"].items():
        setattr(args, k, v)
    args.dataset = ds
    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.target_eval, args.save_model, args.save_head, args.wandb = "none", False, False, False
    args.overwrite_run, args.grad_diag, args.no_legacy_ckpt = False, False, True
    args.epochs, args.seed, args.run_tag = 100, SEED, run_tag
    if closed is not None:
        args.ddo_l2_closed = bool(closed)
    return args


def seed_all():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)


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


@torch.no_grad()
def first_batch_logits(sess):
    sess.model.eval()
    feats = sess.source_test_loader.dataset.feats[:256].to(sess.device)
    out = sess.model(feats)[1].detach().cpu().clone()
    return out


@torch.no_grad()
def infer_logits(sess, feats):
    """推理路径: 镜像 clip_cbm_orth.forward 的分类分支 (归一化 → 概念投影 → 分类头)。
    不走 _evaluate / 完整 forward —— 它们每步都会计算 DDO 方向响应矩阵等训练诊断量 (仅 L2 闭式臂跳过)。"""
    m = sess.model
    f = m.clip_model.encode_image(feats).float()          # 缓存管线: 恒等编码器
    f = f / f.norm(dim=-1, keepdim=True)
    return m.classifier(f @ m.concept_embeddings.T)


def inference_latency(sess, loader, reps):
    """源域测试集一遍推理 (只含概念投影与分类头) 的耗时; 不保留任何精度数字 (分类头未训练)。"""
    n = len(loader.dataset)

    def one_pass():
        for batch in loader:
            infer_logits(sess, batch[0].to(sess.device))

    timed(one_pass)                                                    # 预热
    ts = [timed(one_pass)[0] for _ in range(reps)]
    m, s = mean_std(ts)
    return {"n_images": n, "batch_size": loader.batch_size, "seconds": ts,
            "seconds_mean": m, "seconds_std": s, "ms_per_image": m / n * 1000.0,
            "path": "normalize → concept projection → classifier"}


def measure(ds, method, base, closed, R):
    from main_cached import CachedTrainingSession
    args = make_args(ds, base, closed, f"bench_{method.replace(' ', '_').replace('(', '').replace(')', '')}")
    seed_all()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    build_s, sess = timed(lambda: CachedTrainingSession(args))
    init_logits = first_batch_logits(sess)
    fb = sess.source_test_loader.dataset.feats[:256].to(sess.device)
    with torch.no_grad():
        # 计时用的推理路径必须就是模型的分类输出 (逐位相同), 否则测的不是推理
        clean_equal = bool(torch.equal(infer_logits(sess, fb), sess.model(fb)[1]))
    assert clean_equal, "infer_logits 与模型分类输出不一致"

    pre = [timed(lambda: sess._init_ld_dro())[0] for _ in range(R)]     # 非 LD 臂立即返回 → ≈0
    steps = len(sess.train_loader)
    row = {"method": method, "template_run": f"{base}_seed1", "n_train": int(len(sess.train_loader.dataset)),
           "steps_per_epoch": int(steps), "batch_size": int(args.batch_size),
           "config": {k: getattr(args, k, None) for k in
                      ("alpha", "weight_mode", "lambda_kl", "lambda_graph", "ddo_dirs", "ddo_norm",
                       "ddo_l2_closed", "ld_mode", "ld_ell", "ld_lam", "ld_eta", "train_subset_cache",
                       "grad_diag")},
           "build_seconds": build_s,
           "precompute_seconds": pre, "precompute_seconds_mean": statistics.mean(pre),
           "n_trainable_params": int(sum(p.numel() for p in sess.model.parameters() if p.requires_grad)),
           # 缓存管线里 CLIP 被换成无参编码器、概念嵌入是普通张量: 会话参数只有分类头, 不含冻结的 CLIP
           "n_session_params": int(sum(p.numel() for p in sess.model.parameters())),
           "n_model_buffers_numel": int(sum(b.numel() for b in sess.model.buffers())),
           "ld_generator_numel": int(sess.ld_L.numel()) if getattr(sess, "ld_L", None) is not None else 0,
           "clean_inference_equals_model_logits": clean_equal}
    row["constant_numel"] = row["n_model_buffers_numel"] + row["ld_generator_numel"]
    sess._ld_epoch0 = 0
    warm_s, _ = timed(lambda: sess._train_epoch(0))
    epoch_s, alloc, resv = [], [], []
    for _ in range(R):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t, _ = timed(lambda: sess._train_epoch(0))
        epoch_s.append(t)
        if torch.cuda.is_available():
            alloc.append(torch.cuda.max_memory_allocated() / MiB)
            resv.append(torch.cuda.max_memory_reserved() / MiB)
    m, s = mean_std(epoch_s)
    row.update({"warmup_epoch_seconds": warm_s, "epoch_seconds": epoch_s, "epoch_seconds_mean": m,
                "epoch_seconds_std": s, "epoch_seconds_median": statistics.median(epoch_s),
                "ms_per_step": m / steps * 1000.0, "epoch100_seconds": m * 100.0,
                "peak_alloc_MiB": alloc, "peak_alloc_MiB_mean": statistics.mean(alloc) if alloc else None,
                "peak_reserved_MiB_mean": statistics.mean(resv) if resv else None})
    row["inference_protocol_batch"] = inference_latency(sess, sess.source_test_loader, EVAL_REPEATS)
    loader1 = DataLoader(sess.source_test_loader.dataset, batch_size=1, shuffle=False, num_workers=0)
    row["inference_batch1"] = inference_latency(sess, loader1, EVAL_REPEATS)
    row["init_logits_sha256"] = hashlib.sha256(init_logits.numpy().tobytes()).hexdigest()
    del sess
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row, init_logits


def fmt_cfg(row):
    c = row["config"]
    if c["ld_mode"] == "isda":
        return f"λ={float(c['ld_lam']):.1f} ({c['ld_ell']})"
    if float(c["alpha"]) > 0:
        kind = "L2" if c["ddo_norm"] == "l2" else "L1"
        return f"α={float(c['alpha']):.3g} ({kind}{' 闭式' if c['ddo_l2_closed'] else ''})"
    return "α=0"


def build_plan(ds):
    """一个数据集上要测的全部 (方法, 模板 run, 闭式开关): 五个主行 + 该数据集的另一实现 L2 补充行。"""
    return [(m, TEMPLATE[m][ds], None) for m in METHOD_ORDER] + \
           [(m, b, c) for (d, m), (b, c) in EXTRA.items() if d == ds]


def self_test():
    """不碰 GPU 的静态自检: 模板与选参一致、计划里的每个模板都取得到、摘要能生成。"""
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD  ") + name + ("  [%s]" % detail if detail else ""))

    check_templates()
    check("五个主行的模板强度 = 选参文件的 R_joint 选中强度", True)
    plan = {ds: build_plan(ds) for ds in DSS}
    check("计划: 每个数据集 5 个主行 + 1 个 L2 补充行, 模板 run 均存在",
          all(len(p) == len(METHOD_ORDER) + 1 for p in plan.values())
          and all(os.path.exists(os.path.join(ROOT, "logs", "results", f"{b}_seed1.json")) for p in plan.values() for _, b, _ in p))
    recheck = {ds: TEMPLATE["CE-Only"][ds] for ds in DSS}                # 与 main 的复测行同一取法
    check("CE-Only 复测行的模板可取", all(v.endswith("_dose_a0") for v in recheck.values()), str(recheck))
    check("计划内 (同一数据集) 各行方法名互不相同",
          all(len({m for m, _, _ in p}) == len(p) for p in plan.values()))

    def effective_closed(base, closed):          # 闭式开关: 显式覆盖优先, 否则取模板 run 的落盘值
        return bool(closed) if closed is not None else bool(
            jload(f"logs/results/{base}_seed1.json")["run_config"].get("ddo_l2_closed", False))

    l2 = {ds: [(m, effective_closed(b, c)) for m, b, c in p if m.startswith("DDO-L2")] for ds, p in plan.items()}
    check("两条 DDO-L2 行的有效闭式开关不同 (主行 = 论文值所用实现, 补充行 = 另一种实现)",
          all(len(v) == 2 and v[0][1] != v[1][1] and v[0][0] == "DDO-L2" for v in l2.values()), str(l2))
    common = {"precompute_seconds_mean": 0.006, "epoch_seconds_mean": 0.05, "epoch_seconds_std": 0.001,
              "epoch_seconds_median": 0.05, "epoch100_seconds": 5.0, "peak_alloc_MiB_mean": 28.0, "n_trainable_params": 439,
              "inference_protocol_batch": {"ms_per_image": 0.01}, "inference_batch1": {"ms_per_image": 0.8},
              "n_train": 1069, "batch_size": 128, "steps_per_epoch": 9, "clean_inference_equals_model_logits": True}
    row = dict(common, method="DuPo",
               config={"alpha": 0.0, "weight_mode": "none", "ddo_norm": "l1", "ddo_l2_closed": False,
                       "ld_mode": "isda", "ld_ell": "hybrid", "ld_lam": 678.8, "ld_eta": 0.5},
               constant_numel=4512, ld_generator_numel=4512)
    ce = dict(common, method="CE-Only",
              config={"alpha": 0.0, "ddo_norm": "l1", "ddo_l2_closed": False, "ld_mode": "none", "ld_lam": 0.0},
              epoch_seconds_mean=0.03, constant_numel=0, ld_generator_numel=0)
    res = {"repeats": 5, "eval_repeats": 3, "environment": {"gpu": ["test gpu"]},
           "datasets": {"PACS": {"rows": [ce, row], "init_logits_identical": True, "init_logits_max_abs_diff": 0.0,
                                  "n_trainable_params_identical": True, "drift_epoch_pct": 1.5, "drift_infer_pct": -2.0}}}
    md = "\n".join(build_md(res))
    data_rows = [l for l in md.splitlines() if l.startswith("| ") and "±" in l and not l.startswith("| 方法")]
    check("摘要可生成: 两条数据行, 每行 13 个竖线分隔符 (12 列), 含增量列",
          len(data_rows) == 2 and all(l.count("|") == 13 for l in data_rows) and "+20.0" in data_rows[1])
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def build_md(res):
    L = ["# 计算开销对比 (零训练计时; 同一设备、同一会话构造顺序)", "",
         f"每个数据集内各方法依次测完; 单轮训练先预热 1 个 epoch 再重复 {res['repeats']} 次 (偶发的调度尖峰会抬高均值, 故并列中位数); "
         f"推理预热 1 次后重复 {res['eval_repeats']} 次。",
         "- 预计算: 开训前的一次性矩阵/生成元构造 (特征缓存已在内存时计时); 非 LD 臂没有这一步。",
         "- 单轮训练: 仓库现有训练实现的每轮墙钟时间。非 L2 闭式臂的前向每步都会计算 DDO 方向响应矩阵"
         "(与正则强度无关的固定开销), 因此相对倍数会摊薄方法自身的增量, 请以绝对增量 (ms/轮) 为准。",
         "- 推理: 只含概念投影与分类头 (归一化 → 概念投影 → 分类头, 已核对与模型分类输出逐位相同), "
         "不含冻结的 CLIP 编码; 各方法的推理图相同。",
         "- 常量存储: 不参与梯度的常量张量元素数 (模型 buffer + LD 臂的椭球生成元), 不是可训练参数。"
         f"设备: {'; '.join(res['environment']['gpu'])}。", ""]
    for ds, node in res["datasets"].items():
        rows = [r for r in node["rows"] if not r["method"].endswith("复测)")]
        ce = next(r for r in rows if r["method"] == "CE-Only")
        L += [f"## {ds} (训练子集 {ce['n_train']} 样本, 批大小 {ce['batch_size']}, 每轮 {ce['steps_per_epoch']} 步)", "",
              "| 方法 | 配置 (论文口径选中强度) | 预计算 (s) | 单轮训练 (s, 均值 ± 标准差, 中位数) | 相对 CE-Only | 增量 (ms/轮) | "
              "100 轮折算 (s) | 显存峰值 (MiB) | 可训练参数 | 常量存储 (元素) | 推理 ms/图 (协议批) | 推理 ms/图 (批=1) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['method']} | {fmt_cfg(r)} | {r['precompute_seconds_mean']:.3f} | "
                     f"{r['epoch_seconds_mean']:.3f} ± {r['epoch_seconds_std']:.3f} (中位数 {r['epoch_seconds_median']:.3f}) | "
                     f"×{r['epoch_seconds_mean'] / ce['epoch_seconds_mean']:.2f} | "
                     f"{1000.0 * (r['epoch_seconds_mean'] - ce['epoch_seconds_mean']):+.1f} | {r['epoch100_seconds']:.1f} | "
                     f"{r['peak_alloc_MiB_mean']:.0f} | {r['n_trainable_params']:,} | {r['constant_numel']:,} | "
                     f"{r['inference_protocol_batch']['ms_per_image']:.4f} | {r['inference_batch1']['ms_per_image']:.4f} |")
        L.append("- 初始分类头一致性: 各方法构建后的分类头在源域测试集首个批次上的输出"
                 + ("逐位相同" if node["init_logits_identical"] else f"不相同 (最大绝对差 {node['init_logits_max_abs_diff']:.3g})")
                 + "; 可训练参数量各方法" + ("相同" if node["n_trainable_params_identical"] else "不同")
                 + "; 计时用的推理路径与模型分类输出逐位相同: "
                 + ("是" if all(r["clean_inference_equals_model_logits"] for r in node["rows"]) else "否") + "。")
        if node["drift_epoch_pct"] is not None:
            L.append(f"- 计时漂移: CE-Only 在该数据集全部方法测完后复测, 单轮训练相对首次 "
                     f"{node['drift_epoch_pct']:+.1f}% (推理 {node['drift_infer_pct']:+.1f}%)。")
        L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=50, help="单轮训练与预计算的重复次数 (下限 3)")
    ap.add_argument("--smoke", action="store_true", help="只测 PACS 的 CE-Only 与 DuPo, 重复 1 次 (产物带 _smoke)")
    ap.add_argument("--selftest", action="store_true", help="不碰 GPU 的静态自检")
    ap.add_argument("--allow_shared_gpu", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return self_test()
    R = 1 if a.smoke else max(3, a.repeats)
    os.chdir(ROOT)
    ctx = gpu_context(a.allow_shared_gpu)
    if ctx is None:
        return 2
    dss = ["PACS"] if a.smoke else DSS
    res = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(), "environment": ctx,
           "repeats": R, "eval_repeats": EVAL_REPEATS,
           "note": "零训练计时 (会话只构建不 run); 本机单卡当前负载下的测量值; 推理只含概念投影与分类头 "
                   "(不含冻结的 CLIP 编码与训练诊断量); 单轮训练为仓库现有实现的墙钟时间; "
                   "配置为论文口径 R_joint 选中强度 (模板 run 见 template_run)",
           "datasets": {}}
    for ds in dss:
        plan = [(m, TEMPLATE[m][ds], None) for m in (["CE-Only", "DuPo"] if a.smoke else METHOD_ORDER)]
        if not a.smoke:
            plan += [(m, b, c) for (d, m), (b, c) in EXTRA.items() if d == ds]
        assert [m for m, _, _ in plan] == (["CE-Only", "DuPo"] if a.smoke else [m for m, _, _ in build_plan(ds)])
        rows, logits = [], {}
        for method, base, closed in plan:
            row, lg = measure(ds, method, base, closed, R)
            rows.append(row)
            logits[method] = lg
            print(f"[{ds}] {method}: 预计算 {row['precompute_seconds_mean']:.3f}s | 单轮 {row['epoch_seconds_mean']:.3f}s "
                  f"| 峰值 {row['peak_alloc_MiB_mean']:.0f} MiB | 推理 "
                  f"{row['inference_protocol_batch']['ms_per_image']:.4f} ms/图", flush=True)
        drift = {"epoch": None, "infer": None}
        if not a.smoke:
            again, lg2 = measure(ds, "CE-Only (复测)", TEMPLATE["CE-Only"][ds], None, R)
            logits["CE-Only (复测)"] = lg2
            first = next(r for r in rows if r["method"] == "CE-Only")
            drift = {"epoch": 100.0 * (again["epoch_seconds_mean"] / first["epoch_seconds_mean"] - 1.0),
                     "infer": 100.0 * (again["inference_protocol_batch"]["ms_per_image"]
                                       / first["inference_protocol_batch"]["ms_per_image"] - 1.0)}
            rows.append(again)
        ref = logits["CE-Only"]
        res["datasets"][ds] = {
            "rows": rows,
            "init_logits_identical": all(torch.equal(v, ref) for v in logits.values()),
            "init_logits_max_abs_diff": max(float((v - ref).abs().max()) for v in logits.values()),
            "n_trainable_params_identical": len({r["n_trainable_params"] for r in rows}) == 1,
            "drift_epoch_pct": drift["epoch"], "drift_infer_pct": drift["infer"]}
        print(f"[{ds}] 初始分类头输出一致: {res['datasets'][ds]['init_logits_identical']} | 漂移: {drift}", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    stem = "overhead_benchmark_smoke" if a.smoke else "overhead_benchmark"
    with open(os.path.join(OUT_DIR, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, allow_nan=False)
    with open(os.path.join(OUT_DIR, stem + ".md"), "w", encoding="utf-8") as f:
        f.write("\n".join(build_md(res)) + "\n")
    print(f"[saved] {stem}.json/.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
