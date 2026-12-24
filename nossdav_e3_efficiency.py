"""E3: 端到端推理效率基准 (内存精简版, 8GB 卡适配; v2, 2026-12-24)。

与 v1 的差异 (v1 在 8GB 卡上 12 个会话并存导致显存耗尽、2h 未完成, 已废弃):
  - 会话按 run_config 的 model_key 分组 (每数据集 6 组), 逐组构建、测完立即释放,
    峰值 = 1 会话 + 计时用冻结 CLIP ≈ 3-4 GB;
  - 预热 10 / 测量 30 (ms 级算子足够; p95 由 30 样本估计, 在 json 里注明 n);
  - A/C/D 用第一组的会话 (CE-Only 所在组), E 为纯 CPU;
  - stdout 直出 (不经缓冲管道), 每步 flush。

分层 (protocol.md §4/E3):
  A 冻结 CLIP ViT-L/14 编码 (batch 1/8/32/64); B 概念层+头 (逐方法实测);
  C = A+B 完整 GPU 前向; D 单图端到端 (解码+预处理 CPU 实测 -> H2D -> C);
  E JPEG 编码/解码 (CPU, 逐质量档, 供 E5)。
各方法推理图一致的证据 = 分类头参数形状逐位一致 + 逐方法 B 实测差异 ≈ 0。
禁止把测量噪声解释为某方法"推理加速"。

输出: experiment_results/NOSSDAV2027/E3_efficiency/{e3_efficiency.json, e3_summary.md}
      experiment_results/NOSSDAV2027/environment.json

用法: python nossdav_e3_efficiency.py [--batches 1 8 32 64] [--warmup 10] [--iters 30]
"""
import argparse
import gc
import io
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from nossdav_build_conditions import gpu_exclusive_or_die  # noqa: E402
from nossdav_common import (CACHE_DIR, CLIP_PATH, DATASETS, JPEG_QUALITIES,  # noqa: E402
                            METHOD_ORDER, OUT_DIR, jpeg_roundtrip, load_split_list,
                            resolve_heads, sha256_file)
from run_status import git_info  # noqa: E402

OUT = os.path.join(OUT_DIR, "E3_efficiency")


def log(msg):
    print(msg, flush=True)


def cuda_time_ms(fn, warmup, iters):
    """CUDA Event 计时, 末尾同步一次; 返回每次迭代的毫秒数组。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    return [starts[i].elapsed_time(ends[i]) for i in range(iters)]


def sync_time_ms(fn, warmup, iters):
    """逐次同步计时 (用于跨方法交错的 B; WDDM 下同步慢, 故只用少量迭代)。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def stats(ms):
    a = np.asarray(ms, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max()),
            "n": len(ms)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="*", default=[1, 8, 32, 64])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--n_jpeg_imgs", type=int, default=150)
    ap.add_argument("--allow_shared_gpu", action="store_true")
    a = ap.parse_args()
    gpu_exclusive_or_die(a.allow_shared_gpu)
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda")
    t_start = time.time()

    import clip  # noqa: PLC0415
    from eval_heads_targets import HeadEvaluator, model_key  # noqa: PLC0415
    from main_cached import FeatureDataset  # noqa: PLC0415

    log(f"[e3] start git={git_info()['commit'][:8]} warmup={a.warmup} iters={a.iters}")
    clip_model, preprocess = clip.load(CLIP_PATH, device=device)
    clip_model.eval()

    result = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
              "clip_sha16": sha256_file(CLIP_PATH)[:16], "batches": a.batches,
              "warmup": a.warmup, "iters": a.iters, "timing_note": "B 逐次同步 (交错), A/C 事件计时; n=iters",
              "datasets": {}}

    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=15).stdout.strip().splitlines()[0]
    except Exception:
        driver = "unknown"
    env = {"python": sys.version.split()[0], "torch": torch.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "gpu": torch.cuda.get_device_name(0),
           "gpu_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20),
           "driver": driver, "clip_sha16": result["clip_sha16"], "git": git_info()}
    result["environment"] = env
    with open(os.path.join(OUT_DIR, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(env, f, ensure_ascii=False, indent=1)

    for ds in DATASETS:
        log(f"[e3 {ds}] === 开始 ===")
        heads_map = resolve_heads(ds)
        heads = {m: torch.load(os.path.join("logs", "heads", f"{heads_map[m]['runs'][0]}.pt"),
                               map_location="cpu", weights_only=False) for m in METHOD_ORDER}
        # 结构一致性 (CPU 即可断言): 分类头形状逐方法一致
        shapes = {m: [list(p.shape) for p in heads[m]["classifier"].values()] for m in METHOD_ORDER}
        assert all(shapes[m] == shapes["CE-Only"] for m in METHOD_ORDER), "各方法分类头结构不一致"
        n_params = int(sum(v.numel() for v in heads["CE-Only"]["classifier"].values()))
        d_res = {"classifier_shapes": shapes, "head_params": n_params,
                 "head_file_bytes": {m: os.path.getsize(os.path.join("logs", "heads",
                                f"{heads_map[m]['runs'][0]}.pt")) for m in METHOD_ORDER},
                 "concept_matrix_bytes_fp32": 0}
        # 按 model_key 分组 (run_config 重建协议); 组间释放会话
        groups = {}
        for m in METHOD_ORDER:
            groups.setdefault(model_key(heads[m]["run_config"]), []).append(m)
        log(f"[e3 {ds}] {len(METHOD_ORDER)} 方法 -> {len(groups)} 个会话组")

        feats_all = FeatureDataset(os.path.join(CACHE_DIR, ds, "target_test_clean.pt"))
        paths, _labels = load_split_list(ds, "target_test")
        imgs64 = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[:64]])

        b_stats, a_stats, c_stats, mem = {}, {}, {}, {}
        ce_session = None
        for gi, (key, gmethods) in enumerate(groups.items()):
            ev = HeadEvaluator()
            s = ev.session(heads[gmethods[0]]["run_config"])
            s.model.eval()
            if gi == 0:
                ce_session = s
                d_res["concept_matrix_bytes_fp32"] = int(
                    s.model.concept_embeddings.shape[0] * s.model.concept_embeddings.shape[1] * 4)
            # B: 组内方法交错轮转 (换头即可, 无需重建会话)
            for bs in a.batches:
                fb = feats_all.feats[:bs].to(device)
                for m in gmethods:
                    s.model.classifier.load_state_dict(heads[m]["classifier"], strict=True)
                    for _ in range(a.warmup):
                        s.model(fb)
                per = {m: [] for m in gmethods}
                for i in range(a.iters):
                    m = gmethods[i % len(gmethods)]
                    s.model.classifier.load_state_dict(heads[m]["classifier"], strict=True)
                    per[m].extend(sync_time_ms(lambda m=m: s.model(fb), 0, 1))
                for m in gmethods:
                    b_stats.setdefault(str(bs), {}).setdefault(m, []).extend(per[m])
                del fb
            log(f"[e3 {ds}] B done group {gi}: {gmethods}")
            # 第一组: A / C / D
            if gi == 0:
                for bs in a.batches:
                    xb = imgs64[:bs].to(device)

                    def run_a():
                        return clip_model.encode_image(xb)

                    def run_c():
                        return s.model(clip_model.encode_image(xb))

                    torch.cuda.reset_peak_memory_stats()
                    a_stats[str(bs)] = stats(cuda_time_ms(run_a, a.warmup, a.iters))
                    a_stats[str(bs)]["throughput_imgs"] = bs / (a_stats[str(bs)]["mean"] / 1000.0)
                    mem["A"] = torch.cuda.max_memory_allocated() / 2**20
                    c_stats[str(bs)] = stats(cuda_time_ms(run_c, a.warmup, a.iters))
                    c_stats[str(bs)]["throughput_imgs"] = bs / (c_stats[str(bs)]["mean"] / 1000.0)
                    mem["C"] = max(mem.get("C", 0), torch.cuda.max_memory_allocated() / 2**20)
                    del xb
                    log(f"[e3 {ds}] A/C batch={bs}: {a_stats[str(bs)]['mean']:.2f} / "
                        f"{c_stats[str(bs)]['mean']:.2f} ms")
                drift = stats(cuda_time_ms(lambda: clip_model.encode_image(imgs64[:64].to(device)),
                                           a.warmup, a.iters))
                # D: 单图端到端
                cpu_ms, gpu_ms_v = [], []
                with torch.inference_mode():
                    for p in paths[:100]:
                        t0 = time.perf_counter()
                        x = preprocess(Image.open(p).convert("RGB"))
                        cpu_ms.append((time.perf_counter() - t0) * 1000.0)
                        xt = x.unsqueeze(0).to(device)
                        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        st.record()
                        s.model(clip_model.encode_image(xt))
                        en.record()
                        torch.cuda.synchronize()
                        gpu_ms_v.append(st.elapsed_time(en))
                d_res["D_single_image"] = {
                    "decode_preprocess_cpu_ms": stats(cpu_ms), "gpu_infer_ms_b1": stats(gpu_ms_v),
                    "e2e_total_ms_mean": float(np.mean(cpu_ms) + np.mean(gpu_ms_v))}
                log(f"[e3 {ds}] D done: e2e ≈ {d_res['D_single_image']['e2e_total_ms_mean']:.1f} ms")
            del ev, s
            gc.collect()
            torch.cuda.empty_cache()
        b_stats = {bs: {m: stats(v) for m, v in mv.items()} for bs, mv in b_stats.items()}
        spread = {bs: max(b_stats[bs][m]["mean"] for m in METHOD_ORDER)
                  / max(1e-9, min(b_stats[bs][m]["mean"] for m in METHOD_ORDER)) for bs in b_stats}
        for bs, sp in spread.items():
            log(f"[e3 {ds}] B batch={bs} 跨方法均值最大/最小比 {sp:.4f} (期望≈1)")
        d_res.update({"B_head_per_method": b_stats, "B_cross_method_spread": spread,
                      "A_clip": a_stats, "C_full_gpu": c_stats, "peak_mem_mb": mem,
                      "A_clip_drift_b64": stats(cuda_time_ms(
                          lambda: clip_model.encode_image(imgs64[:64].to(device)), a.warmup, a.iters))})
        del imgs64
        torch.cuda.empty_cache()

        # E: JPEG 编码/解码 (纯 CPU)
        sample = paths[:a.n_jpeg_imgs]
        pil_cache = [Image.open(p).convert("RGB") for p in sample]
        enc_ms, dec_ms = {}, {}
        for q in JPEG_QUALITIES:
            t0 = time.perf_counter()
            blobs = [jpeg_roundtrip(img, q)[0] for img in pil_cache]
            enc = (time.perf_counter() - t0) * 1000.0 / len(sample)
            t0 = time.perf_counter()
            for b in blobs:
                Image.open(io.BytesIO(b)).convert("RGB")
            dec_ms[f"q{q}"] = (time.perf_counter() - t0) * 1000.0 / len(sample)
            enc_ms[f"q{q}"] = enc
        t0 = time.perf_counter()
        for p in sample:
            Image.open(p).convert("RGB")
        dec_ms["clean"] = (time.perf_counter() - t0) * 1000.0 / len(sample)
        d_res["E_jpeg_cpu_ms_per_image"] = {"encode": enc_ms, "decode": dec_ms}
        d_res["decode_preprocess_ms_per_image"] = d_res["D_single_image"]["decode_preprocess_cpu_ms"]["mean"]
        d_res["inference_ms_per_image_b1"] = d_res["D_single_image"]["gpu_infer_ms_b1"]["mean"]
        d_res["jpeg_encode_ms_per_image"] = enc_ms
        result["datasets"][ds] = d_res
        log(f"[e3 {ds}] === 完成 ({time.time() - t_start:.0f}s 累计) ===")

    with open(os.path.join(OUT, "e3_efficiency.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, allow_nan=False)

    L = ["# E3 端到端推理效率 (RTX 4060 8GB; A/C CUDA Event, B 逐次同步交错; "
         f"预热 {a.warmup} + 测量 {a.iters})", "",
         f"环境: torch {env['torch']} / CUDA {env['cuda']} / driver {env['driver']} / python {env['python']}", "",
         "## 冻结 CLIP 编码 (A) 与完整 GPU 前向 (C=A+B)", "",
         "| ds | metric | " + " | ".join(str(b) for b in a.batches) + " |",
         "|---|---|" + "---|" * len(a.batches) + "|"]
    for ds in DATASETS:
        d = result["datasets"][ds]
        for name, tbl in (("A CLIP encode ms", d["A_clip"]), ("C full GPU ms", d["C_full_gpu"])):
            L.append(f"| {ds} | {name} | " + " | ".join(f"{tbl[str(b)]['mean']:.2f}" for b in a.batches) + " |")
        L.append(f"| {ds} | C throughput img/s | " + " | ".join(
            f"{d['C_full_gpu'][str(b)]['throughput_imgs']:.0f}" for b in a.batches) + " |")
    L += ["", "## 概念层+头 (B) 逐方法 @ batch=1 (ms; 各方法推理图一致, 差异=噪声)", "",
          "| Method | mean | median | p95 |", "|---|---|---|---|"]
    for m in METHOD_ORDER:
        st = result["datasets"]["PACS"]["B_head_per_method"]["1"][m]
        L.append(f"| {m} | {st['mean']:.4f} | {st['median']:.4f} | {st['p95']:.4f} |")
    L += ["", "## 单图端到端 (D) 与 JPEG 编解码 (E, CPU)", "",
          "| ds | 解码+预处理 ms | GPU 推理 ms(b1) | 端到端 ms |", "|---|---|---|---|"]
    for ds in DATASETS:
        d = result["datasets"][ds]["D_single_image"]
        L.append(f"| {ds} | {d['decode_preprocess_cpu_ms']['mean']:.2f} | {d['gpu_infer_ms_b1']['mean']:.2f} "
                 f"| {d['e2e_total_ms_mean']:.2f} |")
    L += ["", "| ds | 层 | " + " | ".join(f"q{q}" for q in JPEG_QUALITIES) + " |",
          "|---|---|" + "---|" * len(JPEG_QUALITIES) + "|"]
    for ds in DATASETS:
        e = result["datasets"][ds]["E_jpeg_cpu_ms_per_image"]
        L.append(f"| {ds} | encode ms | " + " | ".join(f"{e['encode'][f'q{q}']:.2f}" for q in JPEG_QUALITIES) + " |")
        L.append(f"| {ds} | decode ms | " + " | ".join(f"{e['decode'][f'q{q}']:.2f}" for q in JPEG_QUALITIES) + " |")
    L += ["", f"模型大小: 头文件 (PACS {result['datasets']['PACS']['head_file_bytes']['DuPo']} B / "
          f"CUB {result['datasets']['CUB']['head_file_bytes']['DuPo']} B) + 概念矩阵 "
          f"(fp32 {result['datasets']['CUB']['concept_matrix_bytes_fp32']:,} B @CUB) "
          f"+ 共享冻结 CLIP ViT-L/14 (~890 MB)。可训练参数 = 分类头 {result['datasets']['PACS']['head_params']:,} (PACS) / "
          f"{result['datasets']['CUB']['head_params']:,} (CUB)。"]
    with open(os.path.join(OUT, "e3_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log(f"[saved] {OUT} (总耗时 {time.time() - t_start:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
