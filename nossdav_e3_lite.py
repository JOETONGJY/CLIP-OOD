"""E3-lite: 为扩展数据集 (LADV/LADA) 补测 E5 所需的三项分层计时, 合并进 e3_efficiency.json。

只测 E5 依赖项 (完整 A/C 扫描见 nossdav_e3_efficiency.py):
  - JPEG 编码逐质量 (CPU, 原始分辨率)
  - 解码 + CLIP 预处理 (CPU, 单图)
  - GPU 推理 b1 (冻结 CLIP + 概念层 + 头, CUDA Event, 预热 10 测量 30)
另测联合配置编码耗时 (P2-B)。

用法: python nossdav_e3_lite.py --datasets LADV LADA
"""
import argparse
import io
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
from PIL import Image  # noqa: E402

from nossdav_common import (CLIP_PATH, DATASETS, JPEG_QUALITIES, OUT_DIR,  # noqa: E402
                            jpeg_roundtrip, load_split_list, resolve_heads, sha256_file)
from run_status import git_info  # noqa: E402

E3 = os.path.join(OUT_DIR, "E3_efficiency", "e3_efficiency.json")


def stats(ms):
    a = np.asarray(ms, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "n": len(ms)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["LADV", "LADA"],
                    choices=["LADV", "LADA"], help="仅允许 lite 数据集 (防覆盖完整基准条目)")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--allow_any_env", action="store_true")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if "trl4060" not in sys.executable and not a.allow_any_env:
        print(f"[拒绝] 非 trl4060 环境: {sys.executable}")
        return 2
    if not torch.cuda.is_available():
        print("[拒绝] 无 GPU — lite 计时必须在 CUDA 上 (防 CPU 延迟混入)")
        return 2
    from nossdav_build_conditions import gpu_exclusive_or_die  # noqa: PLC0415
    gpu_exclusive_or_die(False)

    import clip  # noqa: PLC0415
    from eval_heads_targets import HeadEvaluator  # noqa: PLC0415

    clip_model, preprocess = clip.load(CLIP_PATH, device="cuda")
    clip_model.eval()
    d = json.load(open(E3, encoding="utf-8"))

    for ds in a.datasets:
        hm = resolve_heads(ds)
        head = torch.load(os.path.join("logs", "heads", f"{hm['DuPo']['runs'][0]}.pt"),
                          map_location="cpu", weights_only=False)
        ev = HeadEvaluator()
        s = ev.session(head["run_config"])
        s.model.eval()
        paths, _ = load_split_list(ds, "target_test")

        # GPU 推理 b1 (CUDA Event)
        gpu_ms = []
        with torch.inference_mode():
            for _ in range(a.warmup):
                x0 = preprocess(Image.open(paths[0]).convert("RGB")).unsqueeze(0).to("cuda")
                s.model(clip_model.encode_image(x0))
            torch.cuda.synchronize()
            for p in paths[:100]:
                xt = preprocess(Image.open(p).convert("RGB")).unsqueeze(0).to("cuda")
                st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                st.record()
                s.model(clip_model.encode_image(xt))
                en.record()
                torch.cuda.synchronize()
                gpu_ms.append(st.elapsed_time(en))

        # 解码 + 预处理 (CPU)
        cpu_ms = []
        for p in paths[:100]:
            t0 = time.perf_counter()
            preprocess(Image.open(p).convert("RGB"))
            cpu_ms.append((time.perf_counter() - t0) * 1000.0)

        # JPEG 编码逐质量 (CPU); 源图预解码在计时窗口外 (与完整基准同口径, 审查 major 修正)
        sample = paths[:120]
        pil_cache = [Image.open(p).convert("RGB") for p in sample]
        enc_ms = {}
        for q in JPEG_QUALITIES:
            t0 = time.perf_counter()
            for img in pil_cache:
                jpeg_roundtrip(img, q)
            enc_ms[f"q{q}"] = (time.perf_counter() - t0) * 1000.0 / len(sample)

        entry = {"inference_ms_per_image_b1": float(np.median(gpu_ms)),
                 "inference_ms_per_image_b1_mean": float(np.mean(gpu_ms)),
                 "decode_preprocess_ms_per_image": float(np.mean(cpu_ms)),
                 "jpeg_encode_ms_per_image": enc_ms,
                 "encode_note": "t_enc 含 jpeg_roundtrip 内部的一次解码 (完整基准同口径, 幅度 ~0.1-0.3ms)",
                 "D_single_image": {
                     "decode_preprocess_cpu_ms": stats(cpu_ms),
                     "gpu_infer_ms_b1": stats(gpu_ms),
                     "e2e_total_ms_mean": float(np.mean(cpu_ms) + np.median(gpu_ms)),
                     "note": "E3-lite (E5 依赖项); infer 用 median (右偏分布审查修正)"},
                 "lite": True, "warmup": a.warmup, "n_infer": len(gpu_ms),
                 "git": git_info()}
        if ds in d["datasets"] and not d["datasets"][ds].get("lite"):
            print(f"[拒绝] {ds} 已有完整基准条目 — lite 不允许覆盖 (审查 major 修正)")
            return 1
        d["datasets"][ds] = entry
        lite = d.setdefault("lite_datasets", [])
        if ds not in lite:
            lite.append(ds)
        print(f"[e3-lite {ds}] gpu b1 median {np.median(gpu_ms):.2f} ms | cpu {np.mean(cpu_ms):.2f} ms "
              f"| e2e {np.mean(cpu_ms) + np.median(gpu_ms):.2f} ms", flush=True)
        del ev, s
        torch.cuda.empty_cache()

    tmp = E3 + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, E3)
    print("[saved]", E3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
