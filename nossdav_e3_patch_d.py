"""E3 补丁: 在干净 GPU 状态下重测 D (单图端到端), 并标注 v2 中被污染的 batch 32/64 计时。

背景: v2 里 A/C 的 batch 32/64 在 8GB 卡上受显存压力影响 (9-10 s/批, 物理不可能),
紧随其后测的 CUB D (gpu 94 ms) 也被热节流/碎片污染; batch 1/8、B、E 均干净
(PACS 的 D 亦干净)。本脚本在冷启动状态重测两个数据集的 D, 替换 json 中
D_single_image 与派生字段, 并在 json/md 加污染标注。

用法: python nossdav_e3_patch_d.py
"""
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

from nossdav_common import CACHE_DIR, CLIP_PATH, DATASETS, OUT_DIR, load_split_list, sha256_file  # noqa: E402
from run_status import git_info  # noqa: E402

OUT = os.path.join(OUT_DIR, "E3_efficiency")


def stats(ms):
    a = np.asarray(ms, dtype=float)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max()),
            "n": len(ms)}


def main():
    import clip  # noqa: PLC0415
    from eval_heads_targets import HeadEvaluator  # noqa: PLC0415
    from nossdav_build_conditions import gpu_exclusive_or_die  # noqa: PLC0415

    gpu_exclusive_or_die(False)   # 补丁的全部价值 = 干净 GPU 重测; 无独占守卫则失去意义 (审查 major)
    p = os.path.join(OUT, "e3_efficiency.json")
    d = json.load(open(p, encoding="utf-8"))
    device = torch.device("cuda")
    clip_model, preprocess = clip.load(CLIP_PATH, device=device)
    clip_model.eval()
    d.setdefault("patch_log", []).append(
        {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_info(),
         "action": "重测 D_single_image (冷启动); 标注 v2 A/C batch32/64 为显存压力污染"})

    for ds in DATASETS:
        from nossdav_common import resolve_heads  # noqa: PLC0415
        hm = resolve_heads(ds)
        head = torch.load(os.path.join("logs", "heads", f"{hm['CE-Only']['runs'][0]}.pt"),
                          map_location="cpu", weights_only=False)
        ev = HeadEvaluator()
        s = ev.session(head["run_config"])
        s.model.eval()
        paths, _ = load_split_list(ds, "target_test")
        cpu_ms, gpu_ms_v = [], []
        with torch.inference_mode():
            for _ in range(10):  # 预热
                x = preprocess(Image.open(paths[0]).convert("RGB")).unsqueeze(0).to(device)
                s.model(clip_model.encode_image(x))
            torch.cuda.synchronize()
            for pth in paths[:100]:
                t0 = time.perf_counter()
                x = preprocess(Image.open(pth).convert("RGB"))
                cpu_ms.append((time.perf_counter() - t0) * 1000.0)
                xt = x.unsqueeze(0).to(device)
                st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                st.record()
                s.model(clip_model.encode_image(xt))
                en.record()
                torch.cuda.synchronize()
                gpu_ms_v.append(st.elapsed_time(en))
        d["datasets"][ds]["D_single_image"] = {
            "decode_preprocess_cpu_ms": stats(cpu_ms), "gpu_infer_ms_b1": stats(gpu_ms_v),
            "e2e_total_ms_mean": float(np.mean(cpu_ms) + np.mean(gpu_ms_v)),
            "note": "v2 补丁: 冷启动重测 (v2 的 CUB D 紧随 batch32/64 压力段, 被污染)"}
        d["datasets"][ds]["decode_preprocess_ms_per_image"] = float(np.mean(cpu_ms))
        d["datasets"][ds]["inference_ms_per_image_b1"] = float(np.mean(gpu_ms_v))
        print(f"[patch {ds}] D: cpu {np.mean(cpu_ms):.2f} + gpu {np.mean(gpu_ms_v):.2f} = "
              f"{np.mean(cpu_ms) + np.mean(gpu_ms_v):.2f} ms", flush=True)
        del ev, s
        torch.cuda.empty_cache()

    d["contaminated"] = {
        "A_clip.32/64, C_full_gpu.32/64": "v2: 8GB 卡显存压力, 数值无效 (9-10 s/批), 结论只引用 batch 1/8",
        "PACS B spread": "PACS 头前向 ~0.2-0.3 ms, 逐次同步的噪声地板造成跨方法比 1.9x; "
                         "绝对差 ~0.15 ms 即噪声, 推理图一致性以 CUB (1.1x) 与结构断言为准"}
    for bs in ("32", "64"):
        for ds in DATASETS:
            for k in ("A_clip", "C_full_gpu"):
                if bs in d["datasets"][ds].get(k, {}):
                    d["datasets"][ds][k][bs]["contaminated"] = True

    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1, allow_nan=False)

    # 更新 summary md 的 D 表
    mp = os.path.join(OUT, "e3_summary.md")
    txt = open(mp, encoding="utf-8").read()
    lines = txt.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("| PACS | ") or line.startswith("| CUB | "):
            parts = line.split("|")
            if len(parts) == 6 and "ms" not in line.split("|")[1]:
                ds = parts[1].strip()
                dd = d["datasets"][ds]["D_single_image"]
                lines[i] = f"| {ds} | {dd['decode_preprocess_cpu_ms']['mean']:.2f} " \
                           f"| {dd['gpu_infer_ms_b1']['mean']:.2f} | {dd['e2e_total_ms_mean']:.2f} |"
    txt = "\n".join(lines) + ("\n\n注: batch 32/64 的 A/C 计时在 8GB 卡上受显存压力污染 (json 标注 "
                              "contaminated), 结论只引用 batch 1/8; CUB 的 D 行为冷启动重测值。\n")
    with open(mp, "w", encoding="utf-8") as f:
        f.write(txt)
    print("[patch] saved", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
