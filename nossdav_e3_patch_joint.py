"""E3 补丁: 补测 20 个联合配置 (q_r) 的客户端编码耗时 (降采样→JPEG, CPU)。

E3 主脚本只测了原始分辨率 JPEG 编码; P2-B 联合配置的编码 = 先降采样再 JPEG,
耗时构成不同 (多了 LANCZOS 缩放), E5 需要逐配置实测值。测量写入
e3_efficiency.json 的 datasets[ds].jpegres_encode_ms_per_image。

用法: python nossdav_e3_patch_joint.py [--n_imgs 120]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from PIL import Image  # noqa: E402

from nossdav_common import (DATASETS, JOINT_JPEG, JOINT_RES, OUT_DIR,  # noqa: E402
                            jpeg_roundtrip, load_split_list, downscale_short)

E3 = os.path.join(OUT_DIR, "E3_efficiency", "e3_efficiency.json")


def main():
    n_imgs = int(sys.argv[sys.argv.index("--n_imgs") + 1]) if "--n_imgs" in sys.argv else 120
    for ds in DATASETS:
        paths, _ = load_split_list(ds, "target_test")
        sample = paths[:n_imgs]
        pils = [Image.open(p).convert("RGB") for p in sample]
        timing = {}
        for q in JOINT_JPEG:
            for r in JOINT_RES:
                t0 = time.perf_counter()
                blobs = []
                for img in pils:
                    dd, _ = downscale_short(img, r)   # resize/save 只读, copy 不必要 (审查 minor)
                    blobs.append(jpeg_roundtrip(dd, q)[0])
                timing[f"q{q}_r{r}"] = (time.perf_counter() - t0) * 1000.0 / len(sample)
            print(f"[patch {ds}] q{q} 完成 ({timing[f'q{q}_r{JOINT_RES[0]}']:.2f}ms @r{JOINT_RES[0]})",
                  flush=True)
        d = json.load(open(E3, encoding="utf-8"))
        d.setdefault("patch_log", []).append(
            {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": ds,
             "action": "jpegres encode 补测", "n_imgs": len(sample)})
        d["datasets"][ds]["jpegres_encode_ms_per_image"] = timing
        with open(E3, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=1, allow_nan=False)
        print(f"[patch {ds}] 写入 {len(timing)} 个联合配置编码耗时", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
