# -*- coding: utf-8 -*-
"""Ch3-Supplement 事后目标域评估: 预设配置 (无选参门槛), 用已保存分类头做事后评估。

用法: python eval_ch3_supplement.py [--arms sup_mixup,sup_randconv,sup_hybrid_beta025,sup_hybrid_beta075]
产物: experiment_results/Ch3-Supplement/target_eval.json + summary.md (3 种子均值±std)
"""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from eval_heads_targets import HeadEvaluator, sha256_file  # noqa: E402
from run_status import git_info  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "experiment_results", "Ch3-Supplement")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA"]
SEEDS = (1, 2, 3)
DEFAULT_ARMS = ["sup_mixup", "sup_randconv", "sup_hybrid_beta025", "sup_hybrid_beta075"]


def main():
    arms = sys.argv[sys.argv.index("--arms") + 1].split(",") if "--arms" in sys.argv else DEFAULT_ARMS
    ev = HeadEvaluator()
    heads, meta = {}, {}
    for arm in arms:
        for ds in DSS:
            for s in SEEDS:
                run = f"{ds}_{arm}_seed{s}"
                hp = os.path.join(ROOT, "logs", "heads", f"{run}.pt")
                rp = os.path.join(ROOT, "logs", "results", f"{run}.json")
                if not (os.path.exists(hp) and os.path.exists(rp)):
                    print(f"[skip] {run} (训练产物缺失)")
                    continue
                heads[run] = ev.evaluate(hp, rp)
                print(f"[eval] {run}: {heads[run]['target_acc']:.2f}", flush=True)
    if not heads:
        print("没有任何可评估 run")
        return 1
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
           "note": "Ch3-Supplement 预设配置事后目标域评估 (无选参门槛; A/B/C 臂单配置; target_cache 仅记录首个评估数据集的缓存, 多数据集下以各 run 的 run_config 为准)",
           "target_cache": ev.target_meta, "heads": heads}
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "target_eval.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)

    L = ["# Ch3-Supplement · 目标域结果 (3 种子 均值 ± 样本标准差)", "",
         f"评估 {len(heads)} 个头; 预设配置 (mixup α=0.2 / RandConv RC_mix / hybrid β∈{{0.25,0.75}} 固定 1×)", "",
         "| 臂 | " + " | ".join(DSS) + " |", "|---|" + "---|" * len(DSS) + "|"]
    for arm in arms:
        row = [arm]
        for ds in DSS:
            v = [heads[f"{ds}_{arm}_seed{s}"]["target_acc"] for s in SEEDS
                 if f"{ds}_{arm}_seed{s}" in heads]
            if len(v) == len(SEEDS):
                row.append(f"{statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}")
            else:
                row.append("—")
        L.append("| " + " | ".join(row) + " |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[saved] {path} ; summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
