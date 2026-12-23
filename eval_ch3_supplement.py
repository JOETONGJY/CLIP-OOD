# -*- coding: utf-8 -*-
"""Ch3-Supplement 事后目标域评估: 预设配置 (无选参门槛), 用已保存分类头做事后评估。

用法: python eval_ch3_supplement.py [--arms a,b,...] [--out_name NAME] [--overwrite]
  --arms      要评估的臂标签 (默认首批四臂 sup_mixup,sup_randconv,sup_hybrid_beta025,sup_hybrid_beta075)
  --out_name  产物基名 (默认 target_eval): 写 experiment_results/Ch3-Supplement/{NAME}.json;
              摘要默认写 summary.md, 指定其它 NAME 时写 {NAME}.md (不覆盖首批摘要)
  --overwrite  非首批产物已存在时允许改写
护栏: 非默认 --arms 必须显式给出不同于 target_eval 的 --out_name (否则会用少量头覆盖首批 60 头的评估文件);
      --out_name 不得与其它已有交付物同名; 非首批产物已存在且未加 --overwrite 时拒绝写入。
产物: {out_name}.json (逐头 target_acc + sha256) + 摘要 (3 种子 均值±样本标准差)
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
RESERVED = {"presets", "selection", "summary", "main", "report", "ablation", "paired", "unified_main",
            "stability", "table5_verify", "spectrum_analysis", "overhead_benchmark"}


def main():
    explicit_arms = "--arms" in sys.argv
    arms = (sys.argv[sys.argv.index("--arms") + 1].split(",") if explicit_arms else DEFAULT_ARMS)
    out_name = (sys.argv[sys.argv.index("--out_name") + 1] if "--out_name" in sys.argv else "target_eval")
    assert out_name.replace("_", "").isalnum(), "--out_name 只能含字母、数字、下划线"
    assert out_name not in RESERVED, f"--out_name {out_name} 与已有交付物同名"
    if arms != DEFAULT_ARMS:
        assert "--out_name" in sys.argv and out_name != "target_eval", \
            "非默认 --arms 必须显式给出不同于 target_eval 的 --out_name (否则会覆盖首批 60 头的评估文件)"
    path = os.path.join(OUT, f"{out_name}.json")
    md = os.path.join(OUT, "summary.md" if out_name == "target_eval" else f"{out_name}.md")
    if out_name != "target_eval" and os.path.exists(path):
        assert "--overwrite" in sys.argv, f"{path} 已存在; 确要改写请加 --overwrite"
    ev = HeadEvaluator()
    heads = {}
    for arm in arms:
        for ds in DSS:
            for s in SEEDS:
                run = f"{ds}_{arm}_seed{s}"
                hp = os.path.join(ROOT, "logs", "heads", f"{run}.pt")
                rp = os.path.join(ROOT, "logs", "results", f"{run}.json")
                if not (os.path.exists(hp) and os.path.exists(rp)):
                    continue
                heads[run] = ev.evaluate(hp, rp)
                print(f"[eval] {run}: {heads[run]['target_acc']:.2f}", flush=True)
    if not heads:
        print("没有任何可评估 run")
        return 1
    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": git_info(),
           "arms": arms,
           "note": "Ch3-Supplement 预设配置事后目标域评估 (无选参门槛, 固定强度/单配置); "
                   "target_cache 仅记录首个评估数据集的缓存, 多数据集下以各 run 的 run_config 为准",
           "target_cache": ev.target_meta, "heads": heads}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, allow_nan=False)

    L = ["# Ch3-Supplement · 目标域结果 (3 种子 均值 ± 样本标准差)", "",
         f"评估 {len(heads)} 个头; 预设配置 (未做强度搜索): {', '.join(arms)}", "",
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
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[saved] {path} ; {os.path.basename(md)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
