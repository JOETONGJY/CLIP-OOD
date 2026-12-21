# -*- coding: utf-8 -*-
"""第三章 LADA 补充实验 · 66-run 完整性清单生成 (只读 logs/, 不重训不评估)。

对精简矩阵全部 66 个 run (P4 36 + VisCov 15 + Hybrid 15) 记录 run 名、
logs/results/<run>.json 与 logs/heads/<run>.pt 的存在性与 SHA256。
输出: experiment_results/Ch3-LADA/06_run清单.json

运行: D:/anaconda3/envs/trl4060/python.exe -X utf8 build_run_manifest.py
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_matrix import MATRICES  # noqa: E402
import run_hybrid_isda  # noqa: E402
import run_viscov_isda  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "experiment_results", "Ch3-LADA", "06_run清单.json")
CREATED = "2026-12-20"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    groups = []
    entries = MATRICES["p4_lada"][1]
    groups.append(("p4_lada", "P4 精简矩阵 (DDO 7 剂量 + Language 5 强度)",
                   [f"LADA_{tag}_seed{s}" for _, tag, _ex in entries for s in (1, 2, 3)]))
    for key, mod, label in (("viscov", run_viscov_isda, "VisCov-ISDA 5 强度"),
                            ("hybrid", run_hybrid_isda, "Hybrid-ISDA 5 强度")):
        groups.append((key, label, [j["run"] for j in mod.jobs_for("LADA")]))
    # 2026-12-21 补跑: DDO-L2 四强度 (DuPo-Rand 臂已含在 p4_lada 矩阵内)
    groups.append(("p4_l2_lada", "DDO-L2 四强度 (2026-12-21 补跑)",
                   [f"LADA_p4_l2_a{tag}_seed{s}" for _, tag, _e in
                    [(0, t, 0) for t in ("0p5", "1", "2", "4")] for s in (1, 2, 3)]))

    out = {"created": CREATED, "matrices": {}}
    for key, label, names in groups:
        runs = []
        for run in names:
            rp = os.path.join(ROOT, "logs", "results", f"{run}.json")
            hp = os.path.join(ROOT, "logs", "heads", f"{run}.pt")
            ok = os.path.exists(rp) and os.path.exists(hp)
            runs.append({"run": run, "result_exists": ok,
                         "result_sha256": sha256(rp) if ok else None,
                         "head_sha256": sha256(hp) if ok else None})
        out["matrices"][key] = {"label": label, "n_expected": len(runs),
                                "n_complete": sum(r["result_exists"] for r in runs), "runs": runs}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print({k: (v["n_complete"], v["n_expected"]) for k, v in out["matrices"].items()})
    print(f"[saved] {os.path.relpath(OUT, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
