"""DRAT 正式实验汇总 (GPT 外审要求): 主表 / 六策略对比 / 内部消融 / 成本误差 / 客户端开销。

口径: replay 行 (逐 seed) 先按方法平均到 (ds, method, strategy, bw, net, dl) 粒度;
S2/S3/S4 来自 E5_bandwidth_system/e5_results.csv (同为方法粒度, 候选集一致)。
汇报两个口径: ALL (48 条件等权均值) 与 CONSTRAINED (bw ∈ {0.5,1,2} 上传受限段),
不按结果筛选条件。

输出: experiment_results/NOSSDAV2027/E7_DRAT/drat_report.md + drat_agg.csv
用法: python nossdav_drat_report.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("experiment_results/NOSSDAV2027")
E7 = ROOT / "E7_DRAT"
DATASETS = ["CUB", "PACS", "LADV", "LADA"]
CONSTRAINED_BW = {0.5, 1.0, 2.0}


def load_replay():
    """(ds, method, strategy) -> {(bw,net,dl): [eff, miss, kb, p95, oh] per run 后平均}。"""
    agg = defaultdict(lambda: defaultdict(list))
    for ds in DATASETS:
        with open(E7 / f"{ds}.csv", encoding="utf8") as f:
            for r in csv.DictReader(f):
                key = (ds, r["method"], r["strategy"])
                cell = (float(r["mbps"]), float(r["net_ms"]), float(r["deadline_ms"]))
                agg[key][cell].append((float(r["eff_pct"]), float(r["miss_pct"]),
                                       float(r["mean_bytes"]), float(r["p95_ms"]),
                                       float(r["client_overhead_ms"])))
    out = {}
    for key, cells in agg.items():
        out[key] = {}
        for cell, vals in cells.items():
            arr = np_mean(vals)
            out[key][cell] = arr
    return out


def np_mean(rows):
    cols = list(zip(*rows))
    return [sum(c) / len(c) for c in cols]


def load_e5():
    """S2/S3/S4 (条件级策略, 方法粒度)。S2 不可行格统一按失败口径计入 (eff=0, miss=100,
    bytes=p95=0 —— 策略拒绝决策时客户端不发送), 避免只统计可行格的选择偏倚 (GPT P0-2)。"""
    out = {}
    infeasible_cells = defaultdict(int)
    with open(ROOT / "E5_bandwidth_system" / "e5_results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["strategy"] not in ("S2", "S3", "S4") or r["method"] not in ("DDO", "DuPo"):
                continue
            key = (r["dataset"], r["method"], r["strategy"])
            cell = (float(r["bw_mbps"]), float(r["net_ms"]), float(r["deadline_ms"]))
            if r["eff_acc"] == "NA":                       # 策略判不可行 → 请求不发送
                infeasible_cells[key] += 1
                out.setdefault(key, {})[cell] = [0.0, 100.0, 0.0, 0.0, 0.0]
                continue
            out.setdefault(key, {})[cell] = [float(r["eff_acc"]), float(r["miss_rate"]) * 100,
                                             float(r["mean_kb"]) * 1024,
                                             float(r["lat_p95_ms"]), 0.0]
    for key, cnt in infeasible_cells.items():
        print(f"[e5-merge] {key}: {cnt} 个不可行格按 eff=0 计入 (统一口径)")
    return out


def main():
    rep = load_replay()
    e5 = load_e5()

    # 合并视图: (ds, method, strategy) -> {(cell): [eff, miss, kb, p95, oh]}
    merged = {}
    for k, v in rep.items():
        merged.setdefault(k, {}).update(v)
    for k, v in e5.items():
        merged.setdefault(k, {}).update(v)

    def cell_mean(table, ds, method, strat, bwset=None):
        key = (ds, method, strat)
        if key not in merged:
            return None
        vals = [v for c, v in merged[key].items() if bwset is None or c[0] in bwset]
        if not vals:
            return None
        return [sum(c) / len(c) for c in zip(*vals)]

    STRATS = ["original", "q75", "budget", "S2", "S3", "S4",
              "DRAT", "DRAT_nc", "DRAT_na", "DRAT_nk", "DRAT_q", "ext_DSJ"]
    L = ["# E7 DRAT 正式实验汇总", "",
         "口径: 48 网络条件等权均值 (eff-acc %); CONSTRAINED = bw∈{0.5,1,2} 上传受限段。",
         "S2/S3/S4 来自 E5 条件级策略 (源域选配置); original/q75/budget/DRAT 系来自逐图 replay。", ""]

    # ---- 表 1: 主表 (GPT 期待: DDO / DuPO / DDO+DRAT / DuPO+DRAT) ----
    L += ["## 表 1 · 2×2 交叉: {DDO, DuPO} × {固定 q75, DRAT} — 有效识别成功率 (%)", ""]
    for label, bwset in (("ALL (48 条件)", None),
                         ("CONSTRAINED (bw∈{0.5,1,2}: 3×2×4=24 条件)", CONSTRAINED_BW)):
        L += [f"### {label}", "",
              "| 方法 | " + " | ".join(DATASETS) + " | Avg |", "|---|" + "---|" * 5 + "|"]
        for m, strat, name in (("DDO", "q75", "DDO + 固定q75"), ("DuPo", "q75", "DuPO + 固定q75"),
                               ("DDO", "DRAT", "DDO + DRAT"), ("DuPo", "DRAT", "DuPO + DRAT"),
                               ("DDO", "original", "DDO + S0原图"), ("DuPo", "original", "DuPO + S0原图"),
                               ("DDO", "S3", "DDO + S3"), ("DuPo", "S3", "DuPO + S3"),
                               ("DDO", "S4", "DDO + S4"), ("DuPo", "S4", "DuPO + S4")):
            cells, used = [], []
            for ds in DATASETS:
                v = cell_mean(merged, ds, m, strat, bwset)
                cells.append("—" if v is None else f"{v[0]:.2f}")
                if v is not None:
                    used.append(v[0])
            avg = f"{sum(used) / len(used):.2f}" if used else "—"
            L.append(f"| {name} | " + " | ".join(cells) + f" | **{avg}** |")
        L.append("")

    # ---- 表 2: 策略全景 (DuPo 为例 + 各方法 DRAT) ----
    L += ["## 表 2 · 策略全景 — DuPo 模型 (eff-acc %)", "",
          "| 策略 | " + " | ".join(DATASETS) + " | Avg(ALL) | Avg(CONSTR) |",
          "|---|" + "---|" * 6 + "|"]
    for strat in STRATS:
        row_all, row_c = [], []
        for ds in DATASETS:
            v = cell_mean(merged, ds, "DuPo", strat)
            row_all.append("—" if v is None else f"{v[0]:.2f}")
            vc = cell_mean(merged, ds, "DuPo", strat, CONSTRAINED_BW)
            row_c.append("—" if vc is None else f"{vc[0]:.2f}")
        va = [x for x in row_all if x != "—"]
        vc2 = [x for x in row_c if x != "—"]
        L.append(f"| {strat} | " + " | ".join(row_all) + f" | "
                 f"{sum(map(float, va)) / len(va):.2f} | {sum(map(float, vc2)) / len(vc2):.2f} |")
    L.append("")

    # ---- 表 3: 内部消融 (DuPo, CONSTRAINED) ----
    L += ["## 表 3 · DRAT 内部消融 (DuPo, CONSTRAINED eff-acc %)", "",
          "| 变体 | 移除组件 | " + " | ".join(DATASETS) + " |", "|---|---|" + "---|" * 4 + "|",
          "| DRAT | — (完整) | " + " | ".join(
              (lambda v: "—" if v is None else f"{v[0]:.2f}")(cell_mean(merged, ds, "DuPo", "DRAT", CONSTRAINED_BW))
              for ds in DATASETS) + " |",
          "| DRAT_nc | 逐图成本预测 | " + " | ".join(
              (lambda v: "—" if v is None else f"{v[0]:.2f}")(cell_mean(merged, ds, "DuPo", "DRAT_nc", CONSTRAINED_BW))
              for ds in DATASETS) + " |",
          "| DRAT_na | 识别性能感知 | " + " | ".join(
              (lambda v: "—" if v is None else f"{v[0]:.2f}")(cell_mean(merged, ds, "DuPo", "DRAT_na", CONSTRAINED_BW))
              for ds in DATASETS) + " |",
          "| DRAT_nk | 误差分布校准 | " + " | ".join(
              (lambda v: "—" if v is None else f"{v[0]:.2f}")(cell_mean(merged, ds, "DuPo", "DRAT_nk", CONSTRAINED_BW))
              for ds in DATASETS) + " |",
          "| DRAT_q | 联合候选 (仅质量轴) | " + " | ".join(
              (lambda v: "—" if v is None else f"{v[0]:.2f}")(cell_mean(merged, ds, "DuPo", "DRAT_q", CONSTRAINED_BW))
              for ds in DATASETS) + " |", ""]

    # ---- 表 4: 成本预测误差 (MAPE, 非 exact 配置) + 客户端决策耗时 ----
    L += ["## 表 4 · 成本预测误差 (MAPE %, 排除 clean/q50 exact 列) 与客户端决策耗时", "",
          "| 数据集 | MAPE 均值 | MAPE 最大 | 决策耗时 ms/图 (amortized) | 决策耗时 ms/图 (single-call) |",
          "|---|---|---|---|---|"]
    for ds in DATASETS:
        mape = list(csv.DictReader(open(E7 / f"{ds}_mape.csv", encoding="utf8")))[0]
        vals = [float(x) for x in mape.values()]
        src = json.load(open(E7 / f"{ds}_source.json", encoding="utf-8"))
        dm = src.get("decision_ms_per_image_amortized", 0)
        dsingle = src.get("decision_ms_per_image_single_call", 0)
        L.append(f"| {ds} | {sum(vals) / len(vals):.1f} | {max(vals):.1f} | "
                 f"{dm:.4f} | {dsingle:.3f} |")
    L.append("")
    with open(E7 / "drat_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("[report] saved", E7 / "drat_report.md")


if __name__ == "__main__":
    main()
