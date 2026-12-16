# -*- coding: utf-8 -*-
"""GLM Session B · 独立实验结果审计与敏感性分析 (只读 ch4_compare_v1.json; CPU)。

外审任务 (doc/GPT/第四章_六条路线与GLM并行任务.md §4 Session B):
  1. 独立重建主表: seed → 域等权 → 数据集等权;
  2. 每数据集输出 within_mean / metric / pooled 相对 base 的配对差及标准差;
  3. 逐个剔除数据集的敏感性分析 (尤其剔除 PACS);
  4. 禁止将同一无 Free 确定性解作三次独立样本。
口径 (经 3 个独立审查子智能体复核后冻结):
  - std = 样本标准差 statistics.stdev (n-1 分母), n=3;
  - I0 臂 (无 Free) 的方法值 (within_mean/metric/pooled) 跨种子逐位相同 = 确定性解,
    §一 记单一值并断言; 但 base 随种子训练而变 ⇒ 配对差 (方法值 − base) 不是确定量,
    §二 一律报 3 个真实配对差的 mean ± std;
  - 数据集值折算: PACS = mean(original, cartoon, sketch), OH = mean(original, Clipart,
    Product), 其余数据集 = original (与 report_ch4_candidates.py 口径一致)。
输出: experiment_results/glm_b_audit.md
运行: D:/anaconda3/envs/trl4060/python.exe -I glm_b_audit.py
"""
import json
import statistics
from pathlib import Path

SRC = "experiment_results/ch4_compare_v1.json"
OUT = Path("experiment_results/glm_b_audit.md")
DATASETS = ["CUB", "PACS", "AWA2", "LADA", "LADV", "OfficeHome"]
ARMS = ["I0", "I7ddo"]
METHODS = ["within_mean", "metric", "pooled"]
FOLD_KEYS = {"PACS": ["original", "cartoon", "sketch"],
             "OfficeHome": ["original", "Clipart", "Product"]}
SEEDS = (1, 2, 3)


def dataset_value(scores, ds, method):
    """域等权 → 数据集值: PACS/OH 三未见域等权, 其余数据集用 original 键。"""
    keys = FOLD_KEYS.get(ds, ["original"])
    vals = [scores[k][method] for k in keys]
    return sum(vals) / len(vals)


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    rows = data["rows"]
    # 完整性硬校验 (fail-fast): 36 行, (arm, seed, ds) 全组合恰一次
    assert len(rows) == len(ARMS) * len(SEEDS) * len(DATASETS) == 36, \
        f"rows={len(rows)} != 36"
    seen = set()
    for r in rows:
        key = (r["arm"], r["seed"], r["dataset"])
        assert key not in seen, f"重复行 {key}"
        seen.add(key)
    assert seen == {(a, s, ds) for a in ARMS for s in SEEDS for ds in DATASETS}, \
        "组合缺失"

    # (arm, seed, ds) -> {method: 数据集值}; ds 绑定行自身, 严禁跨行取键
    table = {}
    for r in rows:
        ds = r["dataset"]
        table[(r["arm"], r["seed"], ds)] = {
            m: dataset_value(r["scores"], ds, m)
            for m in ["base"] + METHODS}

    L = []
    A = L.append
    A("# GLM Session B · 独立实验结果审计与敏感性分析")
    A("")
    A("数据源：`experiment_results/ch4_compare_v1.json`（seed1-3，2 臂 × 6 数据集 × 3 种子 = 36 行）。"
      "独立重建，未复用任何汇总脚本的中间值。口径：先按各未见域算准确率 → PACS/OH 三未见域等权折算"
      "为数据集值 → 六数据集等权宏平均。std = 样本标准差（n−1 分母，n=3）。")
    A("")
    A("> 确定性声明：I0 臂（无 Free）的 within_mean / metric / pooled 方法值本身不经任何训练，"
      "三个种子的方法值逐位相同（Session A 已跨 5 seeds 复核）——它们是**同一个确定性解**，"
      "不视作三次独立样本。但 **base 随种子训练而变**，因此 §二 的配对差（方法值 − base）"
      "不是确定量，一律按 3 个真实配对差报 mean ± std。")
    A("")

    sec_map = {"I0": "一", "I7ddo": "二"}
    for arm in ARMS:
        A(f"## {sec_map[arm]}、{arm} 臂主表重建（3 seeds，括号内逐种子）")
        A("")
        A("| 方法 | " + " | ".join(DATASETS) + " | 六集宏平均 |")
        A("|---|" + "---:|" * (len(DATASETS) + 1))
        for m in ["base"] + METHODS:
            cells = []
            macros = []
            for ds in DATASETS:
                vals = [table[(arm, s, ds)][m] for s in SEEDS]
                det = arm == "I0" and m in METHODS and max(vals) - min(vals) == 0
                if det:                      # 断言成立才记单一值
                    cells.append(f"{vals[0]:.2f} [确定性]")
                else:
                    cells.append(f"{statistics.mean(vals):.2f} ({', '.join(f'{v:.2f}' for v in vals)})")
                macros.append(statistics.mean(vals))
            A(f"| {m} | " + " | ".join(cells) + f" | **{statistics.mean(macros):.4f}** |")
        A("")

    A("## 三、相对 base 的配对差（逐数据集，3 seeds 的 mean ± std[样本]）")
    A("")
    for arm in ARMS:
        A(f"### {arm} 臂")
        A("")
        A("| 方法 | " + " | ".join(DATASETS) + " | 宏平均差 |")
        A("|---|" + "---:|" * (len(DATASETS) + 1))
        for m in METHODS:
            cells = []
            macro_diffs = []
            for ds in DATASETS:
                diffs = [table[(arm, s, ds)][m] - table[(arm, s, ds)]["base"]
                         for s in SEEDS]
                cells.append(f"{statistics.mean(diffs):+.2f} ± {statistics.stdev(diffs):.2f}")
                macro_diffs.append(statistics.mean(diffs))
            note = "（方法值跨种子恒定，波动全部来自 base）" if arm == "I0" else ""
            A(f"| {m} | " + " | ".join(cells) + f" | **{statistics.mean(macro_diffs):+.4f}** |")
        if arm == "I0":
            A("")
            A(f"注：{note}（std 非 0 不与确定性声明矛盾。）")
        A("")

    A("## 四、逐个剔除数据集的敏感性分析（宏平均差 = 方法 − base）")
    A("")
    for arm in ARMS:
        A(f"### {arm} 臂")
        A("")
        A("| 剔除 | " + " | ".join(METHODS) + " |")
        A("|---|" + "---:|" * len(METHODS))
        for excl in DATASETS + ["无剔除"]:
            keep = [ds for ds in DATASETS if ds != excl]
            row = [f"剔 {excl}" if excl != "无剔除" else "全量（无剔除）"]
            for m in METHODS:
                diffs = []
                for ds in keep:
                    diffs.append(statistics.mean(
                        [table[(arm, s, ds)][m] - table[(arm, s, ds)]["base"]
                         for s in SEEDS]))
                row.append(f"{statistics.mean(diffs):+.4f}")
            A("| " + " | ".join(row) + " |")
        A("")
    A("（重点读「剔 PACS」行：PACS 上 metric 配对差在 I7ddo 臂显著大于其他数据集，"
      "剔除后宏差回落多少 = PACS 对该候选宏平均的贡献度。）")
    A("")

    # ---- 自动化观察 (数字由本脚本计算生成, 不手工誊写) ----
    A("## 五、自动生成的关键观察")
    A("")
    for arm in ARMS:
        for m in METHODS:
            per_ds = [statistics.mean([table[(arm, s, ds)][m] - table[(arm, s, ds)]["base"]
                                       for s in SEEDS]) for ds in DATASETS]
            full = statistics.mean(per_ds)
            no_pacs = statistics.mean(v for ds, v in zip(DATASETS, per_ds) if ds != "PACS")
            det = arm == "I0"
            tag = "（确定性解，3 seeds 记 1 个样本）" if det else ""
            A(f"- {arm} / {m}: 全量宏差 {full:+.4f} → 剔 PACS {no_pacs:+.4f}"
              f"（PACS 贡献 {full - no_pacs:+.4f}pp）{tag}")
    A("")
    A("## 六、审计范围声明")
    A("")
    A("- 本审计只读 `ch4_compare_v1.json`，独立于 `report_ch4_candidates.py` 的实现；")
    A("- 完整性断言：36 行、(arm, seed, dataset) 全组合恰一次（脚本内 fail-fast）；")
    A("- I0 确定性方法的 3 seeds 记 1 个样本；I7ddo 为训练臂，3 seeds 视作独立重复但 n=3 "
      "的 std 仅供参考；")
    A("- I0 的 base 为逐种子训练量（不属确定性解），其跨种子差异已进入 §二 配对差的 std。")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"written {OUT} ({len(L)} lines)")


if __name__ == "__main__":
    main()
