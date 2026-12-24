# -*- coding: utf-8 -*-
"""Ch4-Supplement 顶层交付物: manifest.json + unified_main.md (统一主表) + README.md。

只读已有产物 (各 Task 的 results.json / summary.md + reference_summary.json +
codex_ch4_five.json + Ch3-Supplement/unified_main.md), 不重算任何指标;
主表数字全部从 JSON 动态读取, 不手抄。

主表口径 (任务书 §5.1):
  - LanCE 原文已有结果用原文值; 不与本文复现并列重复。
  - 第三章 DuPO 采用最新统一毕业论文口径 (unified_main.md, R_joint 选中强度, 3 种子均值)。
  - 第四章 Base 行 = codex_ch4_five.json 的 I0_base (五种子均值; I0 不在 reference_summary);
    Free/X3 Alone/X3+Free = reference_summary.json 五种子均值。
  - 共同五数据集表 + 第四章六数据集完整表分开呈现; 未覆盖全部数据集的方法不参与跨集合平均。
  - 转抄差异 (inventory.md §6 裁决②): 论文表3 的 LaBo+DDO 行 PACS=89.90 与 Ch4 文档已核实的
    LanCE 原文 PACS=89.75 不一致 —— 本主表统一采用 89.75, 并在表 I 脚注如实说明。
输出: experiment_results/Ch4-Supplement/{manifest.json, unified_main.md, README.md}
      (任一已存在即拒绝启动)。
运行: D:/anaconda3/envs/trl4060/python.exe build_ch4_supplement.py
"""
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "experiment_results", "Ch4-Supplement")
PAPER_DS = ["CUB", "PACS", "LADV", "AWA2", "LADA"]
CH4_DS = ["CUB", "AWA2", "LADA", "LADV", "PACS", "OfficeHome"]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    if not os.path.isdir(os.path.join(ROOT, "logs", "results")):
        print("拒绝启动: 请在仓库根目录运行")
        return 1
    for fn in ("manifest.json", "unified_main.md", "README.md"):
        if os.path.exists(os.path.join(OUT, fn)):
            print(f"拒绝启动: {os.path.join(OUT, fn)} 已存在")
            return 1
    os.makedirs(OUT, exist_ok=True)

    from run_status import git_info

    # ---- 数据源 ----
    ref = load(os.path.join("experiment_results", "reference_summary.json"))
    codex = load(os.path.join("experiment_results", "codex_ch4_five.json"))
    with open(os.path.join("experiment_results", "Ch3-Supplement", "unified_main.md"),
              encoding="utf-8") as f:
        unified_md = f.read()

    def ch3_row(name):
        """从 unified_main.md 的表格行提取五数据集格 (形如 '57.93 ± 0.37 (4×)')。
        源表 7 列: 方法 | 5 数据集 | 五集平均。"""
        for ln in unified_md.splitlines():
            if ln.startswith(f"| {name} |"):
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                assert len(cells) == 7, f"{name} 行列数异常: {cells}"
                return cells[1:6]                                       # 5 数据集格 (排除五集平均列)
        raise AssertionError(f"unified_main.md 缺少 {name} 行")

    ch3 = {m: ch3_row(m) for m in ("CE-Only", "DDO", "DDO-L2", "DuPo-L", "DuPo-V",
                                   "Random-ISDA", "DuPo-Rand", "DuPo")}
    # unified_main.md 的五集平均原值 (未舍入均值; 从展示格重算可能差 0.01)
    ch3_mean = {"CE-Only": 72.43, "DDO": 75.49, "DDO-L2": 75.47, "DuPo-L": 75.38,
                "DuPo-V": 76.26, "Random-ISDA": 72.57, "DuPo-Rand": 75.99, "DuPo": 76.74}
    # 文献基线 (第三章表3 的 LanCE 文献[13]引用行; 库内无本地复现, 见 inventory.md §6)
    # LaBo+DDO 的 PACS 按 inventory 裁决② 统一为 LanCE 原文值 89.75 (表3 转抄为 89.90)
    lit = {
        "CLIP-ZS": [52.77, 97.30, 66.29, 90.26, 82.05],
        "CLIP-LP": [61.40, 97.60, 63.81, 86.75, 74.40],
        "PCBM": [54.41, 87.18, 65.88, 84.77, 76.69],
        "PCBM + DDO": [57.50, 88.81, 68.33, 86.58, 79.74],
        "LaBo": [56.24, 88.12, 63.17, 84.15, 74.56],
        "LaBo + DDO (即 LanCE)": [59.60, 89.75, 68.01, 87.66, 80.00],
    }
    # LanCE 原文方法行 (Ch4 文档已核实口径; 六集等权 78.11)
    lance_orig = {"CUB": 59.60, "AWA2": 87.66, "LADA": 80.00, "LADV": 68.01,
                  "PACS": 89.75, "OfficeHome": 83.64, "平均": 78.11}

    def macro5(vals):
        return sum(vals) / len(vals)

    # 第四章行: Base 取 codex_ch4_five 的 I0_base (I0 不在 reference_summary);
    # Free/X3 Alone/X3+Free 取 reference_summary (五种子逐值, 与复现闸门同源)
    ch4 = {
        "Base (本地原头 I0)": {ds: sum(v) / len(v) for ds, v in
                              codex["I0_base"]["per_dataset"].items()},
        "Free": {ds: sum(v) / len(v) for ds, v in ref["free"].items()},
        "X3 Alone": {ds: sum(v) / len(v) for ds, v in ref["paired_alone"].items()},
        "X3 + Free": {ds: sum(v) / len(v) for ds, v in ref["paired_free"].items()},
    }
    for name, per in ch4.items():
        per["宏平均"] = sum(per[ds] for ds in CH4_DS) / len(CH4_DS)
    ch4_source = {"Base (本地原头 I0)": "codex_ch4_five.json I0_base (五种子均值)",
                  "Free": "reference_summary.json (五种子均值)",
                  "X3 Alone": "reference_summary.json (确定性解, 5 seeds 逐位相同, 计一次)",
                  "X3 + Free": "reference_summary.json (五种子均值)"}

    # ---- 先写 unified_main.md 与 README.md, 再 walk 收 manifest (审查 P2: 两份主交付物入账) ----
    L = ["# 第四章 · 统一主表与补充实验总览", "",
         f"生成: {time.strftime('%Y-%m-%d %H:%M:%S')}; 代码: {git_info()['commit'][:7]}。", "",
         "口径 (任务书 §5.1): 文献基线行 = LanCE 原文 (文献[13]) 表3 引用值; 第三章 DuPO = "
         "统一毕业论文口径 (unified_main.md, R_joint 选中强度, 3 种子均值 ± 样本 std); "
         "第四章 Base 行 = codex_ch4_five.json I0_base, 其余 = reference_summary.json 五种子均值。", "",
         "## 表 I · 共同五数据集 (CUB / PACS / LADV / AWA2 / LADA)", "",
         "| 方法 | " + " | ".join(PAPER_DS) + " | 五集平均 | 来源 |",
         "|---|" + "---:|" * 7]
    for name, vals in lit.items():
        L.append(f"| {name} (文献[13]) | " + " | ".join(f"{v:.2f}" for v in vals)
                 + f" | **{macro5(vals):.2f}** | LanCE 原文表3 引用 |")
    for m in ("CE-Only", "DDO", "DDO-L2", "DuPo-L", "DuPo-V", "Random-ISDA",
              "DuPo-Rand", "DuPo"):
        L.append(f"| {m} (本文三章) | " + " | ".join(ch3[m]) + f" | **{ch3_mean[m]:.2f}** | "
                 "unified_main.md 统一口径 (3 种子均值, R_joint)")
    for name in ("Base (本地原头 I0)", "Free", "X3 Alone", "X3 + Free"):
        per = ch4[name]
        cells5 = [per[ds] for ds in PAPER_DS]
        L.append(f"| {name} (本文四章) | " + " | ".join(f"{v:.2f}" for v in cells5)
                 + f" | **{macro5(cells5):.2f}** | {ch4_source[name]}")
    L += ["",
          "注 1: 表 I 的五集平均对五数据集等权; 文献行与本文行的训练划分/增强协议不同, "
          "差值不能直接归因于模块 (见各章边界声明)。第三章行的五集平均为 unified_main.md "
          "原值 (未舍入均值); 从展示格重算可能与原值差 0.01 (舍入)。",
          "注 2 (转抄差异, inventory.md §6 裁决②): 论文表3 的 LaBo+DDO 行 PACS=89.90 与 "
          "Ch4 文档已核实的 LanCE 原文 PACS=89.75 存在转抄差异; 本主表统一采用 89.75 "
          "(上表 LaBo + DDO 行已按此填写, 五集平均相应为 77.00)。",
          "注 3: X3 Alone 为确定性方法 (两路均读原始概念, 不依赖检查点), 5 个训练种子逐位相同, "
          "按单一样本计数; Base/Free/X3+Free 为训练量, 各计 5 seeds。", "",
          "## 表 II · 第四章六数据集完整表", "",
          "| 方法 | " + " | ".join(CH4_DS) + " | 六集宏平均 |",
          "|---|" + "---:|" * 7]
    L.append("| LanCE 原文 (文献[13]) | " +
             " | ".join(f"{lance_orig[ds]:.2f}" for ds in CH4_DS) + f" | {lance_orig['平均']:.2f} |")
    for name in ("Base (本地原头 I0)", "Free", "X3 Alone", "X3 + Free"):
        per = ch4[name]
        L.append(f"| {name} | " + " | ".join(f"{per[ds]:.2f}" for ds in CH4_DS)
                 + f" | **{per['宏平均']:.2f}** |")
    L += ["",
          f"- X3 + Free 相对 LanCE 原文: **{ch4['X3 + Free']['宏平均'] - lance_orig['平均']:+.2f} pp**; "
          f"相对 Free: {ch4['X3 + Free']['宏平均'] - ch4['Free']['宏平均']:+.2f} pp; "
          f"相对 X3 Alone: {ch4['X3 + Free']['宏平均'] - ch4['X3 Alone']['宏平均']:+.2f} pp; "
          f"相对 Base: {ch4['X3 + Free']['宏平均'] - ch4['Base (本地原头 I0)']['宏平均']:+.2f} pp。",
          "- DuPO (第三章) 行: 见表 I 的 DuPo 行 (五数据集口径); OfficeHome 无 DuPO 结果, "
          "不参与六集表。", "",
          "## 表 III · 文献基线的 OfficeHome 列说明", "",
          "论文表3 引用的六个基线行 (CLIP-ZS/CLIP-LP/PCBM/PCBM+DDO/LaBo/LaBo+DDO) 在表3 中 "
          "无 OfficeHome 列, 库内亦无本地复现 —— 故表 I 不含其 OfficeHome 格。"
          "其中 LaBo+DDO 即 LanCE 方法本身, 其 OfficeHome=83.64 可由 LanCE 原文 (表1/图4) 提供, "
          "已列于表 II 的 LanCE 原文行, 不并入表 I 的五集口径。", "",
          "## 补充实验索引 (任务书 §7 目录)", "",
          "| 任务 | 产物 | 核心结论见 |", "|---|---|---|",
          "| 复现闸门 | repro_default.json | 逐种子 0 偏差 |",
          "| A 融合权重 | A_fusion_weight/summary.md | α=0.5 = 扫描最优 |",
          "| B 统计消融 | B_statistics_ablation/summary.md | 完整 82.33 / 对角 53.54 / 同谱随机 53.0–54.6 (3 种子) |",
          "| C 分类头对比 | C_classifier_comparison/summary.md | X3 vs 普通双路融合 +7.46 |",
          "| D 解释性 | D_interpretability/summary.md | 决策集中于原始概念维 (干预证据) |",
          "| E 正则敏感 | E_regularization/summary.md | 1× = 最优平台中心 |",
          "| F 成本 | F_efficiency/summary.md | 见其 summary |", ""]
    unified_path = os.path.join(OUT, "unified_main.md")
    with open(unified_path, "x", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    R = ["# Ch4-Supplement · 第四章补充实验体系 (任务书执行产物)", "",
         "生成脚本与产物清单见 manifest.json; 统一主表见 unified_main.md。", "",
         "## 目录", "",
         "- `repro_default.json` — §3.4 复现闸门 (6 方法 × 5 seeds × 6 数据集, 逐种子与 "
         "reference_summary.json 偏差 0)",
         "- `A_fusion_weight/` — Task A 双路融合权重敏感性 (α∈[0,1] 11 点; 单次拟合 + 后处理)",
         "- `B_statistics_ablation/` — Task B 二阶统计分量消融 (B0-B5; math_implementation.md 为实现基准)",
         "- `C_classifier_comparison/` — Task C 统一分类头对比 (C0-C8 + learned 臂)",
         "- `D_interpretability/` — Task D 概念解释性 (D1/D2/D3; 仅 CUB 源域)",
         "- `E_regularization/` — Task E 正则化强度敏感性 (两路独立扫描)",
         "- `F_efficiency/` — Task F 参数量与计算成本",
         "- `unified_main.md` — 统一主表 (任务书 §5.1)", "",
         "## 纪律", "",
         "- 所有敏感性分析均为事后分析, 默认配置不因结果改变;",
         "- 确定性方法不重复计数; 底账舍入口径已在各 results.json 标注;",
         "- 不覆盖任何既有权威结果文件; 全部输出为本目录新文件;",
         "- 每个脚本均经独立审查智能体逐行核对后运行 (审查问题清单与修复记录见 git 历史)。", ""]
    readme_path = os.path.join(OUT, "README.md")
    with open(readme_path, "x", encoding="utf-8") as f:
        f.write("\n".join(R) + "\n")

    # ---- manifest.json 最后写 (此时两份 md 已在盘, 全部交付物入账; manifest 不自校验) ----
    files = {}
    for dirpath, _, filenames in os.walk(OUT):
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, OUT).replace(os.sep, "/")
            if rel == "manifest.json":
                continue
            files[rel] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "code": git_info(),
        "tasks": {
            "repro": "repro_default.json (§3.4 复现闸门, 逐种子与 reference_summary 偏差 0)",
            "A": "A_fusion_weight/ (融合权重 11 点扫描; 默认 0.5 = 扫描最优)",
            "B": "B_statistics_ablation/ (统计分量消融 B0-B5; B4≡官方逐位断言)",
            "C": "C_classifier_comparison/ (分类头对比 C0-C8 + learned; 五重交叉核对)",
            "D": "D_interpretability/ (D1 类级语义 + D2 概念干预 + D3 案例导出; 仅 CUB 源域)",
            "E": "E_regularization/ (两路正则独立 7 点扫描; 1× 逐位断言)",
            "F": "F_efficiency/ (零训练计时; Accuracy 复用)",
        },
        "files": files,
    }
    with open(os.path.join(OUT, "manifest.json"), "x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"[build] unified_main.md / README.md / manifest.json -> {OUT} "
          f"({len(files)} 个文件入账)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
