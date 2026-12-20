# Ch3-LADA · 第三章 LADA 补充实验归档

2026-12-20。LADA (Photo→Sculpture) 上四方法（DDO / Language / VisCov / Hybrid-ISDA）66 run 精简矩阵的最终交付。

## 阅读顺序

1. `final_report.md` — 最终报告（协议链、LADA 结果、五数据集结论、主算法判断）
2. `01_五数据集汇总表.md` / `02_配对增益表.md` — 横向交付表
3. `03_LADA_方法对比.md` — LADA 单数据集曲线与判读
4. `07_审计报告.md` — 五维审计 28 项 + 4 条确认发现与处置
5. `summary_data.json` — 机器可读聚合；`06_run清单.json` — 66 run SHA256 清单（`build_run_manifest.py` 生成，逐字节可复现）

## 上游产物（在 git 其它目录，不在本目录）

- 选锁：`P4-CrossDataset/LADA_source_selection.json`、`{VisCov,Hybrid}-ISDA/source_selection_LADA.json`
- 评估：`P4-CrossDataset/LADA_target_eval.json`（36 头）、`{VisCov,Hybrid}-ISDA/target_eval_LADA.json`（各 15 头）
- 报告：`P4-CrossDataset/LADA_final_report.{json,md}`、`{VisCov,Hybrid}-ISDA/report_LADA.{json,md}`
- 标定：`Stage1C-Radius/stage1c_calibration_LADA.json`、`{VisCov,Hybrid}-ISDA/calibration_LADA.json`
- 训练逐 run：`logs/results/LADA_*.json` / `logs/heads/LADA_*.pt`

## 生成脚本（仓库根目录）

- `build_ch3_lada_summary.py` → 01/02/03/summary_data.json（只读聚合，不改任何输入）
- `build_run_manifest.py` → 06_run清单.json

核心结论一句话：LADA 上 Hybrid-ISDA 81.45 全面最优（对 Language/VisCov/DDO 全部 3/3 正）；VisCov>Language 在 5 数据集 × 2 规则全部成立；Language vs DDO 仅 CUB 规则二过门槛。
