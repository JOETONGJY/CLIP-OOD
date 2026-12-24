# Ch4-Supplement · 第四章补充实验体系 (任务书执行产物)

生成脚本与产物清单见 manifest.json; 统一主表见 unified_main.md。

## 目录

- `repro_default.json` — §3.4 复现闸门 (6 方法 × 5 seeds × 6 数据集, 逐种子与 reference_summary.json 偏差 0)
- `A_fusion_weight/` — Task A 双路融合权重敏感性 (α∈[0,1] 11 点; 单次拟合 + 后处理)
- `B_statistics_ablation/` — Task B 二阶统计分量消融 (B0-B5; math_implementation.md 为实现基准)
- `C_classifier_comparison/` — Task C 统一分类头对比 (C0-C8 + learned 臂)
- `D_interpretability/` — Task D 概念解释性 (D1/D2/D3; 仅 CUB 源域)
- `E_regularization/` — Task E 正则化强度敏感性 (两路独立扫描)
- `F_efficiency/` — Task F 参数量与计算成本
- `unified_main.md` — 统一主表 (任务书 §5.1)

## 纪律

- 所有敏感性分析均为事后分析, 默认配置不因结果改变;
- 确定性方法不重复计数; 底账舍入口径已在各 results.json 标注;
- 不覆盖任何既有权威结果文件; 全部输出为本目录新文件;
- 每个脚本均经独立审查智能体逐行核对后运行 (审查问题清单与修复记录见 git 历史)。

