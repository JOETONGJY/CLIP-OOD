# LADA (Photo→Sculpture) · 四方法对比

源域 LADA, 目标域 Sculpture (2162 样本)。精简矩阵: DDO 7 剂量 + Language 5 强度 + VisCov 5 + Hybrid 5, 各 3 seeds, 共 66 runs。

## 目标域曲线 (3 seeds 均值)

| 方法 | 0.5× | 1× | 2× | 4× | 8× |
|---|---|---|---|---|---|
| Language | 77.88 | 78.31 | 79.06 | 79.91 | 80.54 |
| VisCov | 80.17 | 80.94 | 81.78 | 80.28 | 71.82 |
| Hybrid | 79.06 | 80.39 | 81.45 | 81.71 | 79.93 |

DDO 剂量曲线: α=0: 77.07 / α=0.125: 78.06 / α=0.25: 78.51 / α=0.5: 79.43 / α=1: 80.14 / α=2: 79.86 / α=4: 77.60

## 判读 (源域选参)

- **Language vs DDO (规则一)**: 4× 79.91 vs α=1 80.14, Δ=-0.23 (1/3) → 未过门槛
- **VisCov vs Language (规则一)**: Δ(lang−vis)=-1.03 (0/3)
- **Hybrid − Language (规则一)**: +1.54 (3/3)
- **Hybrid − VisCov (规则一)**: +0.51 (3/3)
- **Hybrid − DDO (规则一)**: +1.31 (3/3)
- **Language vs DDO (规则二)**: 4× 79.91 vs α=1 80.14, Δ=-0.23 (1/3) → 未过门槛
- **VisCov vs Language (规则二)**: Δ(lang−vis)=-0.26 (0/3)
- **Hybrid − Language (规则二)**: +1.54 (3/3)
- **Hybrid − VisCov (规则二)**: +1.28 (3/3)
- **Hybrid − DDO (规则二)**: +1.31 (3/3)

## 选参锁定链

- P4 选锁: experiment_results/P4-CrossDataset/LADA_source_selection.json
- VisCov 选锁: experiment_results/VisCov-ISDA/source_selection_LADA.json
- Hybrid 选锁: experiment_results/Hybrid-ISDA/source_selection_LADA.json
- P4 目标域评估: experiment_results/P4-CrossDataset/LADA_target_eval.json (36 头)
- VisCov/Hybrid 目标域评估: 各自 target_eval_LADA.json (各 15 头)

