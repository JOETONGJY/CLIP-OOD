# P2-E S2 失效分析 (protocol.md v1.2)

## S2 算法复述

对每个 (带宽, deadline): 在候选配置 (clean + q*) 上, 用源域 heldout_val 的
**平均字节**估时 (enc + 8·KB_val/bw + net + 固定计算), 估时 ≤ deadline 的配置里
取源域验证 acc 最高者, 锁定后用于目标域。优化的是 val acc, 约束用的是 val 平均
字节 —— 与最终指标 (目标域有效成功率) 之间隔着 A-E 五类偏差。

## S2 vs S1 逐格胜负 (有效成功率)

计数口径: 每个单元格 = 方法 × (带宽, 网络时延, deadline); 平局 = 有效成功率舍入到 0.01pp 后相等 (逐 seed 未舍入配对比较见 predictions npz)。

- PACS: 胜 59 / 平 0 / 负 277
- CUB: 胜 183 / 平 63 / 负 90
- LADV: 胜 8 / 平 10 / 负 241
- LADA: 胜 16 / 平 0 / 负 229
- 合计: 胜 266 / 平 73 / 负 837

## A 体积估计偏差 (val mean bytes ÷ target mean bytes)

| 数据集 | 配置 | val KB | target KB | 比率 | 1Mbps 下估时偏差 ms |
|---|---|---|---|---|---|
| PACS | clean | 24.48 | 25.26 | 0.97× | -6.4 |
| PACS | q10 | 3.04 | 3.21 | 0.95× | -1.4 |
| PACS | q20 | 4.39 | 4.68 | 0.94× | -2.3 |
| PACS | q30 | 5.51 | 5.87 | 0.94× | -3.0 |
| PACS | q40 | 6.46 | 6.86 | 0.94× | -3.3 |
| PACS | q50 | 7.37 | 7.80 | 0.94× | -3.5 |
| PACS | q60 | 8.38 | 8.82 | 0.95× | -3.7 |
| PACS | q75 | 10.75 | 11.21 | 0.96× | -3.8 |
| PACS | q85 | 14.17 | 14.66 | 0.97× | -4.0 |
| PACS | q95 | 24.39 | 25.01 | 0.98× | -5.1 |
| CUB | clean | 96.39 | 6.60 | 14.61× | +735.5 |
| CUB | q10 | 7.41 | 2.68 | 2.76× | +38.7 |
| CUB | q20 | 10.75 | 3.66 | 2.93× | +58.0 |
| CUB | q30 | 13.55 | 4.61 | 2.94× | +73.2 |
| CUB | q40 | 15.87 | 5.13 | 3.09× | +88.0 |
| CUB | q50 | 18.22 | 5.70 | 3.20× | +102.6 |
| CUB | q60 | 20.71 | 6.84 | 3.03× | +113.6 |
| CUB | q75 | 27.06 | 8.10 | 3.34× | +155.3 |
| CUB | q85 | 37.34 | 9.59 | 3.90× | +227.4 |
| CUB | q95 | 69.20 | 14.41 | 4.80× | +448.9 |

## B 跨域精度偏差 (val acc − target acc, 方法平均, pp)

| 数据集 | 配置 | 平均偏差 |
|---|---|---|
| PACS | clean | +9.80 |
| PACS | q10 | +15.34 |
| PACS | q20 | +11.52 |
| PACS | q30 | +10.51 |
| PACS | q40 | +9.94 |
| PACS | q50 | +10.17 |
| PACS | q60 | +10.34 |
| PACS | q75 | +9.50 |
| PACS | q85 | +9.85 |
| PACS | q95 | +9.93 |
| CUB | clean | +21.54 |
| CUB | q10 | +19.51 |
| CUB | q20 | +19.34 |
| CUB | q30 | +20.41 |
| CUB | q40 | +20.85 |
| CUB | q50 | +22.29 |
| CUB | q60 | +22.16 |
| CUB | q75 | +21.01 |
| CUB | q85 | +21.14 |
| CUB | q95 | +21.85 |

## C 平均延迟 vs P95 尾部

S2 选中配置上 mean latency ≤ deadline 但 P95 > deadline 的格数: 63 (明细见 e5c_cells.csv 末列 p95_gt_deadline)。

## E 优化目标错位 (S4 − S2 的逐格 eff 差, S4 对齐目标仍只用品源域信息)

见 e5c_cells.csv 的 s4_eff − s2_eff; 正值 = 对齐目标后可挽回的损失。

## S2 判不可行但实际存在有效配置

- LADV/CE-Only/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 51.45%
- LADV/DDO/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 53.05%
- LADV/DuPo-L/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 52.48%
- LADV/DuPo-V/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 55.12%
- LADV/DuPo/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 54.95%
- LADV/DDO-L2/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 53.20%
- LADV/DuPo-Rand/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 54.19%
- LADV/CE-Only/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q30) 有效成功率 61.70%
- LADV/DDO/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 64.02%
- LADV/DuPo-L/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 62.97%
- LADV/DuPo-V/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q30) 有效成功率 66.27%
- LADV/DuPo/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q30) 有效成功率 65.77%
- LADV/DDO-L2/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 63.89%
- LADV/DuPo-Rand/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q30) 有效成功率 65.27%
- LADV/CE-Only/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 59.95%
- LADV/DDO/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 61.94%
- LADV/DuPo-L/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 61.23%
- LADV/DuPo-V/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 64.64%
- LADV/DuPo/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 64.26%
- LADV/DDO-L2/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 61.83%
- LADV/DuPo-Rand/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 63.36%
- LADV/CE-Only/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(clean) 有效成功率 64.31%
- LADV/DDO/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q75) 有效成功率 66.19%
- LADV/DuPo-L/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q75) 有效成功率 65.84%
- LADV/DuPo-V/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q75) 有效成功率 67.95%
- LADV/DuPo/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q75) 有效成功率 67.81%
- LADV/DDO-L2/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q75) 有效成功率 66.21%
- LADV/DuPo-Rand/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q75) 有效成功率 67.33%
- LADV/CE-Only/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q60) 有效成功率 63.71%
- LADV/DDO/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q60) 有效成功率 65.41%
- LADV/DuPo-L/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q60) 有效成功率 65.10%
- LADV/DuPo-V/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q60) 有效成功率 67.42%
- LADV/DuPo/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q60) 有效成功率 67.12%
- LADV/DDO-L2/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q60) 有效成功率 65.21%
- LADV/DuPo-Rand/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q60) 有效成功率 66.70%
- LADV/CE-Only/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 15.83%
- LADV/DDO/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 16.23%
- LADV/DuPo-L/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 16.02%
- LADV/DuPo-V/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 17.02%
- LADV/DuPo/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 16.89%
- LADV/DDO-L2/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 16.30%
- LADV/DuPo-Rand/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 16.62%
- LADV/CE-Only/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 60.06%
- LADV/DDO/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 62.05%
- LADV/DuPo-L/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 61.33%
- LADV/DuPo-V/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 64.75%
- LADV/DuPo/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 64.37%
- LADV/DDO-L2/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q30) 有效成功率 61.97%
- LADV/DuPo-Rand/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 63.47%
- LADV/CE-Only/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 52.99%
- LADV/DDO/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 54.66%
- LADV/DuPo-L/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 54.05%
- LADV/DuPo-V/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 56.77%
- LADV/DuPo/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 56.57%
- LADV/DDO-L2/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 54.83%
- LADV/DuPo-Rand/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 55.82%
- LADV/CE-Only/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q60) 有效成功率 64.00%
- LADV/DDO/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q60) 有效成功率 65.72%
- LADV/DuPo-L/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q60) 有效成功率 65.40%
- LADV/DuPo-V/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q60) 有效成功率 67.70%
- LADV/DuPo/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q60) 有效成功率 67.40%
- LADV/DDO-L2/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q60) 有效成功率 65.51%
- LADV/DuPo-Rand/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q60) 有效成功率 66.98%
- LADV/CE-Only/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 60.06%
- LADV/DDO/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 62.05%
- LADV/DuPo-L/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 61.33%
- LADV/DuPo-V/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 64.75%
- LADV/DuPo/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 64.37%
- LADV/DDO-L2/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 61.95%
- LADV/DuPo-Rand/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 63.47%
- LADV/CE-Only/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(clean) 有效成功率 64.33%
- LADV/DDO/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q75) 有效成功率 66.19%
- LADV/DuPo-L/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q75) 有效成功率 65.84%
- LADV/DuPo-V/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q75) 有效成功率 67.95%
- LADV/DuPo/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q75) 有效成功率 67.81%
- LADV/DDO-L2/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q75) 有效成功率 66.21%
- LADV/DuPo-Rand/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q75) 有效成功率 67.33%
- LADA/CE-Only/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 49.98%
- LADA/DDO/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 53.25%
- LADA/DuPo-L/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 53.07%
- LADA/DuPo-V/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 53.47%
- LADA/DuPo/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 54.95%
- LADA/DDO-L2/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 53.68%
- LADA/DuPo-Rand/0.5Mbps/net20ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 53.99%
- LADA/CE-Only/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 69.30%
- LADA/DDO/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 72.51%
- LADA/DuPo-L/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 72.94%
- LADA/DuPo-V/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 73.76%
- LADA/DuPo/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 74.93%
- LADA/DDO-L2/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 72.63%
- LADA/DuPo-Rand/0.5Mbps/net20ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 74.21%
- LADA/CE-Only/0.5Mbps/net20ms/500ms: S2不可行, 但 Oracle(clean) 有效成功率 76.47%
- LADA/DDO/0.5Mbps/net20ms/500ms: S2不可行, 但 Oracle(clean) 有效成功率 79.51%
- LADA/DuPo-L/0.5Mbps/net20ms/500ms: S2不可行, 但 Oracle(clean) 有效成功率 79.29%
- LADA/DuPo-V/0.5Mbps/net20ms/500ms: S2不可行, 但 Oracle(q75) 有效成功率 79.62%
- LADA/DuPo/0.5Mbps/net20ms/500ms: S2不可行, 但 Oracle(clean) 有效成功率 80.85%
- LADA/DDO-L2/0.5Mbps/net20ms/500ms: S2不可行, 但 Oracle(q75) 有效成功率 79.53%
- LADA/DuPo-Rand/0.5Mbps/net20ms/500ms: S2不可行, 但 Oracle(clean) 有效成功率 80.23%
- LADA/CE-Only/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 66.48%
- LADA/DDO/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 69.67%
- LADA/DuPo-L/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 70.06%
- LADA/DuPo-V/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 70.84%
- LADA/DuPo/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 72.02%
- LADA/DDO-L2/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 69.77%
- LADA/DuPo-Rand/1Mbps/net20ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 71.29%
- LADA/CE-Only/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 73.76%
- LADA/DDO/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 77.10%
- LADA/DuPo-L/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 77.20%
- LADA/DuPo-V/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 78.14%
- LADA/DuPo/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 78.85%
- LADA/DDO-L2/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q50) 有效成功率 77.35%
- LADA/DuPo-Rand/1Mbps/net20ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 78.88%
- LADA/CE-Only/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 73.39%
- LADA/DDO/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 76.69%
- LADA/DuPo-L/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 76.78%
- LADA/DuPo-V/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 77.72%
- LADA/DuPo/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 78.43%
- LADA/DDO-L2/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q30) 有效成功率 76.43%
- LADA/DuPo-Rand/2Mbps/net20ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 78.46%
- LADA/CE-Only/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 11.46%
- LADA/DDO/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q30) 有效成功率 12.70%
- LADA/DuPo-L/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 12.58%
- LADA/DuPo-V/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 12.74%
- LADA/DuPo/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 13.18%
- LADA/DDO-L2/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 12.66%
- LADA/DuPo-Rand/0.5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 12.83%
- LADA/CE-Only/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 67.36%
- LADA/DDO/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 70.58%
- LADA/DuPo-L/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 70.98%
- LADA/DuPo-V/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 71.77%
- LADA/DuPo/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 72.94%
- LADA/DDO-L2/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 70.69%
- LADA/DuPo-Rand/0.5Mbps/net50ms/200ms: S2不可行, 但 Oracle(q20) 有效成功率 72.22%
- LADA/CE-Only/0.5Mbps/net50ms/500ms: S2不可行, 但 Oracle(clean) 有效成功率 76.15%
- LADA/DDO/0.5Mbps/net50ms/500ms: S2不可行, 但 Oracle(clean) 有效成功率 79.19%
- LADA/DuPo-L/0.5Mbps/net50ms/500ms: S2不可行, 但 Oracle(q60) 有效成功率 79.11%
- LADA/DuPo-V/0.5Mbps/net50ms/500ms: S2不可行, 但 Oracle(q75) 有效成功率 79.29%
- LADA/DuPo/0.5Mbps/net50ms/500ms: S2不可行, 但 Oracle(clean) 有效成功率 80.53%
- LADA/DDO-L2/0.5Mbps/net50ms/500ms: S2不可行, 但 Oracle(q75) 有效成功率 79.20%
- LADA/DuPo-Rand/0.5Mbps/net50ms/500ms: S2不可行, 但 Oracle(clean) 有效成功率 79.91%
- LADA/CE-Only/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 52.44%
- LADA/DDO/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 55.84%
- LADA/DuPo-L/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 55.67%
- LADA/DuPo-V/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 56.12%
- LADA/DuPo/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 57.63%
- LADA/DDO-L2/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 56.37%
- LADA/DuPo-Rand/1Mbps/net50ms/100ms: S2不可行, 但 Oracle(q10) 有效成功率 56.61%
- LADA/CE-Only/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 73.59%
- LADA/DDO/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 76.92%
- LADA/DuPo-L/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 77.01%
- LADA/DuPo-V/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 77.95%
- LADA/DuPo/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 78.66%
- LADA/DDO-L2/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 76.66%
- LADA/DuPo-Rand/1Mbps/net50ms/200ms: S2不可行, 但 Oracle(q40) 有效成功率 78.69%
- LADA/CE-Only/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 67.59%
- LADA/DDO/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 70.80%
- LADA/DuPo-L/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 71.20%
- LADA/DuPo-V/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 72.00%
- LADA/DuPo/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 73.17%
- LADA/DDO-L2/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 70.91%
- LADA/DuPo-Rand/2Mbps/net50ms/100ms: S2不可行, 但 Oracle(q20) 有效成功率 72.45%
- LADA/CE-Only/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 73.81%
- LADA/DDO/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q50) 有效成功率 77.20%
- LADA/DuPo-L/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q50) 有效成功率 77.27%
- LADA/DuPo-V/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 78.18%
- LADA/DuPo/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 78.89%
- LADA/DDO-L2/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q50) 有效成功率 77.67%
- LADA/DuPo-Rand/5Mbps/net50ms/100ms: S2不可行, 但 Oracle(q40) 有效成功率 78.92%

## D 候选集稀疏

Phase 1 候选集 = clean + 9 质量档, 相邻档字节间隔见 e4_rate_accuracy 表;
P2-B 密集轴 (q∈5..95 全网格) 与联合配置完成后, 将其纳入 nossdav_e5_bandwidth.py
的候选集重跑本分析, 可量化稀疏性对 S2 的影响。

