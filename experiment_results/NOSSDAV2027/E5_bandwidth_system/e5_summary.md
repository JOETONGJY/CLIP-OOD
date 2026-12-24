# E5 带宽受限系统 — 有效识别成功率 (%) (net=20 ms; 完整结果见 e5_results.csv)

有效识别成功率 = (预测正确 且 端到端时延≤deadline) / 全部样本; 超时不剔除。
S3=源域P95字节保守策略, S4=源域有效成功率最大化策略; fallback=1 表示该策略无可行集, 回退最低字节配置。

## LADV

## BW=1 Mbps, deadline=100 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 37.62 | 37.23 | infeasible/NA | q10/57.54(fb) | q10/57.54 | q20 | 60.03 |
| DDO | 38.62 | 38.45 | infeasible/NA | q10/59.33(fb) | q10/59.33 | q20 | 62.02 |
| DuPo-L | 38.39 | 38.23 | infeasible/NA | q10/58.66(fb) | q10/58.66 | q20 | 61.31 |
| DuPo-V | 39.67 | 39.59 | infeasible/NA | q10/61.55(fb) | q10/61.55 | q20 | 64.72 |
| DuPo | 39.76 | 39.62 | infeasible/NA | q10/61.25(fb) | q10/61.25 | q20 | 64.34 |
| DDO-L2 | 38.55 | 38.45 | infeasible/NA | q10/59.47(fb) | q10/59.47 | q20 | 61.92 |
| DuPo-Rand | 39.52 | 39.28 | infeasible/NA | q10/60.51(fb) | q10/60.51 | q20 | 63.44 |

## BW=1 Mbps, deadline=200 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 64.33 | 64.28 | infeasible/NA | q10/57.88(fb) | q10/57.88 | clean | 64.33 |
| DDO | 66.06 | 66.19 | infeasible/NA | q10/59.66(fb) | q10/59.66 | q75 | 66.19 |
| DuPo-L | 65.70 | 65.84 | infeasible/NA | q10/58.99(fb) | q10/58.99 | q75 | 65.84 |
| DuPo-V | 67.85 | 67.95 | infeasible/NA | q10/61.90(fb) | q10/61.90 | q75 | 67.95 |
| DuPo | 67.73 | 67.81 | infeasible/NA | q10/61.59(fb) | q10/61.59 | q75 | 67.81 |
| DDO-L2 | 66.07 | 66.21 | infeasible/NA | q10/59.81(fb) | q10/59.81 | q75 | 66.21 |
| DuPo-Rand | 67.32 | 67.33 | infeasible/NA | q10/60.87(fb) | q10/60.87 | q75 | 67.33 |

## BW=1 Mbps, deadline=500 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 64.56 | 64.66 | q40/62.42 | q10/58.24(fb) | q10/58.24 | q60 | 64.69 |
| DDO | 66.33 | 66.61 | q40/65.13 | q10/60.05(fb) | q10/60.05 | q75 | 66.61 |
| DuPo-L | 65.99 | 66.26 | q40/64.06 | q10/59.35(fb) | q10/59.35 | q75 | 66.26 |
| DuPo-V | 68.18 | 68.41 | q40/67.17 | q10/62.31(fb) | q10/62.31 | q60 | 68.48 |
| DuPo | 68.06 | 68.29 | q40/66.69 | q10/62.00(fb) | q10/62.00 | q85 | 68.31 |
| DDO-L2 | 66.34 | 66.64 | q40/65.03 | q10/60.21(fb) | q10/60.21 | q75 | 66.64 |
| DuPo-Rand | 67.64 | 67.79 | q40/66.20 | q10/61.28(fb) | q10/61.28 | q75 | 67.79 |

## BW=1 Mbps, deadline=1000 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 64.83 | 64.98 | clean/64.83 | q20/61.13 | q10/58.38 | q75 | 64.98 |
| DDO | 66.60 | 66.96 | clean/66.60 | q20/63.15 | q10/60.19 | q75 | 66.96 |
| DuPo-L | 66.25 | 66.56 | clean/66.25 | q20/62.42 | q10/59.49 | q75 | 66.56 |
| DuPo-V | 68.45 | 68.78 | clean/68.45 | q10/62.45 | q10/62.45 | q75 | 68.78 |
| DuPo | 68.35 | 68.66 | clean/68.35 | q20/65.49 | q10/62.14 | q85 | 68.69 |
| DDO-L2 | 66.62 | 66.99 | q85/66.46 | q10/60.35 | q10/60.35 | q75 | 66.99 |
| DuPo-Rand | 67.91 | 68.13 | q75/68.13 | q10/61.42 | q10/61.42 | q75 | 68.13 |

## BW=5 Mbps, deadline=100 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 64.52 | 64.55 | q20/60.82 | q10/58.13(fb) | q10/58.13 | q75 | 64.55 |
| DDO | 66.30 | 66.51 | q20/62.85 | q10/59.94(fb) | q10/59.94 | q75 | 66.51 |
| DuPo-L | 65.93 | 66.14 | q20/62.12 | q10/59.24(fb) | q10/59.24 | q75 | 66.14 |
| DuPo-V | 68.10 | 68.30 | q10/62.20 | q10/62.20(fb) | q10/62.20 | q60 | 68.31 |
| DuPo | 67.98 | 68.17 | q20/65.19 | q10/61.89(fb) | q10/61.89 | q85 | 68.17 |
| DDO-L2 | 66.31 | 66.54 | q10/60.10 | q10/60.10(fb) | q10/60.10 | q75 | 66.54 |
| DuPo-Rand | 67.57 | 67.67 | q10/61.17 | q10/61.17(fb) | q10/61.17 | q75 | 67.67 |

## BW=5 Mbps, deadline=200 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 64.77 | 64.97 | clean/64.77 | q10/58.38 | q10/58.38 | q75 | 64.97 |
| DDO | 66.55 | 66.95 | clean/66.55 | q10/60.19 | q10/60.19 | q75 | 66.95 |
| DuPo-L | 66.19 | 66.56 | clean/66.19 | q10/59.49 | q10/59.49 | q75 | 66.56 |
| DuPo-V | 68.40 | 68.77 | clean/68.40 | q10/62.45 | q10/62.45 | q75 | 68.77 |
| DuPo | 68.29 | 68.65 | clean/68.29 | q10/62.14 | q10/62.14 | q75 | 68.65 |
| DDO-L2 | 66.56 | 66.97 | q75/66.97 | q10/60.35 | q10/60.35 | q75 | 66.97 |
| DuPo-Rand | 67.86 | 68.12 | q75/68.12 | q10/61.42 | q10/61.42 | q75 | 68.12 |

## BW=5 Mbps, deadline=500 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 65.03 | 65.20 | clean/65.03 | q60/65.07 | q20/61.18 | q75 | 65.20 |
| DDO | 66.82 | 67.19 | q95/66.76 | q60/66.88 | q10/60.20 | q75 | 67.19 |
| DuPo-L | 66.45 | 66.79 | clean/66.45 | q60/66.54 | q10/59.49 | q75 | 66.79 |
| DuPo-V | 68.66 | 69.00 | clean/68.66 | q60/68.92 | q10/62.45 | q75 | 69.00 |
| DuPo | 68.55 | 68.88 | clean/68.55 | q60/68.65 | q10/62.14 | q85 | 68.95 |
| DDO-L2 | 66.83 | 67.21 | q85/66.72 | q60/66.67 | q10/60.35 | q75 | 67.21 |
| DuPo-Rand | 68.12 | 68.35 | q95/67.95 | q60/68.14 | q10/61.42 | q75 | 68.35 |

## BW=5 Mbps, deadline=1000 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 65.14 | 65.20 | clean/65.14 | clean/65.14 | q20/61.18 | q75 | 65.20 |
| DDO | 66.96 | 67.19 | q95/66.90 | q95/66.90 | q40/65.44 | q75 | 67.19 |
| DuPo-L | 66.57 | 66.79 | clean/66.57 | clean/66.57 | q30/64.04 | q75 | 66.79 |
| DuPo-V | 68.78 | 69.01 | clean/68.78 | clean/68.78 | q10/62.45 | q75 | 69.01 |
| DuPo | 68.67 | 68.89 | clean/68.67 | clean/68.67 | q30/66.98 | q85 | 69.00 |
| DDO-L2 | 66.97 | 67.21 | q85/66.75 | q85/66.75 | q30/64.93 | q75 | 67.21 |
| DuPo-Rand | 68.23 | 68.35 | q95/68.09 | q95/68.09 | q10/61.42 | q75 | 68.35 |

## LADA

## BW=1 Mbps, deadline=100 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 35.29 | 35.15 | infeasible/NA | q10/62.30(fb) | q10/62.30 | q20 | 67.59 |
| DDO | 36.96 | 36.93 | infeasible/NA | q10/66.22(fb) | q10/66.22 | q20 | 70.80 |
| DuPo-L | 36.97 | 36.93 | infeasible/NA | q10/65.85(fb) | q10/65.85 | q20 | 71.20 |
| DuPo-V | 37.20 | 37.20 | infeasible/NA | q10/66.48(fb) | q10/66.48 | q20 | 72.00 |
| DuPo | 37.97 | 37.85 | infeasible/NA | q10/68.01(fb) | q10/68.01 | q20 | 73.17 |
| DDO-L2 | 36.93 | 36.89 | infeasible/NA | q10/66.76(fb) | q10/66.76 | q20 | 70.91 |
| DuPo-Rand | 37.54 | 37.37 | infeasible/NA | q10/66.94(fb) | q10/66.94 | q20 | 72.45 |

## BW=1 Mbps, deadline=200 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 72.63 | 72.57 | infeasible/NA | q10/62.40(fb) | q10/62.40 | q40 | 73.76 |
| DDO | 75.58 | 75.55 | infeasible/NA | q10/66.31(fb) | q10/66.31 | q50 | 77.20 |
| DuPo-L | 75.39 | 75.35 | infeasible/NA | q10/65.94(fb) | q10/65.94 | q50 | 77.27 |
| DuPo-V | 75.70 | 75.78 | infeasible/NA | q10/66.57(fb) | q10/66.57 | q40 | 78.14 |
| DuPo | 76.98 | 76.92 | infeasible/NA | q10/68.10(fb) | q10/68.10 | q40 | 78.85 |
| DDO-L2 | 75.45 | 75.56 | infeasible/NA | q10/66.85(fb) | q10/66.85 | q50 | 77.67 |
| DuPo-Rand | 76.40 | 76.33 | infeasible/NA | q10/67.04(fb) | q10/67.04 | q40 | 78.88 |

## BW=1 Mbps, deadline=500 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 77.03 | 76.95 | q20/69.95 | q10/62.44(fb) | q10/62.44 | clean | 77.03 |
| DDO | 80.10 | 80.06 | q20/73.25 | q10/66.36(fb) | q10/66.36 | clean | 80.10 |
| DuPo-L | 79.86 | 79.79 | q20/73.67 | q10/65.99(fb) | q10/65.99 | clean | 79.86 |
| DuPo-V | 80.13 | 80.17 | q20/74.48 | q10/66.62(fb) | q10/66.62 | q75 | 80.17 |
| DuPo | 81.41 | 81.30 | q20/75.67 | q10/68.15(fb) | q10/68.15 | clean | 81.41 |
| DDO-L2 | 80.02 | 80.13 | q20/73.37 | q10/66.90(fb) | q10/66.90 | q75 | 80.13 |
| DuPo-Rand | 80.82 | 80.76 | q20/74.93 | q10/67.08(fb) | q10/67.08 | clean | 80.82 |

## BW=1 Mbps, deadline=1000 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 77.07 | 77.00 | q20/69.95 | q10/62.44 | q10/62.44 | clean | 77.07 |
| DDO | 80.14 | 80.11 | q50/77.89 | q10/66.36 | q10/66.36 | clean | 80.14 |
| DuPo-L | 79.91 | 79.83 | q40/77.29 | q10/65.99 | q10/65.99 | clean | 79.91 |
| DuPo-V | 80.17 | 80.22 | q40/78.23 | q10/66.62 | q10/66.62 | q95 | 80.23 |
| DuPo | 81.45 | 81.34 | q50/78.54 | q10/68.15 | q10/68.15 | clean | 81.45 |
| DDO-L2 | 80.06 | 80.17 | q50/78.37 | q10/66.90 | q10/66.90 | q75 | 80.17 |
| DuPo-Rand | 80.87 | 80.80 | q40/78.97 | q10/67.08 | q10/67.08 | clean | 80.87 |

## BW=5 Mbps, deadline=100 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 77.03 | 76.95 | q10/62.44 | q10/62.44(fb) | q10/62.44 | clean | 77.03 |
| DDO | 80.10 | 80.06 | q10/66.36 | q10/66.36(fb) | q10/66.36 | clean | 80.10 |
| DuPo-L | 79.86 | 79.79 | q10/65.99 | q10/65.99(fb) | q10/65.99 | clean | 79.86 |
| DuPo-V | 80.13 | 80.17 | q10/66.62 | q10/66.62(fb) | q10/66.62 | q75 | 80.17 |
| DuPo | 81.41 | 81.30 | q10/68.15 | q10/68.15(fb) | q10/68.15 | clean | 81.41 |
| DDO-L2 | 80.02 | 80.13 | q10/66.90 | q10/66.90(fb) | q10/66.90 | q75 | 80.13 |
| DuPo-Rand | 80.82 | 80.76 | q10/67.08 | q10/67.08(fb) | q10/67.08 | clean | 80.82 |

## BW=5 Mbps, deadline=200 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 77.03 | 76.95 | q20/69.95 | q10/62.44 | q10/62.44 | q95 | 77.06 |
| DDO | 80.10 | 80.06 | q50/77.89 | q10/66.36 | q10/66.36 | clean | 80.10 |
| DuPo-L | 79.86 | 79.79 | q40/77.29 | q10/65.99 | q10/65.99 | clean | 79.86 |
| DuPo-V | 80.13 | 80.17 | q40/78.23 | q10/66.62 | q10/66.62 | q95 | 80.23 |
| DuPo | 81.41 | 81.30 | q50/78.54 | q10/68.15 | q10/68.15 | clean | 81.41 |
| DDO-L2 | 80.02 | 80.13 | q50/78.37 | q10/66.90 | q10/66.90 | q75 | 80.13 |
| DuPo-Rand | 80.82 | 80.76 | q40/78.97 | q10/67.08 | q10/67.08 | clean | 80.82 |

## BW=5 Mbps, deadline=500 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 77.07 | 77.00 | q95/77.10 | q20/69.95 | q10/62.44 | q95 | 77.10 |
| DDO | 80.14 | 80.11 | q50/77.89 | q50/77.89 | q10/66.36 | clean | 80.14 |
| DuPo-L | 79.91 | 79.83 | q40/77.29 | q40/77.29 | q10/65.99 | clean | 79.91 |
| DuPo-V | 80.17 | 80.22 | q40/78.23 | q40/78.23 | q10/66.62 | q95 | 80.28 |
| DuPo | 81.45 | 81.34 | q50/78.54 | q50/78.54 | q10/68.15 | clean | 81.45 |
| DDO-L2 | 80.06 | 80.17 | q50/78.37 | q50/78.37 | q10/66.90 | q75 | 80.17 |
| DuPo-Rand | 80.87 | 80.80 | q40/78.97 | q40/78.97 | q10/67.08 | clean | 80.87 |

## BW=5 Mbps, deadline=1000 ms

| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|---|
| CE-Only | 77.07 | 77.00 | q95/77.10 | q20/69.95 | q20/69.95 | q95 | 77.10 |
| DDO | 80.14 | 80.11 | q50/77.89 | q50/77.89 | q20/73.25 | clean | 80.14 |
| DuPo-L | 79.91 | 79.83 | q40/77.29 | q40/77.29 | q20/73.67 | clean | 79.91 |
| DuPo-V | 80.17 | 80.22 | q40/78.23 | q40/78.23 | q20/74.48 | q95 | 80.28 |
| DuPo | 81.45 | 81.34 | q50/78.54 | q50/78.54 | q20/75.67 | clean | 81.45 |
| DDO-L2 | 80.06 | 80.17 | q50/78.37 | q50/78.37 | q20/73.37 | q75 | 80.17 |
| DuPo-Rand | 80.87 | 80.80 | q40/78.97 | q40/78.97 | q20/74.93 | clean | 80.87 |

