# E5 带宽受限系统 — 有效识别成功率 (%) (net=20 ms; 完整结果见 e5_results.csv)

有效识别成功率 = (预测正确 且 端到端时延≤deadline) / 全部样本; 超时不剔除。

## BW=1 Mbps, deadline=100 ms

| Method | S0 acc/eff | S1(q75) acc/eff | S2 cond | S2 acc/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|
| CE-Only | 48.46 | 47.24 | q10 | 37.64 | q40 | 46.43 |
| DDO | 56.20 | 55.33 | q10 | 44.83 | q20 | 51.47 |
| DuPo-L | 56.73 | 56.09 | q10 | 45.45 | q20 | 52.39 |
| DuPo-V | 57.23 | 57.19 | q10 | 47.15 | q20 | 53.74 |
| DuPo | 57.93 | 57.60 | q10 | 47.65 | q20 | 54.36 |
| DDO-L2 | 56.37 | 55.74 | q10 | 45.51 | q20 | 51.80 |
| DuPo-Rand | 56.79 | 56.53 | q10 | 46.24 | q30 | 54.56 |

## BW=1 Mbps, deadline=200 ms

| Method | S0 acc/eff | S1(q75) acc/eff | S2 cond | S2 acc/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|
| CE-Only | 48.46 | 47.24 | q50 | 45.70 | clean | 48.46 |
| DDO | 56.20 | 55.33 | q50 | 53.08 | clean | 56.20 |
| DuPo-L | 56.73 | 56.09 | q50 | 53.72 | clean | 56.73 |
| DuPo-V | 57.23 | 57.19 | q50 | 55.54 | clean | 57.23 |
| DuPo | 57.93 | 57.60 | q50 | 56.18 | clean | 57.93 |
| DDO-L2 | 56.37 | 55.74 | q50 | 53.10 | clean | 56.37 |
| DuPo-Rand | 56.79 | 56.53 | q50 | 54.80 | clean | 56.79 |

## BW=1 Mbps, deadline=500 ms

| Method | S0 acc/eff | S1(q75) acc/eff | S2 cond | S2 acc/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|
| CE-Only | 48.46 | 47.24 | q85 | 47.43 | clean | 48.46 |
| DDO | 56.20 | 55.33 | q75 | 55.33 | clean | 56.20 |
| DuPo-L | 56.73 | 56.09 | q85 | 55.49 | clean | 56.73 |
| DuPo-V | 57.23 | 57.19 | q75 | 57.19 | clean | 57.23 |
| DuPo | 57.93 | 57.60 | q75 | 57.60 | clean | 57.93 |
| DDO-L2 | 56.37 | 55.74 | q75 | 55.74 | clean | 56.37 |
| DuPo-Rand | 56.79 | 56.53 | q75 | 56.53 | clean | 56.79 |

## BW=1 Mbps, deadline=1000 ms

| Method | S0 acc/eff | S1(q75) acc/eff | S2 cond | S2 acc/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|
| CE-Only | 48.46 | 47.24 | clean | 48.46 | clean | 48.46 |
| DDO | 56.20 | 55.33 | clean | 56.20 | clean | 56.20 |
| DuPo-L | 56.73 | 56.09 | clean | 56.73 | clean | 56.73 |
| DuPo-V | 57.23 | 57.19 | clean | 57.23 | clean | 57.23 |
| DuPo | 57.93 | 57.60 | clean | 57.93 | clean | 57.93 |
| DDO-L2 | 56.37 | 55.74 | clean | 56.37 | clean | 56.37 |
| DuPo-Rand | 56.79 | 56.53 | q95 | 55.84 | clean | 56.79 |

## BW=5 Mbps, deadline=100 ms

| Method | S0 acc/eff | S1(q75) acc/eff | S2 cond | S2 acc/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|
| CE-Only | 48.46 | 47.24 | q85 | 47.43 | clean | 48.46 |
| DDO | 56.20 | 55.33 | q75 | 55.33 | clean | 56.20 |
| DuPo-L | 56.73 | 56.09 | q85 | 55.49 | clean | 56.73 |
| DuPo-V | 57.23 | 57.19 | q75 | 57.19 | clean | 57.23 |
| DuPo | 57.93 | 57.60 | q75 | 57.60 | clean | 57.93 |
| DDO-L2 | 56.37 | 55.74 | q75 | 55.74 | clean | 56.37 |
| DuPo-Rand | 56.79 | 56.53 | q75 | 56.53 | clean | 56.79 |

## BW=5 Mbps, deadline=200 ms

| Method | S0 acc/eff | S1(q75) acc/eff | S2 cond | S2 acc/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|
| CE-Only | 48.46 | 47.24 | clean | 48.46 | clean | 48.46 |
| DDO | 56.20 | 55.33 | clean | 56.20 | clean | 56.20 |
| DuPo-L | 56.73 | 56.09 | clean | 56.73 | clean | 56.73 |
| DuPo-V | 57.23 | 57.19 | clean | 57.23 | clean | 57.23 |
| DuPo | 57.93 | 57.60 | clean | 57.93 | clean | 57.93 |
| DDO-L2 | 56.37 | 55.74 | clean | 56.37 | clean | 56.37 |
| DuPo-Rand | 56.79 | 56.53 | q95 | 55.84 | clean | 56.79 |

## BW=5 Mbps, deadline=500 ms

| Method | S0 acc/eff | S1(q75) acc/eff | S2 cond | S2 acc/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|
| CE-Only | 48.46 | 47.24 | clean | 48.46 | clean | 48.46 |
| DDO | 56.20 | 55.33 | clean | 56.20 | clean | 56.20 |
| DuPo-L | 56.73 | 56.09 | clean | 56.73 | clean | 56.73 |
| DuPo-V | 57.23 | 57.19 | clean | 57.23 | clean | 57.23 |
| DuPo | 57.93 | 57.60 | clean | 57.93 | clean | 57.93 |
| DDO-L2 | 56.37 | 55.74 | clean | 56.37 | clean | 56.37 |
| DuPo-Rand | 56.79 | 56.53 | q95 | 55.84 | clean | 56.79 |

## BW=5 Mbps, deadline=1000 ms

| Method | S0 acc/eff | S1(q75) acc/eff | S2 cond | S2 acc/eff | Oracle cond | Oracle eff |
|---|---|---|---|---|---|---|
| CE-Only | 48.46 | 47.24 | clean | 48.46 | clean | 48.46 |
| DDO | 56.20 | 55.33 | clean | 56.20 | clean | 56.20 |
| DuPo-L | 56.73 | 56.09 | clean | 56.73 | clean | 56.73 |
| DuPo-V | 57.23 | 57.19 | clean | 57.23 | clean | 57.23 |
| DuPo | 57.93 | 57.60 | clean | 57.93 | clean | 57.93 |
| DDO-L2 | 56.37 | 55.74 | clean | 56.37 | clean | 56.37 |
| DuPo-Rand | 56.79 | 56.53 | q95 | 55.84 | clean | 56.79 |

