# B7 v2 泄漏审计 2×2 (real/random × r=0/r=16, sel_target_acc, final 协议)

## CUB (F3 锚点 ddo 56.67 / ddo_cal16 60.26)

| 格 | tag | mean | per_seed |
|---|---|---|---|
| A_real_r16 | leakReal_cal16 | 60.26 | [60.81, 59.47, 60.49] |
| B_random_r16 | leakRnd_cal16 | 52.82 | [52.38, 52.41, 53.66] |
| B_random_r16·leakRndS1_cal16 | leakRndS1_cal16 | 54.84 | [55.07, 54.45, 55.0] |
| B_random_r16·leakRndS2_cal16 | leakRndS2_cal16 | 54.83 | [54.51, 53.99, 55.99] |
| C_real_r0 | leakReal_r0 | 56.67 | [56.81, 56.15, 57.04] |
| D_random_r0 | leakRnd_r0 | 54.03 | [54.35, 53.79, 53.95] |
| D_random_r0·leakRndS1_r0 | leakRndS1_r0 | 55.88 | [56.51, 55.63, 55.5] |
| D_random_r0·leakRndS2_r0 | leakRndS2_r0 | 54.86 | [54.94, 55.2, 54.45] |

- P4 增益 real (A−C): +3.59 | P4 增益 random (B−D): -1.21 | 语义特异性: +4.80
- 语义可分性 r=0 (C−D): +2.64 | r=16 (A−B): +7.44

## AWA2 (F3 锚点 ddo 85.32 / ddo_cal16 83.79)

| 格 | tag | mean | per_seed |
|---|---|---|---|
| A_real_r16 | leakReal_cal16 | 83.64 | [84.77, 82.68, 83.47] |
| B_random_r16 | leakRnd_cal16 | 84.14 | [83.94, 84.36, 84.11] |
| B_random_r16·leakRndS1_cal16 | leakRndS1_cal16 | 83.77 | [84.32, 83.17, 83.81] |
| B_random_r16·leakRndS2_cal16 | leakRndS2_cal16 | 83.86 | [84.08, 84.11, 83.4] |
| C_real_r0 | leakReal_r0 | 85.27 | [85.43, 85.22, 85.15] |
| D_random_r0 | leakRnd_r0 | 80.6 | [80.56, 80.64, 80.6] |
| D_random_r0·leakRndS1_r0 | leakRndS1_r0 | 78.84 | [79.02, 78.92, 78.57] |
| D_random_r0·leakRndS2_r0 | leakRndS2_r0 | 78.04 | [78.13, 78.02, 77.97] |

- P4 增益 real (A−C): -1.63 | P4 增益 random (B−D): +3.54 | 语义特异性: -5.17
- 语义可分性 r=0 (C−D): +4.67 | r=16 (A−B): -0.50

## LADA (F3 锚点 ddo 80.64 / ddo_cal16 79.83)

| 格 | tag | mean | per_seed |
|---|---|---|---|
| A_real_r16 | leakReal_cal16 | 79.83 | [80.06, 79.37, 80.06] |
| B_random_r16 | leakRnd_cal16 | 78.2 | [78.72, 77.29, 78.58] |
| B_random_r16·leakRndS1_cal16 | leakRndS1_cal16 | 77.94 | [78.26, 78.21, 77.34] |
| B_random_r16·leakRndS2_cal16 | leakRndS2_cal16 | 77.81 | [78.21, 77.94, 77.29] |
| C_real_r0 | leakReal_r0 | 80.63 | [80.62, 80.57, 80.71] |
| D_random_r0 | leakRnd_r0 | 76.26 | [76.6, 75.72, 76.46] |
| D_random_r0·leakRndS1_r0 | leakRndS1_r0 | 76.01 | [76.55, 75.53, 75.95] |
| D_random_r0·leakRndS2_r0 | leakRndS2_r0 | 75.41 | [75.95, 75.07, 75.21] |

- P4 增益 real (A−C): -0.80 | P4 增益 random (B−D): +1.94 | 语义特异性: -2.74
- 语义可分性 r=0 (C−D): +4.37 | r=16 (A−B): +1.63
