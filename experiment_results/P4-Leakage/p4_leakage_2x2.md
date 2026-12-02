# B7 v3 泄漏审计 2×2 (real/random × r=0/r=16; 全部随机字典种子; final 协议)

S = (A−C) − (B−D) 为校准的语义特异性; 语义可分性 r0=C−D / r16=A−B;
逐 (字典种子×训练种子) 配对复用真实臂, 9 配对非独立统计样本, 仅作方向一致性描述。

## CUB (F3 锚点 ddo 56.67 / ddo_cal16 60.26)

- A_real_r16 (leakReal_cal16): mean=60.26 per_seed={1: 60.81, 2: 59.47, 3: 60.49}
- B_random_r16 cs0 (leakRnd_cal16): mean=52.82 per_seed={1: 52.38, 2: 52.41, 3: 53.66}
- B_random_r16 cs1 (leakRndS1_cal16): mean=54.84 per_seed={1: 55.07, 2: 54.45, 3: 55.0}
- B_random_r16 cs2 (leakRndS2_cal16): mean=54.83 per_seed={1: 54.51, 2: 53.99, 3: 55.99}
- C_real_r0 (leakReal_r0): mean=56.67 per_seed={1: 56.81, 2: 56.15, 3: 57.04}
- D_random_r0 cs0 (leakRnd_r0): mean=54.03 per_seed={1: 54.35, 2: 53.79, 3: 53.95}
- D_random_r0 cs1 (leakRndS1_r0): mean=55.88 per_seed={1: 56.51, 2: 55.63, 3: 55.5}
- D_random_r0 cs2 (leakRndS2_r0): mean=54.86 per_seed={1: 54.94, 2: 55.2, 3: 54.45}
- **S 逐字典种子: {'cs0': 4.8, 'cs1': 4.63, 'cs2': 3.62, 'avg': 4.35} (方向 9/9 正)**
- 语义可分性: r0 +1.75 / r16 +6.1

## AWA2 (F3 锚点 ddo 85.32 / ddo_cal16 83.79)

- A_real_r16 (leakReal_cal16): mean=83.64 per_seed={1: 84.77, 2: 82.68, 3: 83.47}
- B_random_r16 cs0 (leakRnd_cal16): mean=84.14 per_seed={1: 83.94, 2: 84.36, 3: 84.11}
- B_random_r16 cs1 (leakRndS1_cal16): mean=83.77 per_seed={1: 84.32, 2: 83.17, 3: 83.81}
- B_random_r16 cs2 (leakRndS2_cal16): mean=83.86 per_seed={1: 84.08, 2: 84.11, 3: 83.4}
- C_real_r0 (leakReal_r0): mean=85.27 per_seed={1: 85.43, 2: 85.22, 3: 85.15}
- D_random_r0 cs0 (leakRnd_r0): mean=80.6 per_seed={1: 80.56, 2: 80.64, 3: 80.6}
- D_random_r0 cs1 (leakRndS1_r0): mean=78.84 per_seed={1: 79.02, 2: 78.92, 3: 78.57}
- D_random_r0 cs2 (leakRndS2_r0): mean=78.04 per_seed={1: 78.13, 2: 78.02, 3: 77.97}
- **S 逐字典种子: {'cs0': -5.17, 'cs1': -6.56, 'cs2': -7.45, 'avg': -6.39} (方向 0/9 正)**
- 语义可分性: r0 +6.11 / r16 -0.28

## LADA (F3 锚点 ddo 80.64 / ddo_cal16 79.83)

- A_real_r16 (leakReal_cal16): mean=79.83 per_seed={1: 80.06, 2: 79.37, 3: 80.06}
- B_random_r16 cs0 (leakRnd_cal16): mean=78.2 per_seed={1: 78.72, 2: 77.29, 3: 78.58}
- B_random_r16 cs1 (leakRndS1_cal16): mean=77.94 per_seed={1: 78.26, 2: 78.21, 3: 77.34}
- B_random_r16 cs2 (leakRndS2_cal16): mean=77.81 per_seed={1: 78.21, 2: 77.94, 3: 77.29}
- C_real_r0 (leakReal_r0): mean=80.63 per_seed={1: 80.62, 2: 80.57, 3: 80.71}
- D_random_r0 cs0 (leakRnd_r0): mean=76.26 per_seed={1: 76.6, 2: 75.72, 3: 76.46}
- D_random_r0 cs1 (leakRndS1_r0): mean=76.01 per_seed={1: 76.55, 2: 75.53, 3: 75.95}
- D_random_r0 cs2 (leakRndS2_r0): mean=75.41 per_seed={1: 75.95, 2: 75.07, 3: 75.21}
- **S 逐字典种子: {'cs0': -2.74, 'cs1': -2.73, 'cs2': -3.2, 'avg': -2.89} (方向 0/9 正)**
- 语义可分性: r0 +4.74 / r16 +1.85
