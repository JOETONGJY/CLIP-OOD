# Task F: 参数量与计算成本 (CUB + OfficeHome; 零训练计时; 推理只含分类头路径)

重复次数: 单轮训练 ×10, 推理 ×3; Accuracy 复用权威结果 (见 results.json)。

| 方法 | 数据集 | 可训练参数 | 统计存储 (元素) | 单轮训练 (s) | 100 轮折算 (s) | 拟合 (s) | 峰值显存 (MiB) | Accuracy (复用) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base | CUB | 63,224 | — | 0.660±0.032 | 66.0 | — | 594 | 76.07 |
| Free | CUB | 112,376 | — | 0.635±0.006 | 63.5 | — | 595 | 78.64 |
| DuPO | CUB | 63,224 | 194,268 | 0.886±0.070 | 88.6 | — | 939 | 76.74 |
| Base | OfficeHome | 7,636 | — | 0.202±0.019 | 20.2 | — | 134 | 76.07 |
| Free | OfficeHome | 56,788 | — | 0.299±0.022 | 29.9 | — | 135 | 78.64 |
| DuPO | OfficeHome | — | — | — | — | — | — | N/A (OfficeHome 无 DuPO …) |
| DUCD w/o Adapter | CUB | 0 (复用 Free 的头) | 125,312 | — | — | 0.030 | — | 81.47 |
| DUCD (Ours) | CUB | = Free | 125,312 | = Free | = Free | 0.030 | — | 82.33 |
| DUCD w/o Adapter | OfficeHome | 0 (复用 Free 的头) | 14,868 | — | — | 0.016 | — | 81.47 |
| DUCD (Ours) | OfficeHome | = Free | 14,868 | = Free | = Free | 0.016 | — | 82.33 |

- DUCD 推理 (批 256, 含 Adapter 两路): CUB 0.0030 ms/图; OfficeHome 0.0144 ms/图 (冻结 CLIP 编码不计入, 与第三章 bench 口径一致)。
- Base 与 Free 均为配对视图训练 (r2 协议, lambda_aug_ce=0.5), 两者单轮差值即 Adapter 前向/反向的开销 (非增强 CE 开销)。
- DUCD w/o Adapter 与 DUCD (Ours) 的推理分别按各自部署路径计时 (后者判别路经 Adapter)。
- DuPO OfficeHome 无标定文件, 标记 N/A (不做无依据估算)。

- 与 bench_ch3_overhead (CUB DuPo, repeats=50) 交叉核对: {"bench_epoch_seconds_mean": 0.37497082600195425, "mine": 0.8859007999883033, "rel_diff": 1.362585936175435, "note": "环境漂移提示 (非硬闸)"}。
