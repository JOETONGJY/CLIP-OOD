# 第三章 LADA 补充实验 · 最终报告

2026-12-20。任务：将第三章四方法对比（DDO / Language-ISDA / VisCov-ISDA / Hybrid-ISDA）按与既有数据集完全一致的预注册协议扩展到第五个源域数据集 LADA（Photo→Sculpture）。

## 一、任务范围

外审原定 129 run，实际执行 **66 run 精简矩阵**（经确认取消 Random-ISDA、Identity-ISDA、Warmup、DDO-L2、HybridRand-ISDA 五类臂）：

| 矩阵 | 配置 | run 数 |
|---|---|---|
| P4（DDO 7 剂量 + Language 5 强度） | 12 × 3 seeds | 36 |
| VisCov-ISDA 5 强度 | 5 × 3 seeds | 15 |
| Hybrid-ISDA 5 强度 | 5 × 3 seeds | 15 |
| **合计** | | **66，零失败** |

## 二、协议链（全部留痕可查）

1. **标定**（commit 01ecd15 代码态，20:21–20:29）：stage1c（ρ̄=0.1127, λ_lang=126.61）→ viscov（λ_vis=220.13）→ hybrid（λ_hyb=172.10）。
2. **训练** 66 run：全部 `--target_eval none / model_selection=final / epochs=100`，λ 由脚本从标定 json 现算注入。
3. **源域选参锁定**（fee840c / 1560407，先于一切目标域接触）：P4 ddo R_aug=1 / R_joint=1，lang R_aug=4 / R_joint=4；VisCov 1×/0.5×；Hybrid 2×/2×。
4. **目标域事后评估**（选锁提交之后）：P4 36 头（eval_heads_targets --p4 LADA）+ VisCov 15 头 + Hybrid 15 头；132 个 head/result SHA256 与选锁记录程序化全量核对一致。

协议备注：eval 工件内的 `selection_lock_commit` 记录的是评估时 HEAD（1560407），选锁文件的引入提交为 fee840c（P4）/ 1560407（VisCov、Hybrid）；两处选锁内容逐位一致。hybrid 的 target_eval 在本次补齐了 `selection_sha256` 字段（老数据集文件保持原样）。

## 三、LADA 结果（目标域 Sculpture，2162 样本，3 seeds 均值）

源域选参处的目标域 Acc（规则一 = 增强验证选参；规则二 = 0.5·clean+0.5·aug）：

| 方法 | 规则一 | 规则二 |
|---|---|---|
| DDO | 80.14 @α=1 | 80.14 @α=1 |
| Language | 79.91 @4× | 79.91 @4× |
| VisCov | **80.94** @1× | 80.17 @0.5× |
| Hybrid | **81.45** @2× | **81.45** @2× |

配对判读（逐种子，3 seeds）：

- **Hybrid 全面最优**：− Language +1.54 (3/3)、− VisCov +0.51 (3/3, 规则一) / +1.28 (3/3, 规则二)、− DDO +1.31 (3/3)。
- **VisCov > Language**：Δ(lang−vis) 规则一 −1.03 (0/3)、规则二 −0.26 (0/3)。
- **Language vs DDO 未过门槛**：两规则均 −0.23 (1/3)——LADA 是五数据集中语言椭球相对 DDO 唯一未显出优势的数据集（视觉协方差在其上更强）。
- 峰值（事后，分析用）：Hybrid 81.71 @4× > VisCov 81.78 @2×（两者峰值几乎持平）> Language 80.54 @8× > DDO 80.14 @α=1。

## 四、五数据集横向结论

详见 `01_五数据集汇总表.md` / `02_配对增益表.md`：

1. **Hybrid − Language：5 数据集 × 2 规则全部 3/3 正（10/10 格）**——混合椭球相对语言椭球的优势是全数据集稳定的。
2. **Hybrid − DDO：10/10 格为正**（其中 6 格 ≥ +1pp），混合椭球相对纯 DDO 的优势同样稳定。
3. **Hybrid − VisCov**：CUB (+0.70/+0.35) 与 LADA (+1.28/+0.51) 稳定正（LADA 规则二 3/3）；PACS/AWA2 小幅正 (2/3)；**LADV −0.10 (1/3)，Hybrid 未胜 VisCov**——LADV 上视觉协方差单臂已接近上限。
4. **VisCov − Language：10/10 格为正**——在 CUB/PACS/LADV/AWA2/LADA 全部数据集上，视觉协方差椭球优于语言椭球。
5. **Language vs DDO**：仅 CUB 规则二过门槛（+0.54, 3/3）；其余 9 格 ≤ +0.04 或为负。语言椭球作为独立方法的证据在五数据集尺度上不成立，其价值主要体现在与视觉协方差的混合中。

**主算法判断**：Hybrid-ISDA 是五数据集尺度上最稳健的方法（30 格配对 [3 对比 × 5 数据集 × 2 规则] 中 28 格为正，唯二例外均为 LADV 上对 VisCov 的 −0.10）；其相对各基线的平均增益约 +1pp 量级，LADA 是其优势最全面的数据集之一。

## 五、数据性质备注

- LADA 语言二阶矩秩 238/240（204 描述符 in 240 维空间）→ 混合椭球宽度 476 = 238+238（非 478）。详见 `07_审计报告.md` §三。

## 五b、补跑（2026-12-21）：DuPo-Rand 与 DDO-L2

应外审要求补齐表3 缺口两臂（+27 run，总 93 run，零失败）：

- **DuPo-Rand（同谱随机）**：15 run，λ 从标定 `arms.isda_rand.scan`（anchor 89.95）。目标域曲线峰值 78.45 @4×（中位数 77.94）。**G1（Language@4× − Rand@4×）= +2.08 (3/3)，过门槛**——语言椭球的方向信息在 LADA 为真实信号，不是谱效应。选参：R_aug=0.5× / R_joint=4×。
- **DDO-L2**：12 run，等压标定 α_1x=0.7416（ρ̄=0.1127 精确匹配，提交 ca68119）。目标域：a1 中位数 80.25，**S_val 选中 2× → 80.20**；峰值与 DDO@α=1（80.30）持平。选参：R_aug=2× / R_joint=2×。
- 表3 口径（S_val 选中强度、3 seeds 中位数）补齐两格：DDO-L2 = 80.20，DuPo-Rand = 77.94。补齐后 LADA 全列：CE-Only 77.01 < DuPo-Rand 77.94 < DuPo-L 79.93 < DuPo-V 80.16 < DDO-L2 80.20 < DDO 80.30 < **DuPo 81.64**。DuPo 仍为列最优。
- 选锁更新：`LADA_source_selection.json` 重算（ddo 1/1、lang 4/4 与原锁一致，新增 rand 0.5×/4×，提交 d635979）；`p4_l2_LADA_source_selection.json`（2×/2×，提交 4bb589b）。

## 六、交付物

| 文件 | 内容 |
|---|---|
| `01_五数据集汇总表.md` | 4 方法 × 5 数据集 × 2 规则选中处 acc + 事后峰值 |
| `02_配对增益表.md` | 5 组配对差 × 5 数据集 × 2 规则 |
| `03_LADA_方法对比.md` | LADA 单数据集曲线 + 判读 + 选锁链 |
| `summary_data.json` | 机器可读聚合（含全部输入文件指针） |
| `06_run清单.json` | 66 run SHA256 清单（生成脚本 `build_run_manifest.py`，重跑逐字节复现） |
| `07_审计报告.md` | 五维审计 28 项 + 4 条确认发现与处置 |
| 本文件 | 最终报告 |

上游产物（均在 git 内）：
- 标定：`Stage1C-Radius/stage1c_calibration_LADA.json`、`VisCov-ISDA/calibration_LADA.json`、`Hybrid-ISDA/calibration_LADA.json`
- 选锁：`P4-CrossDataset/LADA_source_selection.json`、`VisCov-ISDA/source_selection_LADA.json`、`Hybrid-ISDA/source_selection_LADA.json`
- 评估与报告：`P4-CrossDataset/LADA_target_eval.json` + `LADA_final_report.{json,md}`、`{VisCov,Hybrid}-ISDA/target_eval_LADA.json` + `report_LADA.{json,md}`
- 汇总（含 LADA 行）：`{VisCov,Hybrid}-ISDA/summary.md`
- 训练逐 run：`logs/results/LADA_*.json`（66 份本矩阵 run + 历史遗留）

## 七、审计结论

五维审计 28 项：24 项 PASS，4 条元数据/留痕发现全部确认属实并已处置（hybrid target_eval 补 selection_sha256、秩/宽度补记、清单脚本入库、selection_lock_commit 语义补记）。**无数字性错误**；AWA2/LADV/PACS/CUB 既有报告逐字节未受影响。
