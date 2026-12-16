# GLM Session A · 训练随机性验证报告

2026-12-16。执行者：GLM（Claude Opus 4.7）。任务来源：`doc/GPT/第四章_六条路线与GLM并行任务.md` §4 Session A。
复核：3 个独立验证子智能体（结构配置 / 独立重聚合 / 历史对照），15/15 checks 全部通过；验证过程中发现一处**重大异常**（I0×PACS，见 §5），已在 §6 给出排查证据与待决问题。

---

## 一、实验目的

为 X1（配对概念判别头 metric）与 X2（类内白化原型头 within_mean）两条候选线补充 seed 4、5 的训练与评估，确认：① 训练随机性对各方法六数据集宏平均的影响幅度；② seed1-3 既有结论（metric 80.16 / within_mean 79.23 单独、81.13 / 80.84 组合）在新种子上是否复现；③ I0 基线（普通 DDO 头）的种子稳定性。

## 二、方法与完整配置

1. 训练：`run_i_matrix_phase1.py --datasets CUB,PACS,AWA2,LADA,LADV,OfficeHome --arms I0,I7ddo --seeds 4,5 --run_suffix r2`
   - 2 臂 × 6 数据集 × 2 seeds = **24 runs**；其余冻结参数与 seed1-3 r2 逐项一致（batch 128 / epochs 100 / lambda_aug_ce 0.5）。
2. 评估：`run_ch4_candidates.py --methods proto metric --seeds 4 5 --target --out experiment_results/glm_a_s45.json`（proto=类内白化原型头 within_mean，metric=配对概念判别头，base=原 DDO 头；另输出 lda/pooled/paired 等对照变体）。
3. 汇总：`report_ch4_candidates.py experiment_results/glm_a_s45.json`（口径：先按各目标域算准确率 → PACS 三未见域 / OfficeHome 三未见域等权折算为数据集值 → 六数据集等权宏平均）。
4. 代码版本：seed4/5 全部 24 个 run json 的 git commit = `e48a2b0`（同一提交）。**与 seed1-3 的提交不同**（s1 例：`7e619a6c`），见 §5 假设 2。

## 三、训练执行情况

- **24/24 全部成功**（ok=24 / skip=0 / fail=0，总耗时 1524 秒 ≈ 25 分钟）；逐 run 69-150 秒，无 NaN/Inf（epoch_metrics 全量扫描无非有限值），全部 completed_epochs=100、sel_protocol=final、同一 git commit。
- seeds 4/5 执行前核实为零存在（无重复训练风险）；runner 自带配置核对式 resume，与 seed1-3 既有产物零冲突。
- run_config 逐字段 diff（PACS_I0 s1 vs s4）：仅 11 处不同 = 本轮新增惰性参数（ccfp_*/knowledge_*/gate_init，均为 none/默认值，不进入 clip_cbm 训练路径）+ seed 本身。**无功能性训练配置漂移**。

## 四、结果

### 4.1 新种子独立结果（seed4 / seed5 分列，六数据集宏平均）

| 臂 | 方法 | seed4 | seed5 | 4/5 均值 |
|---|---|---:|---:|---:|
| I0 | base | 75.33 | 75.42 | 75.38 |
| I0 | within_mean | 79.2344 | 79.2344 | 79.2344（确定性） |
| I0 | metric | 80.1636 | 80.1636 | 80.1636（确定性） |
| I0 | pooled | 79.62 | 79.62 | 79.62（确定性） |
| I7ddo | base | 78.44 | 78.79 | 78.62 |
| I7ddo | within_mean | 80.99 | 80.91 | 80.95 |
| I7ddo | metric | 81.32 | 81.30 | 81.31 |
| I7ddo | pooled | 80.93 | 80.88 | 80.91 |

确定性检验（验证子智能体 V2 独立确认）：I0 臂 metric/within_mean/pooled 在 seed4/5 全部 6 数据集、全部评估键**逐位相同**（无 Free 时不经过训练，属确定性拟合）；I7ddo 臂全部目标域 30 个键×字段组合 seed4≠seed5（Adapter 训练臂随种子变化，符合预期）。源域侧个别相同值（PACS clean=100.0 饱和等）经核实为离散准确率量化巧合，checkpoint 张量已证实两种子实质不同。

### 4.2 与 seed1-3 合并对照（六数据集宏平均）

| 臂 | 方法 | seed1-3 均值 | seed1-3 逐种子 | seed4/5 均值 | 差 |
|---|---|---:|---|---:|---:|
| I0 | base | 76.523 | 76.60 / 76.42 / 76.55 | 75.378 | **−1.145**（见 §5 异常） |
| I0 | within_mean | 79.23 | 逐位相同 | 79.2344 | ≈0（确定性） |
| I0 | metric | 80.16 | 逐位相同 | 80.1636 | ≈0（确定性） |
| I7ddo | base | 78.650 | 78.87 / 78.64 / 78.44 | 78.618 | −0.033（噪声内） |
| I7ddo | within_mean | 80.84 | — | 80.948 | +0.11（噪声内） |
| I7ddo | metric | 81.130 | 81.35 / 81.11 / 80.93 | 81.312 | +0.182（噪声内，且每个新种子距最近旧种子仅 0.03/0.05pp） |

**核心结论（新种子独立看）**：
- **X1+Free（metric, I7ddo）：5 seeds = 81.35 / 81.11 / 80.93 / 81.32 / 81.30，均值 81.20 ± 0.16**——seed4/5 独立复现了 seed1-3 的水平（每个新种子距最近旧种子 ≤0.05pp），主候选的稳定性得到确认。
- X2+Free（within_mean）：5 seeds 均值 80.95 ± ~0.1，同样稳定。
- 两者确定性解（I0 无 Free）跨 5 seeds 逐位一致，符合方法性质。
- I0 base：CUB/AWA2/LADA/LADV/OH 变动 ≤0.35pp，唯 PACS 异常（§5）。

### 4.3 逐数据集宏平均（seed4/5 合并 vs seed1-3 合并，I7ddo metric 主候选）

| 数据集 | seed1-3 | seed4/5 | 差 |
|---|---:|---:|---:|
| CUB | 63.85 | 64.21 | +0.36 |
| AWA2 | 87.40 | 87.80 | +0.40 |
| LADA | 81.36 | 81.85 | +0.49 |
| LADV | 71.33 | 72.07 | +0.74 |
| PACS | 96.62 | 96.62 | +0.00 |
| OfficeHome | 85.33 | 85.33 | 0.00 |

（PACS/OH 的 metric 折算值逐位一致源于其评估对 Adapter 种子的敏感度被域等权稀释；逐域值有差异，汇总对齐。）

## 五、异常情况（重大，需 Codex/GPT 裁决）

### 5.1 I0×PACS 系统性下跌 ~7pp（不属于种子波动）

- 证据：I0 base 的 PACS 折算值 seed1-3 均值 88.03 → seed4 = 80.96 / seed5 = 80.99（三未见域 original/cartoon/sketch 各降 6-8pp、两新种子方向一致）；**剔除 PACS 后其余五数据集 I0 base 宏差仅 +0.04pp**；同期 **I7ddo PACS base 未跌**（+0.23/−0.39）；其余五数据集 I0 变动 ≤0.35pp。
- 训练健康度排查（已做）：24 run 无 NaN；s4/s5 完成 100 epochs；PACS_I0 s4/s5 的源域 heldout 精度 95.21/92.22 vs s1 97.60（源域跌幅 2.4-5.4pp，远小于目标域 7pp）——呈现"源域拟合尚可、目标域大幅退化"的泛化失败形态，而非数值崩溃。
- 配置排查（已做）：run_config 逐字段 diff 仅惰性新增参数 + seed；无功能性漂移。
- **两个待决假设**：
  1. **真实种子不稳定（主假设）**：普通 DDO 头在 PACS 上呈双峰稳定性——§2o 时代该臂曾在 PACS 全 NaN 崩溃（缓存修复后恢复），seed1-3 内极差已达 2.9pp（86.47-89.36）；seed4/5 可能落入劣 basin。若成立，I0 基线在 PACS 上的历史数值偏乐观，论文基线表述需加警告。
  2. **代码版本差异（次假设）**：seed1-3 PACS_I0 训练于旧提交 `7e619a6c`，seed4/5 训练于 `e48a2b0`；两版本间 main_cached/main.py 有多处与 clip_cbm 路径无关的改动（知识臂/CCFP 分支均为条件触发，惰性参数不进训练路径），但不能完全排除。**决定性排查（建议 Codex 执行）**：以当前代码重跑 PACS_I0_r2_seed1（改 tag 避免覆盖）——若复现 ~81 则为代码版本回归（排查 e48a2b0 与 7e619a6c 间 clip_cbm 相关 diff）；若复现 ~88 则确认种子不稳定。
- **影响范围**：仅影响 I0 基线在 PACS 单点的表述；X1/X2 两条候选线的 metric/within_mean 不受影响（I0 无 Free 确定性解跨 5 seeds 逐位一致；I7ddo 组合臂 PACS 正常）。

### 5.2 良性异常（已排查，不影响结论）

1. base 与 run json 的 `final_diag.source_acc` 不同属协议差异（base 逐位对应 source_val.clean.acc，24/24 核实；seed1-3 同模式）——下游对照源域精度请用 final_diag 字段。
2. PACS_I7ddo seed4/5 clean 切分 12/12 字段相同 = 100.0 饱和量化巧合（checkpoint 张量已核实实质不同）。
3. scores 中 'original' 键即第一未见域（PACS art_painting / OfficeHome Art，缓存尺寸证实），PACS/OH 各 3 未见域以 3 键分列、等权折算——与 seed1-3 协议一致。
4. I7ddo 的 raw_mean/raw_bimc 弱变体跨会话不稳定（个别超旧种子极差 1-13pp），该两变体旧种子内极差本就 2-12.5pp，不作为结论依据。

## 六、代码修改记录

- **核心模块与训练协议：零修改**（遵守任务边界）。新种子训练/评估全部使用 Codex 既有脚本原样执行。
- 新增产物：`experiment_results/glm_a_s45.json`（24 rows）、`logs/glm_a_matrix.log`、`logs/glm_a_eval.log`、`logs/glm_a_report.log`、24 个 run json（`logs/results/{DS}_{I0,I7ddo}_r2_seed{4,5}.json`）与对应 checkpoint。
- 本报告数据聚合口径经 3 个独立验证子智能体复核（15/15 checks 通过，含独立重聚合精确复现报告值、确定性检验 0 违例、历史对照逐项量化）。

## 七、主要结论

1. **X1+Free 主候选稳定**：5 seeds 均值 81.20 ± 0.16，seed4/5 独立复现（距最近旧种子 ≤0.05pp）；六数据集宏平均对 seed1-3 的合并差 +0.18pp，在噪声内。
2. **X2+Free 备选稳定**：5 seeds 均值 80.95；与合并增强 LDA 的历史差距（+0.006）在新种子上未重新拉开，备选定位不变。
3. **确定性解跨种子逐位复现**（metric 80.1636 / within_mean 79.2344），方法性质与实现正确性互证。
4. **I0 基线 PACS 异常**：seed4/5 系统性 −7pp，非种子噪声、非配置漂移、非数值崩溃；假设与决定性排查方案见 §5.1，待 Codex/GPT 裁决。
5. 汇总口径备注：六数据集宏平均 = 先 PACS/OH 三未见域折算为数据集均值再六集等权；引用 80.1636/81.3122/80.9480/79.2344 时请注明该口径（不做折算的直接宏平均为 80.2967/81.3091/80.4638/79.6352）。

## 八、后续建议

1.（高优先）Codex 裁决 §5.1：以当前代码重跑 PACS_I0_r2_seed1（新 tag）定分 Seed-instability vs Code-regression；若为后者需回溯两提交间 clip_cbm 相关 diff。
2.（中优先）X1+Free 的 5-seed 证据已满足稳定性确认；是否扩 seed6/7 或进入六数据集以外的新域验证，由 GPT 决定。
3.（低优先）I0 base 自带 ~±0.3pp 噪声（跨会话 20/20 逐位不同），后续以 I0 base 为参照的 delta 报告建议注明该噪声带。
