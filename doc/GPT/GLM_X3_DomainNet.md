# GLM DUCD Session A · DomainNet 独立验证报告

2026-12-16。执行者：GLM。任务来源：`doc/GPT/第四章_X3双路概念判别头与GLM任务.md` §5 Session A。
域对：**DomainNet Real → Painting**（单目标域，不与 LanCE 多目标平均直接比较）。
复核：缓存经 `confirm_reference_domainnet.py --check` 校验（标注逐条一致、345 类、7 视图、特征形状/范数/有限性全过）；x3 确定性解三种子逐位一致（实现正确性互证）。

---

## 一、执行摘要

| 阶段 | 结果 |
|---|---|
| 增强缓存构建 | 120906 图 × 8 视图 = **967,248 次 ViT-L 编码**，glm_x3_cache_resume.py 分块续跑封装（3 审查员修复 1 high + 5 中低后运行），零 OSError，14086 秒（3.9h），原子落盘 + meta 含 git/cache_sha256/skip 索引 |
| `--check` 数据校验 | train_core 96723 / heldout 24183，标注逐条一致 ✓ |
| 训练矩阵 | I0 / I7ddo × 3 seeds，6/6 成功（13784 秒 ≈ 3.8h；I0 ~37 min/run，I7ddo ~38-43 min/run），零失败 |
| 五臂评估 | `experiment_results/glm_x3_domainnet.json` |

## 二、五臂结果（Painting 目标域，逐 seed）

| 臂 | seed1 | seed2 | seed3 | 均值 |
|---|---:|---:|---:|---:|
| base（I0，DDO 原头） | 69.73 | 69.63 | 69.62 | **69.66** |
| free（I7ddo，Free+原头） | 66.11 | 66.81 | 66.17 | **66.36** |
| x3（双路判别头，确定性） | 72.65 | 72.65 | 72.65 | **72.65** |
| x1_free（Free+X1） | 70.62 | 70.61 | 70.53 | **70.59** |
| **x3_free（DUCD (Ours)）** | 72.55 | 72.54 | 72.62 | **72.57** |
| source_clean（各臂源域 heldout，参照） | 89.5-90.8 | 同左 | 同左 | — |

**配对差（逐 seed，x3_free 相对）**：
- x3_free − free：**+6.44 / +5.74 / +6.45（均值 +6.21pp）**
- x3_free − base：+2.82 / +2.92 / +3.00（均值 **+2.91pp**）
- x3_free − x3：−0.11 / −0.11 / −0.04（均值 **−0.08pp**）
- free − base：−3.62 / −2.82 / −3.45（均值 **−3.30pp**）

## 三、发现（按重要性）

1. **Free Adapter 在 DomainNet 上为负迁移**：Free 比原头低 **3.30pp**（66.36 vs 69.66，三个种子方向一致）——这是首个 Free 单独使用明显失败的域对。
2. **DUCD 完全挽救该负迁移**：DUCD (Ours) 相对 Free **+6.21pp**（三个种子 +5.74~+6.45），且反超 base +2.91pp——双路判别头在"Free 失效"的域上提供了最大幅度的修复。
3. **DUCD 确定性解单独即超全部训练臂**：72.65 > base 69.66（+2.99）、> free 66.36（+6.29）——无需任何训练的分类头战胜了 100 epochs 训练的对照。
4. **Free 对 DUCD 的边际贡献在 DomainNet 为中性**（−0.08pp，种子内波动 ±0.04）——与 PACS（+1.78）形成对照：Free 的边际贡献是数据集相关的，六集平均（+0.87）主要由部分数据集贡献。
5. source_clean 一栏：base ≈ 90.8、free ≈ 90.4（略低）、x3 ≈ 89.5（确定性）——源域端差异远小于目标域端，排除"某臂源域没训好"的解释；差异来自目标域泛化行为本身。

## 四、与六数据集结果的关系（给论文叙事的输入）

- DomainNet 为"Free 失效、DUCD 修复"提供了独立域对证据，与六数据集的 30 配对全正互补；
- 但 Free 的边际贡献呈现数据集依赖（DomainNet −0.08 vs PACS +1.78），论文中 Free 的贡献表述建议限定为"平均有效、部分域对中性/负"；
- 原文对照不可用（DomainNet 不在 LanCE 表 1 域对内），本地四臂对照即为归因依据。

## 五、边界

- 单目标域（Painting），不与 LanCE 多目标平均比较；单源域对，未覆盖 Real → Clipart 等其他域对；
- 3 seeds（协议内），x3_free 的种子极差 0.10pp；
- 评估器 `confirm_reference_domainnet.py` 为 Codex 实现，GLM 未改动（仅按任务文档调用）。

## 六、产物

- `experiment_results/glm_x3_domainnet.json`（五臂 × 3 seeds 逐域值）
- `cache/DomainNet_train_aug.pt` + `_meta.json`（120906 图 × 8 视图；meta 含 git、cache_sha256=68d92005…、skipped_oserror=0）
- `logs/glm_x3_cache.log`、`logs/glm_x3_domainnet_train.log`、`logs/glm_x3_domainnet_eval.log`、24 个训练期日志 `logs/i_matrix_DomainNet_*.log`
- 6 个 run json：`logs/results/DomainNet_{I0,I7ddo}_r2_seed{1,2,3}.json`
- 封装脚本：`glm_x3_cache_resume.py`（分块续跑，经 3 审查员修复后运行）
