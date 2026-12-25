# Ch4-Supplement 盘点报告 (任务书 §2.2)

2026-12-24。五路只读盘点（检查点 / 缓存 / DUCD 结果 JSON / 外审文档 / 第三章 DuPO 口径），
由工作流 `ch4-supplement-inventory` 完成。结论先行：**所有补充实验均为特征级评估，零重训**
（唯一的"训练"是 Task C 中 ldc/cbm 等 24-epoch 轻量头拟合，仍属特征级）。

## 1. 检查点与运行记录（结论：66/66 齐全，零缺口）

- 6 数据集 (CUB/PACS/LADV/AWA2/LADA/OfficeHome) × 2 臂 (I0/I7ddo) × seeds 1–5 = 60 组全部
  `status=completed, completed_epochs=100`，`checkpoints/*_final.pth` 与 `logs/heads/*.pt` 齐全。
- DomainNet 2 臂 × seeds 1–3 = 6 组齐全。
- checkpoints/ 下含 r2 的文件共 144 个（含 I1/I2/I5 等其它 r2 臂）。

## 2. 缓存（结论：本轮全部所需缓存齐全）

- 7 数据集 × {train, train_aug(+meta), source_test, target_test} 全在。
- PACS cartoon/sketch、OfficeHome Clipart/Product 的 metric 目标域缓存全在（Task A/B/C/D 依赖）。
- randconv 缓存缺 OfficeHome/DomainNet —— 本轮六项任务不用 randconv，不影响。
- DomainNet meta: n=120906, train_core 96723 / heldout 24183, sha256=68d92005…, OSError 跳行 0。

## 3. 已有结果 JSON 的可复用性矩阵

| 文件 | 方法 | ds × seeds | 对本轮任务的用途 |
|---|---|---|---|
| reference_summary.json | 26 变体（含 free/x1/paired_* /clean_* /pooled_*） | 6 × 5 | Task A 三锚点（α=1/0.5/0 ≡ paired_angle/paired_free/paired_disc）；repro 闸门的比对权威 |
| reference_controls.json / reference_eval_all.json | 26/17 变体逐 split | 6 × 5 | 逐 split 底账（audit_reference_head 已断言两者逐位一致） |
| joint_eval_all.json | JointReadout 网格 20 变体 | 6 × 5 | Task E 参考（λ=strength 扫描的源域证据；无 target） |
| joint_src123.json | 32 变体 | 6 × 3 源域 | 筛选史参考 |
| ch4_compare_v1.json + glm_a_s45.json | proto 8 头 + metric/lda/pooled/base | 6 × (3+2)=5 | **Task C 直接复用**（codex_ch4_five 为其官方 5-seed 汇总） |
| ch4_candidates_v1.json | ridge/relu/dsal/proker/kernel/ldc/cbm | 6 × 2臂 × 3 | Task C 需**补 seeds 4–5**（24-epoch 轻量拟合） |
| concept_metric_v1(+pacs/officehome_extra) | centroid/lda/paired/unpaired/pooled (±_alone) | 6 × 2臂 × 3(+extra) | Task C 的 C1/C4 对照 + Task B 的 mode 对照参考 |
| glm_x3_branch/domainnet/c_geometry/d_intervene.json | 机制/域对/几何/干预 | 见文档 | Task D 的已有基线（缺口见 §5） |

注意：所有 JSON 只存融合后精度标量，**两路标准化得分 s_o/s_a 未持久化** → Task A 中间 α
必须新算（特征级，检查点齐全，单次拟合后 11 个 α 后处理）。

## 4. Task 分派结论（已完成盘点 → 直接执行）

| 任务 | 复用 | 需新跑 |
|---|---|---|
| 复现闸门 §3.4 | 全部输入 | repro 脚本（已写，待审查） |
| A 融合权重 | α=0/0.5/1 锚点值（校验用） | 30 次单拟合 × 11 α 后处理 |
| B 统计消融 | B4=正式方法（已有）；B1 近似对照=lda 头（口径需按 math doc 对齐） | B0/B2/B3/B5 全新（特征级拟合 + 断言 B4≡官方） |
| C 分类头 | C0/C2/C4/C5/C8 及 proto 家族 5-seed 已有 | ridge/dsal/proker/ldc/cbm 补 seeds 4–5；C6 concat-ridge、C7 dual-ridge 全新 |
| D 解释性 | glm_d_intervene 的干预定义/随机对照协议可复用 | K∈{1,5,10,20} 全缺；Base/Free/DUCD w/o Adapter/DUCD (Ours) 四头全缺；D1 语义保持指标全缺；D3 案例导出全缺 |
| E 正则敏感 | joint_src123 的 strength 网格（源域、seeds 1–3） | 六数据集 5-seed 正式扫描（特征级） |
| F 成本 | — | CUB/OfficeHome 计时（零训练会话构建 + 拟合 + 推理） |

## 5. 文档结论与边界（详见 doc/GPT/ 各报告）

- **PACS I0 seed4/5 −7pp 裁决**：根因=初始线性分类层（2×2×2 交叉 + 换初值实验 seed4/5
  +7.475/+7.602 恢复）；官方处理=保留原五种子成绩、诊断性成绩不入正式表、无需重训。
- **GLM_D 缺口**：已做 K∈{16,32,64}、头 {base,metric,within_mean}、随机对照 20 次(seed42)、
  CUB seed1 only；与本轮需求（K∈{1,5,10,20}、四头、D1/D3）完全不相交。
- **DUCD 数学**（式 9）：M_b = S/τ(S) + D/τ(D) + (λ_b/K)I，λ_A=0.01 / λ_D=1；verify_x3_math 93/93。
- **禁止主张清单**（写报告时逐条遵守）：不宣称首次提出融合/GDA/Adapter；不宣称语义解释性提高；
  不把收益单独归因于精确配对（82.32≈82.33）；30 配对非 30 独立任务；Free 收益表述限定
  "平均有效、部分域对中性/负"；诊断性换初值成绩不入正式表。

## 6. 第三章 DuPO 口径（供 5.1 统一主表）

- unified_main.md（3 种子均值±std，R_joint 选参）与任务书预期**逐格一致**：
  DuPo CUB 57.93 / PACS 88.10 / LADV 68.79 / AWA2 87.42 / LADA 81.45 / 平均 76.74。
  另 7 行已提取（CE-Only 72.43 / DDO 75.49 / DDO-L2 75.47 / DuPo-L 75.38 / DuPo-V 76.26 /
  Random-ISDA 72.57 / DuPo-Rand 75.99）。
- 基线行（CLIP-ZS/CLIP-LP/PCBM/PCBM+DDO/LaBo/LaBo+DDO）在论文表 3 全部为 **LanCE 文献[13]
  引用点值**（无本地复现），OfficeHome 列缺失。
- **两个口径裁决记录**（拼主表时处理）：① 论文表3 口径（中位数/单 seed 最优、S_val 选参）与
  unified 口径（均值、R_joint）数值系统性不同 → 按 5.1 要求统一主表用 unified 口径并全文一致；
  ② 表3 的 LaBo+DDO PACS=89.90 与 Ch4 引用的 LanCE 原文 PACS=89.75 存在转抄差异 → 拼表前回
  LanCE 原文核对，主表暂以 Ch4 文档已核实的 89.75 为准并标注。
