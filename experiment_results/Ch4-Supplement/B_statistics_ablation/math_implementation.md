# Task B 前置: DUCD 二阶统计的实际数学实现审查

2026-12-23。逐行对照 `model/reference_head.py` / `model/joint_readout.py` / `model/concept_metric.py`
与调用方 `run_joint_readout.evaluate`（reference 分支，control='paired'）。本文档是 Task B 消融
脚本 (`ch4_supp_b_statistics.py`) 的实现基准，也供独立审查员对照。

## 1. 两路输入的构造（逐行对应代码）

设数据集缓存 `cache/{ds}_train_aug.pt`：clean_feats + 7 个增强视图（插入序 = AUGS 原始顺序），
划分 train_core（拟合）/ heldout_val（源域评估）。检查点 = `{ds}_I7ddo_r2_seed{s}_final.pth`。

- 原始概念：`r_t = normalize(f_t) @ E.T`（f_t 为第 t 个视图的 L2 归一化 CLIP 特征，E 为概念文本嵌入）
- 适配概念：`c_t = project(f_t) = Adapter(normalize(f_t))[0] @ E.T`（Free Adapter r=32, W_up 零初始化；
  **Adapter 输出不再做 L2 归一化** —— `ProtectedLowRankAdapter.forward` 原样返回 z_inv + r，
  与式(2) "适配特征相加后没有再做 L2 归一化"一致）

**角度路（原始分支）** 在 `JointReadout(raw, raw, y, "raw")` 内构造（mode='raw'，单块）：

```
m_A = mean(r_0[train_core], dim=0)                    # 仅干净训练样本的均值
u_t = normalize(r_t - m_A)                            # 全部视图（t=0..V）同用这一个均值
```

**距离路（适配分支）** 不做任何中心化/归一化，直接用 `c_t`（`ConceptMetric.fit` 内部）。

## 2. 角度路的统计量（`JointReadout.__init__` + `.head(angular=True)`）

```
μ_A    = 类均值(u_0)                       # 只用干净训练样本; control='paired' 时 mu=self.mu
S_A    = Σ_i (u_0,i − μ_A[y_i])(·)ᵀ        # 类内散布（干净样本残差）
D_A    = Σ_{t=1..V} Σ_i (u_t,i − u_0,i)(·)ᵀ  # 增强变化统计（未中心化二阶矩, 全部 7 视图）
M_A    = S_A/τ(S_A) + D_A/τ(D_A) + (λ_A/K)·I     # τ(B)=max(tr(B),1e-10); λ_A = strength = 0.01
w_A    = solve(M_A, μ_Aᵀ)ᵀ
score_A(x) = (w_Aᵀx) / sqrt(max(μ_Aᵀw_A, 1e-10))      # 白化余弦, 省去对所有类相同的查询长度
```

实现细节（`JointReadout.head`）：正则以 `m.diagonal().add_(strength / K)` 施加（等价于 (λ/K)·I 加在
组装后的矩阵上）；`angular=True` 时 w 除以 `sqrt(norm2)` 且偏置置零，`norm2 = (w·μ_A).sum(1)`。

## 3. 距离路的统计量（`ConceptMetric.fit(..., mode='paired')`）

```
μ_D    = 类均值(c_0)
S_D    = Σ_i (c_0,i − μ_D[y_i])(·)ᵀ,  再除以 τ(S_D)        # τ(B)=max(tr(B),1e-10)
D_D    = Σ_{t=1..V} Σ_i (c_t,i − c_0,i)(·)ᵀ, 再除以 τ(D_D)  # 迹归一
M_D    = S_D/tr + D_D/tr                       # 组装（reg 在求解时另加）
w_D    = solve(M_D + I/K, μ_Dᵀ)ᵀ               # λ_D = 1（以 I/K 形式加入）
b_D    = −½ (μ_D · w_D)                        # 负平方马氏距离展开的类别偏置
score_D(x) = w_Dᵀx + b_D
```

注意：`ConceptMetric.fit` 的 `mode='paired'` 正是把 S 与 D **各自迹归一到 1 后相加**；
`mode='lda'` 只有 S；`mode='centroid'` 只有 μ（欧氏中心）。距离路的正则与角度路的
`strength/K` 是同一数学角色，但数值不同（λ_A=0.01 vs λ_D=1）——这是正式配置的既有事实，
消融时逐分支保持各自的 λ 不变。

## 4. 融合（`ReferenceHead.forward`）

```
s_o = unit_scores(score_A(r))     # unit_scores: 逐样本减类别均值、L2 归一
s_a = unit_scores(score_D(c))
X3  = s_o + s_a                   # 等权融合（α=0.5）
```

## 5. 尺度不变性引理（消融设计的合法性依据）

**引理**：对任一分支，M → cM（c>0 全局缩放）不改变该分支的 argmax 预测，也不改变融合预测。

证明：w = M⁻¹μ → w/c。角度路分数 = (wᵀx)/√(μᵀw) → (1/c)/(1/√c) = 1/√c 倍，逐样本对全部
类别是同一常数，`unit_scores`（减均值 + L2）将其消去。距离路分数 wᵀx + b（b = −½μᵀw）→ 全部
除以 c，同样被 `unit_scores` 消去。∎

推论：各消融变体之间**整体尺度不进入比较**；唯一需要控制的尺度量是**统计部分相对正则项的
权重**（λ/K 相对统计部分迹的比例）。因此 Task B 的变体把"统计部分"统一迹归一到 **2**
（与完整 Ŝ+D̂ 同迹）：引理保证给定"统计:正则比例"后整体尺度不改变预测，迹归一的作用是
使所有变体（含 B4）的该比例与正式 DUCD 严格一致，从而变体间唯一自由变量 = 统计矩阵的
方向结构。

边界：引理在数值保护项（迹与 norm2 的 1e-10 钳位、F.normalize 的 1e-12 eps）不绑定的实际
范围内成立；Task B 全部变体统计迹=2、量级 O(1)，远离该边界。

## 6. 消融变体定义（每分支独立套用同一变体；两路同时消融）

记每分支的迹归一统计部分 `Σ̂ = S/tr(S) + D/tr(D)`（迹 = 2）。各变体的**统计部分**：
定义 `Σ_var` 并将整体迹归一到 2（B3 的 diag 天然保持迹 2，无需重归一）：

| 编号 | 名称 | 统计部分 Σ_var（迹=2） | 说明 |
|---|---|---|---|
| B0 | Identity | `2·(I/K)` | 尺度匹配单位矩阵（同迹、条件数 1）；等价于各分支退化为白化余弦/欧氏中心 |
| B1 | Within Only | `2·(S/tr(S))` | 只保留类内散布（去掉增强变化 D） |
| B2 | Augmentation Only | `2·(D/tr(D))` | 只保留增强变化统计（去掉类内散布 S） |
| B3 | Diagonal | `diag(Σ̂)` | 保留两类统计信息但去掉概念间非对角相关（迹自动=2） |
| B4 | Full DUCD | `Σ̂` | 完整二阶统计（= 正式方法） |
| B5 | Spectrum-matched Random | `Q Λ Qᵀ`，Λ = eig(Σ̂_B4)（B4 的迹=2 统计部分），Q = 随机正交基 | 同谱随机对照（DuPO-Rand 思想）：统计部分特征值全保留、方向全随机；3 个独立随机化种子 |

每分支的完整矩阵与求解：
- 角度路：`M = Σ_var + (λ_A/K)·I`（λ_A=0.01），`w = solve(M, μ_Aᵀ)ᵀ`，分数 = 白化余弦（同 §2）。
- 距离路：`M = Σ_var`，`w = solve(M + I/K, μ_Dᵀ)ᵀ`（λ_D=1），偏置 −½μᵀw（同 §3）。
- B5 的随机基：`torch.Generator().manual_seed(rand_seed)` 生成 K×K 随机矩阵后 QR；
  `rand_seed ∈ {101, 202, 303}`，与训练 seed 独立并单独记录。Σ̂_B4 对称，用 `torch.linalg.eigh`
  分解；Q Λ Qᵀ 自动对称。B5 的**完整矩阵**照常套用每分支配方（角度 = QΛQᵀ + (λ_A/K)·I；
  距离 = solve(QΛQᵀ + I/K)）—— 由于各向同性正则 (λ/K)·I 与任意正交基可交换，M_B5 的完整谱
  与 M_B4 严格相同，脚本内置谱一致性断言（eig 最大相对偏差 < 1e-9）。
  **注意 Λ 必须取自统计部分 Σ̂_B4（迹=2），不得取自已含正则的完整 M_B4，否则正则被计入两次。**

融合、输入构造、检查点、划分、目标域与正式 DUCD 完全一致。

## 7. 等价性断言（脚本内置，任何一条失败即中止不写产物）

0. **概念构造断言**：B 脚本直接复用 `run_ch4_candidates.projectors`（官方 Adapter 还原）与
   `normalize(f) @ E.T`（同 evaluate 的 pair()）构造两路概念；另断言自算的角路中心
   （raw_0[train_core].mean(0)）与官方 `ReferenceHead.center` 逐位一致（防概念构造漂移）。
1. **B4 ≡ 官方 DUCD**：同一 (ds, seed) 下，先拟合官方 `ReferenceHead(control='paired')`，再用本
   脚本的 B4 路径组装两路矩阵。B4 的组装**逐算子复刻官方实现**（within/change 的视图累加顺序、
   迹归一 clamp、`m.diagonal().add_(strength/K)`、`torch.linalg.solve`、角度路 `w/norm2.sqrt()`），
   因此断言保持逐位：角度路/距离路 argmax 逐位相同 + 融合后 argmax 逐位相同；另记录逐样本融合
   分数的最大绝对差（预期 <1e-6，写入产物供审计，不为它设硬闸）。B0–B3/B5 是新组装路径，
   不适用逐位断言（它们本来就应该与 B4 不同）。
2. **非有限值守卫**：全部得分 `torch.isfinite`；solve 失败（奇异）**即中止**（响亮失败，
   不产生部分产物；无静默回退路径）。
3. **确定性方法计数**：B0–B4 不含随机性 → 同一 (ds, 各 rand_seed 不适用) 下 5 个训练 seed 的
   方法值仅因检查点不同而不同（I7ddo 适配器随 seed 变化，故 B0–B4 仍是训练量，5 seeds 各计一次）；
   B5 另有随机化种子维度（3 个），逐 rand_seed 单独记录。
4. 条件数：每分支每变体记录 `cond(M)`（float64），供 Task E 与数值稳定性检查复用。

## 8. 尺度与混杂控制说明（写进报告的边界）

- 两路得分均经 `unit_scores`，**整体尺度不影响预测**（§5 引理）→ 变体间差异全部来自方向结构。
- B1/B2 保留的统计项与 B4 中该项**完全相同**（先各自迹归一），因此"去掉另一项"是干净的减法。
- B3 的 diag 不改变各分量的迹（对角元之和 = 全矩阵迹）→ 与 B4 同迹，天然受控。
- B5 改变的是"真实方向 → 随机方向"，特征值（含正则引起的部分）逐个保留 —— 与第三章 DuPO-Rand
  （同谱随机椭球）同一对照逻辑。
- 消融同时作用于两路（角度+距离），这是"二阶统计建模"作为整体的单变量控制；分支级拆解
  （只消融距离路）留作可选补充，不在本轮核心矩阵中。
- 不预设 B4 最优；负结果如实报告。
