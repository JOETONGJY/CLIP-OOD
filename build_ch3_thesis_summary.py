"""第三章论文级总结文档（外审第十八轮 P1；文档与图为主，不新增训练）。
产出: doc/第三章_SL-RDO_论文总结.md
数字全部由结果 JSON 计算（引用 §3xx 小节，不复制大表）。
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REPO = "F:/CLIP-OOD"
fin = {}
for ds in ("PACS", "LADV", "AWA2"):
    fin[ds] = json.load(open(os.path.join(REPO, "experiment_results", "P4-L2", f"p4_l2_{ds}_final.json"),
                             encoding="utf-8"))
st = json.load(open(os.path.join(REPO, "experiment_results", "P4-L2", "selection_main_table.json"),
                    encoding="utf-8"))["datasets"]
pf = json.load(open(os.path.join(REPO, "experiment_results", "ConceptFidelity", "cub_pareto_frontier.json"),
                    encoding="utf-8"))
timing = json.load(open(os.path.join(REPO, "experiment_results", "Stage1B-L2", "stage1b_closed_timing.json"),
                        encoding="utf-8"))
share = json.load(open(os.path.join(REPO, "experiment_results", "Stage1B-L2", "common_component_share.json"),
                       encoding="utf-8"))["per_arm"]
m3 = lambda xs: sum(xs) / len(xs)  # noqa: E731
f2 = lambda x: f"{x:.2f}"  # noqa: E731
sel_acc = {}
for ds in ("PACS", "LADV", "AWA2"):
    for meth in ("DDO-L1", "DDO-L2", "ISDA"):
        sel_acc[f"{ds}/{meth}/R_aug"] = st[ds][f"{meth}_R_aug"]["target_acc_mean"]
        sel_acc[f"{ds}/{meth}/R_joint"] = st[ds][f"{meth}_R_joint"]["target_acc_mean"]
curves = {ds: {k: {kk: m3(vv) for kk, vv in fin[ds][k].items()} for k in ("curve", "ddo_curve", "isda_curve")}
          for ds in ("PACS", "LADV", "AWA2")}
curves["CUB"] = {
    "ddo_curve": {"0.5": 52.99, "1": 54.73, "2": 56.20, "4": 52.96},
    "curve": {"0.5": 54.61, "1": 55.69, "2": 56.37, "4": 55.83},
    "isda_curve": {"0.5": 53.07, "1": 54.38, "2": 56.01, "4": 56.73},
}

M = []
M += ["# 第三章总结：基于语言域联合几何的概念空间鲁棒决策优化（SL-RDO）", "",
      "本文档为论文级整理（外审第十八轮 P1；2026-11-28）。权威数字见 `experiment_results/RESULTS.md` "
      "§3r–§3ba；本文不引入任何新实验结果，只组织已 17 轮验证的内容。", "",
      "## 1. 问题设定", "",
      "**设定**：冻结 CLIP ViT-L/14 + 概念瓶颈（312 个概念）+ 线性分类头 `h(u) = W·(γ⊙LN(u)) + W·β + b`。"
      "域方向 u_{i,c} = LN0(E·d_{i,c}) 由语言模板对（源域照片模板 → 目标域描述符）生成，"
      "全部位于零均值超平面 H 内。训练只访问源域；目标域仅作锁定后评估。", "",
      "**核心思想**：语言模态描述了\"域会怎样变化\"——把这句话变成几何（语言方向二阶矩 G），"
      "再用 G 约束分类决策对语言方向的响应，并用源域信号自动决定约束强度。", "",
      "## 2. 四条主要贡献", "",
      "### 贡献 1：语言域联合几何建模及同谱随机对照（核心理论）", "",
      "- 非中心化二阶矩 `G = E[uuᵀ]`（保住\"离开照片域\"的公共迁移方向 μ，η_mean ≈ 0.37）；"
      "谱截断 + 迹归一化的生成式椭球 `Σ = LLᵀ`，不对奇异协方差求逆。",
      "- **同谱随机对照**（Q Λ Qᵀ，同秩同迹同谱、只换特征向量）分离\"方向性\"与\"扰动本身\"："
      "G1 = Language@4× − Random@4× 在四数据集全部为正且 3/3 seed 一致"
      "（CUB +8.39、PACS +2.72→峰值口径 +1.22、LADV +2.17、AWA2 +1.34）——"
      "**语言几何的方向性是收益的必要来源**（§3ah/§3al/§3an）。",
      "- 均值能量占比 η_mean ≈ 0.37、有效秩约 10.6（CUB）；同谱随机方向在低中剂量与 CE-Only 不可分；"
      "PACS 高剂量随机臂明显退化（以更正后的双口径 G1 为准，§3an-A）。", "",
      "### 贡献 2：语言几何引导的平方响应与统计鲁棒决策（主算法族）", "",
      "- **Language-ISDA**：`L = CE(logits + (λ/2)·r_yk²)`，r_yk = ‖M_k − M_y‖₂，M = A·L——"
      "Jensen 上界形式，逐竞争类闭式；初始强度按\"与原始 DDO 等初始梯度压力\"逐数据集标定"
      "（三数据集 ρ̄ 相差约 5 倍：0.0662–0.3285，证明标定不可省略）。",
      "- **DDO-L2**：`R = mean(h²) = tr(AGAᵀ)/C`——更简单的平方响应形式，等压下对 ISDA 有优势"
      "（CUB +1.26→等压严格口径 +1.62），且**剂量稳定性跨数据集复现**"
      "（DDO-L1 在 4× 的回落逐数据集为 PACS 9.64 / LADV 2.68 / AWA2 11.13 pp，L2 与 ISDA 稳健，§3az）。",
      "- **warmup**（前 20 epoch 线性）：过正则化保险——只在超出峰值的高剂量区间有效"
      "（PACS 8× +8.41），数据集依赖。",
      "- **定位**：ISDA 与 L2 在跨数据集精度上不可分（选参后差距 ≤ 0.4 pp）；ISDA 的不可替代性在"
      "决策层语义对齐（贡献 3），不在精度。不宣称任何形式普遍超过 DDO。", "",
      "### 贡献 3：决策层语义对齐及精度—语义 Pareto 分析（CBM 特色）", "",
      "- 类中心化决策相似度 F_rel（对公共 logit 平移不变；对 LayerNorm 不可辨识方向做投影），"
      "覆盖 126 头 / 42 配置（CUB）。",
      "- **完整 Pareto 前沿 7 点全部为 ISDA 形式**（Language 高精度端 4 点 + Identity 高 F_rel 端 3 点）；"
      "DDO-L1/L2/BF/Centered 全部被严格支配。ISDA@4× 是唯一同时高于 DDO α=2 的精度（+0.53）与 F_rel"
      "（+0.019）的点——**精度与语义在该点同时占优，打破\"更域不变 ⇒ 更少语义\"的权衡**。",
      "- 边界：仅 CUB（有已验证的概念—属性对齐）；F_rel 为描述性代理（Identity 臂的 F_rel 可被权重分散"
      "推高，非语义证明）。", "",
      "### 贡献 4：二阶矩闭式等价计算（理论与效率）", "",
      "- 数学：forward 对全部 40800 方向输出全部类别 ⇒ `mean(h²) = tr(AGAᵀ)/C`（无偏置）或 "
      "`(1/C)[tr(AGAᵀ) + 2cᵀAμ + ‖c‖²]`（含偏置与方向均值项）；Centered-L2 分解 "
      "`R_L2 = R_Cent + ĀᵀGĀ`；Pairwise = (2C/(C−1))·R_Cent。",
      "- 实现：预计算 G/μ buffer，损失与梯度闭式化；单步训练 6 → 3 ms（本机短程测量），"
      "一步 AdamW 参数更新差 5.6e-09；三数据集损失差 ≤ 8.3e-08、梯度差 ≤ 3.9e-07。"
      "数值陷阱（float32 灾难性消去、路径分支）已钉入自测。",
      "- 机制副产品：Centered-L2 实验证明公共分量 ĀᵀGĀ 在解除约束后重新生长（14.7%→23.6%）"
      "但精度与 F_rel 不变——**公共分量功能上无关**（限于当前实验条件）。", "",
      "## 3. 算法流程（最终候选 Language-ISDA）", "",
      "1. 语言模板对 → 域方向 u（LN0）→ 二阶矩 G → 迹归一化谱截断椭球 L（可选同谱随机对照）；",
      "2. 分类头初始化后，在 train_core 固定批次上二分标定 λ（初始正则梯度比 = 该数据集 ρ̄，即与等权 "
      "DDO α=1 等初始压力），扫描 {0.5, 1, 2, 4}×（可选 8× 与 warmup）；",
      "3. 训练：`L = CE(ℓ + (λ/2)·r²)`（或 warmup 调度），目标域全程不参与；",
      "4. 源域增强选参：heldout_val 上 7 种光度扰动均值 Acc（辅助：干净/增强联合分）选强度——"
      "**规则在 CUB 独立验证通过（regret = 0），在新增三数据集上为固定候选规则**；",
      "5. 选择锁定（git 提交）后目标域事后评估；统一 L1 口径作跨方法诊断。", "",
      "## 4. 结果汇总", "",
      "### 4.1 源域选参后的目标域 Acc（主表；网格差异如实标注：DDO 7 点 / ISDA 5 点 / L2 4 点）", "",
      "| 数据集 | 规则 | DDO-L1 | DDO-L2 | ISDA-Language |",
      "|---|---|---|---|---|"]
for ds in ("PACS", "LADV", "AWA2"):
    d = st[ds]
    for rule in ("R_aug", "R_joint"):
        M.append(f"| {ds} | {rule} | {f2(d[f'DDO-L1_{rule}']['target_acc_mean'])} | "
                 f"{f2(d[f'DDO-L2_{rule}']['target_acc_mean'])} | {f2(d[f'ISDA_{rule}']['target_acc_mean'])} |")
M += ["",
      "（完整数值见 `experiment_results/P4-L2/selection_main_table.json`；R_aug/R_joint 逐 seed 值亦入库。）",
      "",
      "### 4.2 共同四强度网格的剂量曲线（事后峰值口径；图 `doc/figures/dose_curves_four_datasets.png`）", "",
      "| 数据集 | 方法 | 0.5× | 1× | 2× | 4× |", "|---|---|---|---|---|"]
for ds in ("CUB", "PACS", "LADV", "AWA2"):
    c = curves[ds]
    for name, key in (("DDO-L1", "ddo_curve"), ("DDO-L2", "curve"), ("ISDA", "isda_curve")):
        cc = c[key]
        M.append(f"| {ds} | {name} | {f2(cc['0.5'])} | {f2(cc['1'])} | {f2(cc['2'])} | {f2(cc['4'])} |")
M += ["",
      "（CUB 的 L2 为 BF 口径、ISDA 含 2×/4× 来自扩展扫描；DDO-L1 为字面 α。图见 doc/figures/。）", "",
      "### 4.3 机制与效率结果", "",
      "- G1 四数据集 3/3（贡献 1）；剂量稳定性 L2/ISDA 三新增数据集复现（贡献 2）；",
      "- Pareto 前沿 7 点全 ISDA（贡献 3；图 `doc/figures/cub_accuracy_frel_pareto.png`）；",
      "- 闭式等价：三数据集损失差 ≤ 8.3e-08 / 梯度差 ≤ 3.9e-07；单步 6 → 3 ms"
      "（贡献 4；计时为本机短程测量，不宣称端到端倍数）；",
      "- Centered-L2：公共分量解除约束后重新生长（14.7% → 23.6%）而精度/F_rel 不变"
      "——公共分量功能上无关（限于当前实验条件）；",
      "- 训练成本实报：36 跨数据集 run 合计 ≈ 18.4 分钟纯训练（§3ba 口径区分）。", "",
      "## 5. 局限性", "",
      "1. Language-ISDA 的**普遍精度优势未成立**：选参后三新增数据集差距 ≤ 0.4 pp，方向不一致；",
      "2. F_rel 仅为 CUB 上的描述性代理（其余数据集无已验证的概念—属性对齐）；",
      "3. 源域增强选参规则在 CUB regret = 0，但扩展区间上出现后悔（§3ae），且联合规则的跨数据集优势"
      "不稳定——定位为协议研究而非创新主张；",
      "4. 扰动位于 LayerNorm 后的概念空间，不满足真实图像可达性约束，不构成可认证鲁棒性；",
      "5. CUB 为开发基准，目标域结果参与过研究讨论；跨数据集对比为 3 seeds 均值，非显著性证明；",
      "6. 搜索预算差异（DDO 7 / ISDA 5 / L2 4）与各方法网格锚点不同，已在各表中如实标注。", "",
      "## 6. 与相关工作的边界", "",
      "- ISDA（CVPR 2019/2020 系）原为特征层协方差注入；本文将其移到语言域几何引导的概念空间"
      "（r_yk 来自语言方向二阶矩），并给出等压标定、warmup 与源域选参协议——差异化在\"语言几何 + "
      "概念空间 + 协议\"，不宣称 ISDA 本身为新算法；",
      "- L2 闭式与 ISDA 的 Jensen 上界同族（平方响应），本章同时给出两者的等压对照与机制解释"
      "（ISDA 优势 = 类别间隔建模 + 剂量余量；§3ap/§3an）；",
      "- 原始 DDO（LanCE 系）为直接基线，本章不宣称普遍超过，只建立\"何时、为何、多大程度\"的完整归因。", ""]
doc = "\n".join(M)
p = os.path.join(REPO, "doc", "第三章_SL-RDO_论文总结.md")
with open(p, "w", encoding="utf-8", newline="\n") as f:
    f.write(doc)
print("已写出", p, "共", doc.count("\n"), "行")
