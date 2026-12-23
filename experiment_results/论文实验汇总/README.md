# 论文实验汇总（毕业论文向索引）

2026-12-22 整理，2026-12-23 增补第二批。只收录能进最终毕业论文的实验（创新点主实验 / 对照组 / 消融组 / 文献原文基线），其余研发过程实验不在此列，可按各文件中的指针回溯。

## 文件清单

| 文件 | 内容 |
|---|---|
| [第三章_主实验与消融.md](第三章_主实验与消融.md) | 表3 主实验（13 方法 × 5 数据集）、表4 强度稳定性、表5 受控几何对照（LADA 行已补齐）、LADA 补充（G1）、五数据集配对结论、第二批补充（各向同性对照、谱与子空间分析、计算开销） |
| [第四章_X3双路判别头.md](第四章_X3双路判别头.md) | X3 主结果（六数据集五种子）、DomainNet 独立域对、分支互补机制、候选初筛结论、已知遗留 |

## 数字口径与权威来源

- 第三章全部表格数字以 **`小论文1221.docx` 表3/表4/表5** 为准（`C:\Users\pc\Desktop\工作记录\claudecode\2026-11-27-rwddo-paper\draft\`）。表3 口径：目标域准确率（%），正则强度按 S_val = ½[Acc_clean + mean(7 变换 Acc)] 选定；DuPo-L / DuPo-V / DDO-L2 / DuPo-Rand 行为 3 种子中位数，DuPo 行为选参配置下单 seed 最优（同配置 3 种子中位数见表4 图注，如 LADA：82.19 vs 81.64）。
- CLIP-ZS / CLIP-LP / PCBM / PCBM+DDO / LaBo / LaBo+DDO 为文献[13]（LanCE）原文基线；DDO 与 CE-Only 为本文复现 + 文献值。
- 论文未含的补充数字（LADA 的 G1 对照、五数据集配对差）来自本仓库锁定产物，指针见各文件。
- 第二批补充（第三章 §7）的全部数字由 `build_supp2_addendum.py` 从原始文件动态生成（带 `supp2` 标记的区块，重跑即刷新）；独立复算脚本为 `verify_supp2_numbers.py`。
- 复现注意：AWA2 概念表含一条损坏概念，训练按系统默认编码读取；重建会话的脚本不要以 `-X utf8` 运行。
- 第四章数字以 `experiment_results/reference_summary.json`（五种子逐值）、`glm_x3_domainnet.json`、`glm_x3_branch.json` 为权威来源。

## 方法名对照

DuPo = Hybrid-ISDA（0.5·Σ_lang + 0.5·Σ_vis）；DuPo-L = Language-ISDA；DuPo-V = VisCov-ISDA；DuPo-Rand = HybridRand-ISDA（保留视觉分量，只把混合中的语言分量换成同谱随机）；Random-ISDA = 单语言矩阵的同谱随机对照（G1 用，与 DuPo-Rand 是两类不同的随机对照）；文献[13] = LanCE。
