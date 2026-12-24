# NOSSDAV 2027 投稿可行性实验(Phase 1)

- 目标会议: ACM NOSSDAV 2027, 2027-04-02, Ghent, Belgium
- 截稿: 2027-01-11 (AoE); 通知 2027-02-01; camera-ready 2027-02-19
- 格式: 6 页正文 + 1 页参考文献, ACM sigconf 双盲
- 前置文档: `protocol.md`(协议与公平性规则), `environment.json`(环境指纹)

## 背景与定位

第三章创新点 DuPo(论文中文名"双扰动优化", 代码名 Hybrid-ISDA)是训练期的
鲁棒优化目标, 部署阶段推理图与 CE-Only 完全一致(无新增参数/分支)。
NOSSDAV CFP 原文: "Papers whose contribution lies solely in, e.g., a new
learning model, codec or content-analysis algorithm, without a systems
dimension, fall outside the scope of the workshop."

因此本批实验验证 DuPo 的**系统价值**: 在多媒体传输退化(JPEG 压缩 / 分辨率
下降)与带宽受限条件下, DuPo 能否带来可部署的识别质量收益或传输成本节省。

## 实验清单与状态

| 实验 | 内容 | 状态 |
|---|---|---|
| 闸门 | 三重等价性闸门 (既有缓存逐 seed 零差 / 重编码 clean 零差 / unified 对照) | **PASS** |
| E1 | JPEG 压缩鲁棒性 (Q∈{95,85,75,60,50,40,30,20,10}+Clean) | **done** |
| E2 | 分辨率鲁棒性 (短边∈{512,384,256,224,160,128,96,64,48}+Original) | **done** |
| E3 | 端到端推理效率 (CLIP+头 分层计时, batch 1/8/32/64; b32/64 标注污染) | **done** |
| E4 | 传输成本-准确率权衡 (Rate-Accuracy, 带宽节省, Pareto) | **done** |
| E5 | 带宽受限系统模拟 (S0/S1/S2 策略, 有效识别成功率) | **done** |
| E6 | 扩展项(P1, 仅报告成本估算) | **done** (见 phase1_summary §8) |

**结论与完整报告: `phase1_summary.md` (判断: B, 按 Phase 2 清单补齐后可冲 A)。**

脚本 (仓库根, trl4060 环境): `nossdav_common.py` / `nossdav_build_conditions.py`
(条件特征缓存) / `nossdav_eval_conditions.py` (闸门+全条件评估) /
`nossdav_e1_tables.py` (E1/E2 表) / `nossdav_e3_efficiency.py` (E3) /
`nossdav_e4_rate_accuracy.py` / `nossdav_e5_bandwidth.py` / `nossdav_figures.py`。
运行顺序与断点续跑见各脚本 docstring; 大缓存写 cache/nossdav2027/ (gitignored)。

Phase 1 范围: PACS + CUB, 五种核心方法(CE-Only / DDO / DuPo-L / DuPo-V /
DuPo), 单种子; Clean 结果必须先复现第三章 Table 3 后才开展后续条件。

## 目录结构

```
NOSSDAV2027/
├── README.md            本文件
├── protocol.md          实验协议与公平性规则
├── environment.json     环境/依赖/GPU 指纹
├── phase1_summary.md    Phase 1 汇总与投稿可行性判断
├── audit/               环境审计结论
├── E1_jpeg/             特征缓存、逐图字节数、逐图预测、主表
├── E2_resolution/
├── E3_efficiency/
├── E4_rate_accuracy/
├── E5_bandwidth_system/
├── E6_extension/
├── figures/
└── tables/
```

规则: 不覆盖第三章任何结果; 大体积特征缓存留在本地不进 git; 逐图预测与
字节数、汇总表进 git; 每批运行记录命令 + git commit + 环境。
