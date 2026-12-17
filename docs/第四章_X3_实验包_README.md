# 第四章 X3 双路概念判别头 · 代码与实验结果包

生成：2026-12-16，GLM。用途：供 GPT chat 阅读代码理解 X3 实现，并复核实验结果。

## 目录结构

- `model/` — 核心模块：`reference_head.py`（X3 双路判别头：角度路 + 配对判别路 + 融合）、`joint_readout.py`（二阶统计读出基座）、`concept_metric.py`（X1 配对判别头）、`adapter.py`（Free Adapter）、`ch4_candidates.py`（候选方法调度：proto/metric/ridge/dsal/proker/ldc/cbm）、`cbm_models.py`（CBM 基座）
- `scripts/` — 实验/审计脚本：`run_ch4_candidates.py`（候选评估入口）、`run_joint_readout.py`（X3 五种子评估）、`run_i_matrix_phase1.py`（I0/I7ddo 训练矩阵，含配置核对式 resume）、`confirm_reference_domainnet.py`（DomainNet 校验+五臂评估）、`audit_x3_delivery.py`（交付审计）、`glm_b_audit.py` / `glm_c_geometry.py` / `glm_d_intervene.py`（Session B/C/D 脚本）、`glm_x3_cache_resume.py`（DomainNet 缓存分块续跑封装）、`tests_*.py`（单元测试）
- `docs/` — 全部报告与任务文档（见下）
- `results_json/` — 全部实验结果 JSON（含 5-seed 逐值）+ `runs/`（70 个 I0/I7ddo r2 逐 run JSON，覆盖 7 数据集 × 2 臂 × 5 seeds）
- `logs/` — 关键运行日志（缓存构建 / DomainNet 训练 / 评估 / seeds4/5 训练矩阵）

## 阅读顺序建议

1. `docs/第四章_X3双路概念判别头与GLM任务.md` — 方法定义（§1 公式）与证据范围（§4）
2. `model/reference_head.py` + `model/joint_readout.py` — X3 实现（fit/forward 全逻辑）
3. `docs/Codex_X3最终复核与第四章主线.md` — 五种子结果与论文主线建议
4. `docs/GLM_X3_独立核查.md` — GLM 独立复算（§2/§3 全部声明逐项核对）
5. `docs/GLM_X3_DomainNet.md` — DomainNet 独立域对验证
6. `docs/GLM_X3_分支互补性.md` — 双路分支互补的机制证据
7. `results_json/reference_summary.json` — X3 五种子逐数据集原始值（§2 表的数据源）

## 核心结论速览（数字均可从本包复算）

- X3 + Free：六数据集宏平均 **82.33 ± 0.16**（vs LanCE 原文 78.11 = +4.22；vs 本地 Free 78.64 = +3.70）；30 配对全正
- DomainNet Real→Painting 独立验证：Free 负迁移 66.36（base 69.66），X3+Free **72.57**（+6.21 vs Free）——"Free 失效、X3 修复"的独立域对证据
- 机制：融合在 24 视图组合中 100% ≥ 较强单路；分歧内融合挽回率 30-62%；两路错误集合部分不重叠

## 已知遗留（如实声明）

- I0（普通 DDO 头）在 PACS seed4/5 系统性 −7pp（非种子噪声/非配置漂移）——排查方案见 `docs/GLM_A_训练稳定性验证.md` §5.1，待 Codex 裁决
- 合并增强拟合双路 82.32 vs 配对 82.33（差 0.01）——精确配对统计不单独作为创新主张
- 创新性文献查重（GDA ICLR24 / LDC CVPR25 的工作重合度）尚未完成
