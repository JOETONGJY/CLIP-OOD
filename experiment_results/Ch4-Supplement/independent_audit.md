# Ch4-Supplement · 独立审计报告 (任务书 §8)

2026-12-24。三个独立审计智能体 (glm5.3flash, 只读, 不信任任何 summary 自述, 逐格用原始
JSON 重算) 对交付物执行任务书 §8 的 10 项检查。**全部 PASS, 零 FAIL。**

## 审计员 1 · 协议 (检查 1-3)

- **检查 1 复现**: 从 repro_default.json 的 rows 独立重算 per_seed 域均值, 与
  reference_summary.json 6 方法 × 6 数据集 × 5 种子逐格偏差 **0.0**; 与论文表偏差
  ≤0.0049 < 0.005 舍入容差; 额外证据链: rows 与 12 月独立产物 reference_eval_all.json
  (4930 格) / reference_controls.json (7540 格) 逐位相同; paired_alone 确定性主张成立。
- **检查 2 检查点与划分**: 5 个脚本均调用 projectors(ds, arm, seed) 加载
  checkpoints/{ds}_{arm}_r2_seed*_final.pth; tr/va 划分断言 (cat.sort==arange) 在
  A/B/C/D/E 全部存在; 抽查 4 个检查点实际加载 (类数/adapter 键/结构) 匹配。
- **检查 3 无目标域选参**: 全部 8 个脚本 grep + 通读: 目标域量只出现在记录/配对差/描述性
  标注; A 的 best_alpha 三处明示"仅描述"; E 默认 1× 硬编码 + 60/60 逐位断言硬闸; C 的
  best_other 仅用于表格标注。补充交叉核对: A(α=0.5/1.0/0.0)、B(B4)、C(C0/C5/C8)、
  E(两 sweep 1×) 与 reference_summary 的偏差均为 0.0。

## 审计员 2 · 统计口径 (检查 4-8)

- **检查 4 确定性不重复计数**: unified_main.md 注 3 声明 DUCD w/o Adapter 计一次; 底账核实
  paired_alone 六数据集 5 seeds 逐位相同; 机制核实 (frozen(r,r), 无检查点); A/B/C 无
  确定性当多样本迹象。跨文件强一致: B4 ≡ C8 ≡ E(1×) ≡ A(α=0.5) ≡ ref paired_free,
  290 个 (ds,seed,split) 格行级差 0.0。
- **检查 5 单变量控制**: make_variant 只替换统计部分 (迹=2), 每分支正则保持原值;
  math doc 的"Λ 必须取统计部分"警告在代码被遵守; E 两 sweep 各自单变量, 1× 断言
  60/60 硬闸。
- **检查 6 均值重算**: 12 个 (method, ds, seed) 抽样独立重算, 与 per_seed_domain_mean
  全部 diff = 0.00e+00。
- **检查 7 多目标域聚合**: domain_keys = original+EXTRA; 独立重算 CUB/PACS 各样本与
  JSON 对照一致; 域口径 (PACS original=Art painting 域? 注: 实为 Photo 源→Art/Cartoon/
  Sketch 三未见域) 与论文一致。
- **检查 8 配对差**: B4−B1 与 C8−C7 的 30 对独立重算与 summary 一致; E 的方向声明
  (1× − 倍率) 与键名一致。

## 审计员 3 · 一致性 (检查 9-10)

- **检查 9 负结果完整保留** (6 子检查全 PASS): A 的描述性最优 alpha 标注、B 的 B2 在
  PACS/AWA2/LADA 略优 B4 的负向格、C 的 C6/C7/learned 弱结果、D1 的 Spearman 下降
  (0.255→0.174 如实)、E 的 8× 劣于 1× —— 全部如实呈现。
- **检查 10 汇总逐格一致** (6 子检查全 PASS): unified_main.md 表 I 四个 ch4 行 + 表 II
  全部行与原始 JSON 重算一致; 表 I 文献行 + DuPo 行与底账对照一致; manifest sha256 抽验
  3 文件通过; GFM 分隔行列数一致; 复现闸门独立重算通过。

## 问题与处置

| 级别 | 内容 | 处置 |
|---|---|---|
| 轻微 | DUCD 管线代码 (run_joint_readout.py / model/reference_head.py 等) 在 git 中 untracked, "同代码"主张只能依赖 mtime + 逐位复现 | **本提交已将全部管线文件纳入版本控制**, 问题消除 |
| 说明 | C 表"最强非 DUCD (X1 81.20)"限定于 C 表 13 方法; reference_summary 的 paired_linear_pair (81.77) 不在 C 方法集 | 引用时不把 C 表标签读成全局最优 (已在 D2 报告口径中注意) |
| 说明 | E "1× = 最优平台中心": 严格 argmax 为角路 0.25× (82.3395 vs 82.3329, 差 0.007pp 在噪声内) | "平台中心"措辞准确, 保留; 论文中不写"1× 最优"只写"平台" |
| WARN | Ch3-Supplement/unified_main.md (此前批次产物) 的 GFM 分隔行有尾部空单元格 | 非本次交付物; 建议第三章批次后续修正 |
| WARN | F 与 bench 的绝对墙钟 rel_diff=1.36 (跨会话环境漂移) | F results.json 已如实标注"非硬闸"; 相对开销比一致 (1.34 vs 1.31) |
| Nit | unified_main.md 索引行"同谱随机 ~53" → 精确值 B5_r202=54.57 | **已修正**为 "同谱随机 53.0–54.6 (3 种子)" 并重建 |
| Nit | F summary 的 Accuracy 列为六集宏平均, 单数据集值不同 (Base@OH=80.47) | 已在 F results.json ACC_REUSE.scope 声明; 本报告表 F 行注明口径 |
