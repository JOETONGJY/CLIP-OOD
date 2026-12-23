# Ch3-Supplement · 执行报告

- 完成: 75/75 run 零失败 (A 15 + B 15 + C 30 + D 15); 目标域评估 75 头。
- per_seed.csv 记录选中配置 63 行 (A/B/C 全部 60 + D 选中强度 3); D 臂全 15-run 扫描见 HybridRand-ISDA/report_LADA.md 与 target_eval_LADA.json。
- 统计口径: 毕业论文均值口径 (源域选中/预设配置, 3 种子均值±样本标准差, P0 见 unified_main.md)。
- 协议: A/B/C 预设单配置 (未搜索, selection.json 登记); D HybridRand 两规则源域选参锁定 (ded3b17)。
- 异常与修复记录: CUB annos 1-based (探针拦截, 双约定兼容); 冒烟发现 --no_save_model 冲突守卫。
- 已知边界: Mixup/RandConv 为单预设配置 (无超参搜索); β 交互扫描 (0.5×–8×) 按计划暂缓; MixStyle/输入 Mixup/LADA 各向同性属第二批。
- 复现: `randconv_views.py --dataset {ds}` → `run_ch3_supplement.py --arm A --arm B --arm C` → `run_hybridrand_isda.py --dataset LADA` → `eval_ch3_supplement.py` → `hybridrand_report.py --stage final --dataset LADA` → 本脚本。
- GPU 耗时: RandConv 编码 ~25 min (11 万次编码) + 训练 75 run ~65 min (驱动日志逐 run elapsed)。

