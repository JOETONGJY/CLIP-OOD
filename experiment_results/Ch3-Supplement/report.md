# Ch3-Supplement · 执行报告

- 第一批完成: 75/75 run 零失败 (A 15 + B 15 + C 30 + D 15); 目标域评估 75 头。
- per_seed.csv 记录 66 行: A/B/C 预设 60 + I 各向同性对照 3 + D 选中强度 3; D 臂全 15-run 扫描见 HybridRand-ISDA/report_LADA.md 与 target_eval_LADA.json。每行的 git_commit 取该 run 自己的训练提交。
- 统计口径: 毕业论文均值口径 (源域选中/预设配置, 3 种子均值±样本标准差, P0 见 unified_main.md)。
- 协议: A/B/C 预设单配置 (未搜索, selection.json 登记); D HybridRand 两规则源域选参锁定 (ded3b17); I 各向同性对照为固定强度对照 (4×, 与语言椭球@4× 配对), 配置先登记入库再训练。
- 异常与修复记录: CUB annos 1-based (探针拦截, 双约定兼容); 冒烟发现 --no_save_model 冲突守卫; 驱动的 --smoke 标志首批未接入任务生成 (冒烟实为完整训练), 第二批已修。
- 第二批 (2026-12-23): I 臂 LADA 各向同性对照 3 run (固定 4×, 未做强度搜索) 已评估, 见 target_eval_ident.json; 谱与子空间分析见 spectrum_analysis.md (与训练矩阵逐位一致); 计算开销见 overhead_benchmark.md。
- 已知边界: Mixup/RandConv/各向同性对照为预设单配置 (无超参搜索); β 交互扫描 (0.5×–8×)、MixStyle、输入 Mixup 按计划暂缓。
- 复现注意: AWA2 概念表含一条损坏概念 (第 72 行, 两个 U+FFFD), 训练进程按系统默认编码读取 (本机 cp936); 重建会话或重算 AWA2 概念嵌入的脚本不得以 -X utf8 / PYTHONUTF8=1 运行, 否则与训练记录不逐位一致。
- 复现 (第一批): `randconv_views.py --dataset {ds}` → `run_ch3_supplement.py --arm A --arm B --arm C` → `run_hybridrand_isda.py --dataset LADA` → `eval_ch3_supplement.py` → `hybridrand_report.py --stage final --dataset LADA`。
- 复现 (第二批): `run_ch3_supplement.py --arm I --register_only` → 提交 → `run_ch3_supplement.py --arm I` → `eval_ch3_supplement.py --arms sup_ident_x4 --out_name target_eval_ident` → `ch3_spectrum_analysis.py` → `bench_ch3_overhead.py` → 本脚本。
- GPU 耗时: RandConv 编码 ~25 min (11 万次编码) + 第一批训练 75 run ~65 min; 第二批: 各向同性 3 run ~2 min、谱分析 ~1 min、开销基准 ~数分钟 (各脚本日志)。

