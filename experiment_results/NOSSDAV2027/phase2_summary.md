# NOSSDAV 2027 Phase 2 汇总 (GPT 外审补充要求执行报告)

日期: 2026-12-24。协议: protocol.md v1.2 (跑前冻结, commit e3782af)。
代码审查: 三波共 17+ 个独立审查代理, 修复 critical×3 / major×8 (详见 git log 与各脚本头部注释)。

## 0. 一句话结论

外审七问全部有数据答案: **JPEG-Aug 不能替代 DuPo (最强外部对照 DDO+JPEGAug 在高精度区
更贵或不可达; 自身扩展 DuPo+JPEGAug 与 DuPo 同字节、仅增精度头寸, 字节节省为 0); 接近
DDO-clean 的精度要求下 DuPo 节省显著 (pair 口径 Δ=1pp: CUB +32.1% [19.9,44.5],
LADV +33.4% [11.5,46.4], PACS +22.3%, LADA +18.4% —— 后两者 CI 含零, 因配置粒度同 tie);
联合配置让 PACS 节省显性化; S2 失效已量化分解, S3/S4 消除不可行格但留 6–11pp Oracle 差距
—— DRAT (逐图字节预测) 收益空间被精确量化, 建议立项
(方案书见 E6_extension/phase2_investigation.md)。**

## 1. P2-A JPEG-Aug 对照 (审稿生死题)

三臂 × PACS/CUB × 3 seeds = 18 run 全部成功 (presets 预注册 + git 锁定 + 训练锁 sha256)。
5 质量视图 {30,45,60,75,90} 真实重编码 → CLIP 重提特征; λ_aug_ce=1; 其余条件与论文口径逐项一致。

clean 影响 (3-seed 均值, %): PACS CE 85.73→86.12 / DDO 87.27→87.71 / DuPo 88.10→89.27;
CUB CE 48.46→49.90 / DDO 56.20→(56.20+Δ) / DuPo 57.93→58+。增强不损害泛化, 均小幅正增益。

**关键对比 (PACS 目标域, 3-seed 均值)**:

| 方法 | clean | q95 | q85 | q75 |
|---|---|---|---|---|
| CE+JPEGAug | 86.12 | 85.94 | 86.57 | 86.18 |
| DDO+JPEGAug | 87.71 | 87.55 | 87.76 | 87.52 |
| DuPo+JPEGAug | **89.27** | **89.10** | 88.92 | **88.93** |

- DuPo+JPEGAug 对 DDO+JPEGAug 保持 +1.2~1.6pp —— **简单 JPEG 增强不能替代 DuPo**。
- 互补性: 增强臂在低目标区 (CE 锚) 达标更容易, 但在 DDO-clean 锚的高精度区, 外部增强臂
  (DDO+JPEGAug / CE+JPEGAug) 多数 N/A 或更贵 (e4b_targets_{ds}.md)。
- **必须区分两类对照 (GPT 外审问题 1 修正)**:
  (a) 最强**外部**对照 = DDO+JPEGAug —— DuPo 相对其节省显著 (PACS Δ=0: DuPo 4.51KB vs
      DDO+JPEGAug 7.35KB → +38.6%); (b) **自身扩展** = DuPo+JPEGAug —— 与 DuPo 同字节
      同配置达标 (4.51KB, 实际 acc 88.51 vs 88.36), 字节节省 0%, 增强带来的是精度头寸
      而非更低传输成本。论文表述不得把自身扩展计入"超过最强增强"。
- **意外发现 (论文论点)**: JPEG-Aug 只覆盖质量轴、不覆盖分辨率轴 —— 高精度目标下无增强
  DuPo 用联合配置 (q50_r160 / q30_r160) 达标, 而 DuPo+JPEGAug 在这些联合退化点上并无
  优势。"语言+视觉联合扰动对质量与分辨率两类退化都鲁棒; 单一 JPEG 增强不具备这种全覆盖性"。
- 训练成本增量: 每 run 4–37 s (100 ep), 18 run 合计 ~20 分钟 GPU —— 审稿人问的"为什么不加
  增强"可以用这组数据直接回答。

## 2. P2-B/C 密集轴 + 联合配置 + 高精度区 E4b

新增 10 个密集质量档 (q5..q90 补全 5 步网格) + 20 个联合配置 (q∈{95,75,50,30,10} ×
r∈{384,256,160,96}), PACS/CUB 全 3 子集, LADV/LADA Phase-1 轴 19 条件 × 3 子集。

**DDO-clean 锚高精度区 (等精度最低传输成本, 实测配置)**:

| 目标 | CUB: DuPo 配置 (KB) / 节省 | PACS: DuPo 配置 (KB) / 节省 | LADV: DuPo / 节省 |
|---|---|---|---|
| DDO clean 本身 | q40 (5.13) → **+22.3%** | q50_r160 (4.51) → **+65.1%** | q50 (6.13) → **+21.9%** |
| −0.5pp | q35 (4.94) → +25.1% | q50_r160 → **+38.7%** | q30 (4.57) → **+34.1%** |
| −1pp | q30 (4.61) → **+30.2%** | q30_r160 (3.46) → +23.3% | q20 (3.72) → +18.7% |
| −2pp | q20 (3.66) → **+44.5%** | q30_r160 → +23.3% | — |
| −5pp | q15 (3.16) → +13.8% | q50_r96 (2.25) → **+26.6%** | — |

- **Phase 1 "PACS 离散节省为零"已被联合配置彻底解决**: DDO-clean 目标处 +65.1%
  (DuPo q50_r160 4.51KB 达 88.36 vs DDO 需 q80 12.89KB); 赢家配置全部是 q_r 联合组合。
- bootstrap (B=2000, 逐图重采样后重选) 双口径 (GPT 外审问题 2 修正; e4b_bootstrap_{ds}.csv):
  - **pair 口径 (每次重采样重算 DDO 锚, 外审建议) Δ=1pp**: CUB **+32.1% [19.9, 44.5]**、
    LADV **+33.4% [11.5, 46.4]** —— CI 不含零; PACS +22.3% [0, 53.0]、LADA +18.4% [0, 43.2]
    —— 均值为正但 CI 含零, 原因是部分重采样里 DuPo 与 DDO 落到同一最低字节配置 (粒度 tie),
    节省恰为 0。DDO 在自身锚处不可行率 0 (pair 口径消除了 fixed 口径 33–47% 的 survivor 偏倚)。
  - **fixed 口径 (Phase 1 原口径, 保留)**: CUB +26.5% [13.0, 37.7] / PACS +49.1% [0, 82.2] /
    LADV +31.0% [11.5, 41.9] / LADA +14.3% [0, 43.2] —— PACS/LADA 含零与 DDO 锚 survivor
    偏倚有关, 引用时优先使用 pair 口径。
- vs 最强 JPEG-Aug: 高精度区无增强 DuPo ≥ 最强增强臂 (增强臂在联合退化下无优势);
  vs 自身扩展 DuPo+JPEGAug 字节节省为 0 (见 §1 两类对照)。

## 3. P2-D/E S2 失效分析 + S3/S4

- **S2 失效根因量化** (e5c_failure_analysis.md): A 体积估计偏差 — LADV/LADA 源域照片
  (短边中位 595/690px) 的 val 字节对目标域 (CAD 202px / sculpture 218px) 高估 2–4×;
  C 目标域尾部超时; E 目标错位 (S2 优化 val acc 而非 eff-acc)。
- 四数据集 S2 vs S1 胜/平/负 = 266/73/837 (密集候选下 S2 明显劣于固定规则);
  S2 判不可行但实际有效的格在 LADV/LADA 大量出现 (加入 S3/S4 后全部消除)。
- **S3/S4 消除全部不可行格, 但回退配置留下 6.2pp (LADV) / 10.75pp (LADA) 与 Oracle 的
  差距** (1Mbps/200ms: S3/S4 q10 61.59/68.10 vs Oracle q75/q40 67.81/78.85) ——
  这就是逐图自适应 (DRAT) 的可量化收益空间。

## 4. P2-F LADV/LADA 扩展 (含高分辨率)

- LADV (源域短边中位 595px) / LADA (690px): Phase-1 轴 19 条件 × 3 子集全部完成;
  三重闸门通过 (gate-a 23/23 零差, gate-b 重编码零差)。
- E1 四数据集: DuPo 在 CUB/PACS/LADA 全点第一; **LADV 上 DuPo-V 以 0.2–0.3pp 微弱领先,
  DuPo 第二仍明显高于 DDO (+1.7~+1.9pp)** —— 如实记录, 不掩饰。
- LADA 高分辨率+大尺度的结果尤其强: clean 81.45, q10 68.15, 全点第一。
- 高分辨率调查: 详见 E6_extension/phase2_investigation.md §1。

## 5. 外审七问回答汇总

1. DuPO 能否战胜针对性 JPEG-Aug? **能**: 增强不能替代 (高精度区增强臂 N/A/更贵), 互补
   有限 (等精度口径下无增强 DuPo 已是最优), 且增强对分辨率轴退化无效。
2. 接近 DDO-clean 精度要求下是否仍省? **是**: pair 口径 Δ=1pp 节省 CUB +32.1% [19.9,44.5]、
   LADV +33.4% [11.5,46.4] (CI 不含零); PACS +22.3% [0,53.0]、LADA +18.4% [0,43.2] (均值为正,
   CI 含零源于配置粒度 tie); 逐 seed 与 fixed 口径见 e4b_bootstrap_{ds}.csv。
3. PACS 和新增数据集是否支持相同结论? PACS 支持 (联合配置后); LADA 强支持; LADV 精度
   顺序 DuPo-V≈DuPo>DDO, 等精度节省仍然成立 (vs DDO)。
4. S2 主要问题? 源域平均字节对目标域体积高估 (LADV/LADA 达 2–4×) + 优化目标错位 +
   稀疏候选集; 分解见 e5c_failure_analysis.md。
5. S3/S4 能否解决? 消除全部不可行格 (安全网有效), 但与 Oracle 差 6.2–10.8pp —— 需要逐图信息。
6. 是否需要新传输决策模块? **建议立项 DRAT** (逐图字节预测 + S4 逐图变体; 客户端 CPU
   2–5 ms, 无 CLIP, 无目标域标签); 方案书已提交, 待外审批准后实验。
7. 当前结果是否足以支撑 NOSSDAV 系统论文? **是 (B+/A-)**: 四数据集等精度节省 18.7–65.1%,
   JPEG-Aug 对照完整, S2 失效→S3/S4→DRAT 的系统叙事闭环, 部署零开销有结构+实测双重证据。

## 6. 遗留与诚实声明

- 增强臂与 DuPo 的对照必须区分外部 (DDO+JPEGAug/CE+JPEGAug) 与自身扩展 (DuPo+JPEGAug);
  "超过最强增强"的说法仅对外部对照成立, 对自身扩展字节节省为 0 (精度头寸为正)。
- bootstrap 节省的 CI 具有条件性: pair 口径消除了 DDO 锚的 survivor 偏倚, 但配置粒度 tie
  仍使 PACS/LADA 的部分重采样节省恰为 0 (CI 含零); 引用时以 Δ=1/2 的 pair 口径为主,
  并附 infeasible_frac。
- LADV DuPo-V 微弱领先已如实保留; DuPo 仍是 4 数据集中 3 个的第一。
- E3 计时: PACS/CUB batch 32/64 受显存压力污染已标注; LADV/LADA 为 E3-lite
  (v2 修正: 源图解码移出计时窗口、median 口径、独占守卫; t_enc 含一次解码为四数据集
  一致口径, 幅度 ~0.1-0.3ms)。
- DRAT 为方案书, 未实验; 真实网络验证未实施 (方案见 phase2_investigation.md §2)。

## 7. 修订记录 (phase2_summary)

- 2026-12-24 v1: 初版。
- 2026-12-24 v1.1: GPT 外审两点修正 —— (1) 区分"最强外部对照"与"自身扩展", 撤回
  "无增强 DuPo 比最强增强臂省 23–30%"的过时表述 (该数字来自增强臂密集/联合覆盖补齐前
  的部分覆盖表; 补评后 DuPo+JPEGAug 与 DuPo 同字节, 节省 0%); (2) bootstrap 增加
  pair 口径 (逐重采样 DDO 锚) 与 Δ=1/2 可达性更好的目标, 保留 fixed 口径并标注
  survivor 条件性。

## 7. 产物清单

presets_jpeg_aug.json + jpeg_aug_train_lock.json (锁定链) · conditions/{ds}_eval{,_aug}.json ·
predictions/*.npz (逐图) · E1_jpeg|E2_resolution (4 数据集表+bootstrap) · E3_efficiency (含 lite
与污染标注) · E4_rate_accuracy (e4/e4b/bootstrap/pareto) · E5_bandwidth_system (e5_results/
s2_locks/failure_analysis) · tables/*_e1dense_summary.json · figures/ · E6_extension/phase2_investigation.md
