# NOSSDAV 2027 Phase 1 实验协议

版本: 2026-12-24 v1。本协议为冻结基线, 改动需在文末"修订记录"追加。

## 0. 研究问题(待验证假设, 不得预设结论)

- RQ1: DuPo 能否提升分析模型在 JPEG 压缩 / 分辨率下降等多媒体输入退化下的分类鲁棒性?
- RQ2: 相同传输数据量预算下, DuPo 能否实现更高准确率?
- RQ3: 相同准确率要求下, DuPo 能否允许更低质量 / 更小体积的图像传输?
- RQ4: DuPo 能否在不增加部署推理成本的情况下实现上述收益?

必须区分并如实报告: (A) DuPo 仅 clean 更高 → 压缩后仍更高; (B) DuPo 的退化
幅度本身更小。只有 B 直接支持抗压缩退化能力; A 需换算为 E4/E5 的系统收益。

## 1. 数据集与协议(沿用第三章)

| 数据集 | 源域 → 目标域 | 类别 | 概念数 K | 源域 train/val |
|---|---|---|---|---|
| PACS | photo → art_painting | 7 | 48 | 1069 / 267 |
| CUB  | photo(CUB-200-2011) → painting(PAN) | 200 | 312 | 4790 / 1200 |

- 骨干: 冻结 CLIP ViT-L/14; 概念层 u = LN0(E·z); 分类头 = LayerNorm+Linear。
- 目标域仅用于评估; 源域验证集仅用于 E5-S2 的编码配置选择策略。
- Clean 基准 = 第三章 Table 3(PACS: CE 85.79 / DDO 87.50 / DuPo-L 87.35 /
  DuPo-V 88.04 / DuPo 89.94; CUB: 50.54 / 55.53 / 57.01 / 57.43 / 58.25)。
  复现偏差 >0.3pp 必须先排查再继续。
- Phase 1: 单种子(第三章已选定的评估口径, 由环境审计确认具体 checkpoint)。
  正式版(Phase 2)用 3 seeds 报 mean±std。

## 2. 方法(对照)

五种核心: CE-Only, DDO(LanCE 对应实现), DuPo-L(=Language-ISDA),
DuPo-V(=VisCov-ISDA), DuPo(=Hybrid-ISDA)。
禁止用论文报告值代替压缩条件下的重新评估; 全部方法在相同图像、相同编码
条件下重新评估。CLIP-ZS / CLIP-LP 仅作黑盒参照(可选, 不进核心对比)。

## 3. 统一实验管线

原始图像 → [条件变换] → 记录编码字节数 → CLIP 预处理 → 冻结 CLIP 编码 →
概念层 → 分类头 → 预测。

- 条件变换只在原始 PIL 图像层面做; 禁止在特征空间模拟压缩。
- E1: JPEG 重编码, quality ∈ {95,85,75,60,50,40,30,20,10}, PIL 固定
  subsampling=2 (4:2:0), 非 progressive, 各质量独立从原图编码。
- E2: 短边 ∈ {512,384,256,224,160,128,96,64,48}, 仅缩小不放大, LANCZOS
  抗锯齿, 之后接原始 CLIP 预处理; 记录实际尺寸与降采样比例。
- Clean 与最佳条件始终保留; 每图记录真实字节数(BPP 可选)。
- 特征缓存: fp16, 按 (dataset, split, condition) 分文件, 附指纹 JSON
  (条件参数、样本数、标签哈希、编码器版本、样本顺序)。
- 同一条件只提取一次 CLIP 特征, 各方法共享; 分类头评估在缓存特征上进行。

## 4. 各实验规格

### E1 JPEG(P0)
指标: 每 (方法, 数据集, 域, 质量) 的 Top-1 Acc、相对 Clean 的退化(pp)、
Retention、平均/中位/P95 字节; 汇总 Avg 与 Low-Q Avg (Q≤40)。
输出: 主表 + 退化表。核心比较用逐图配对 bootstrap 95% CI(同图不同质量
不作独立样本)。

### E2 分辨率(P0)
指标: 各分辨率 Acc、退化、Low-Res Avg (短边≤128)、实际像素量;
Accuracy-Resolution 曲线。

### E3 端到端效率(P0)
分层: A 冻结 CLIP 编码; B 概念层+分类头; C=A+B; D 解码+预处理+传输+完整
推理; E JPEG 编解码单独计。设备 RTX 4060 8GB; batch {1,8,32,64};
inference_mode, 固定精度; ≥30 次预热 + ≥100 次测量, CUDA Event 计时;
交错测量。指标: mean/median/P95 延迟、吞吐、峰值显存、可训练参数量、
checkpoint 大小 vs 最小推理模型大小、推理计算图一致性(结构分析+实测)。
不允许把测量噪声当作 DuPo 的推理加速。

### E4 传输成本-准确率权衡(P0, 核心)
Phase 1 用 E1 的 quality 轴(含 Clean 共 10 点)构建 Rate-Accuracy 曲线。
- 分析一: 横轴 mean KB/image, 纵轴 Acc, 每方法一条曲线; 字节数与方法无关
  (同一编码), 曲线差异全部来自准确率。
- 分析二: 目标准确率 = 基线 Clean − {1,2,3,5,10}pp, 对所有方法用相同绝对
  目标; Saving = (B_base − B_DuPO)/B_base; 未达标记 N/A, 禁止外推。
- 分析三: Pareto 非支配集(仅作事后上限参考, 不得当部署策略)。
- 实测离散点优先; 插值必须标注。

### E5 带宽受限系统(P0, 核心)
场景: Client(降分辨率→JPEG 编码) → 网络(传输) → Server(JPEG 解码 → CLIP →
头)。带宽 {0.5,1,2,5,10,20} Mbps, 截止 {100,200,500,1000} ms, 固定网络时延
{20,50} ms。简化模型: T_upload = 8·bytes/bw; T_total = T_encode + T_upload +
T_net + T_decode + T_preprocess + T_inference。计算耗时来自 E3 实测, 传输
耗时为模型估算, 二者必须区分标注。
策略: S0 固定高质量(Original+Q95); S1 全方法共用同一固定规则; S2 用源域
验证集建立 配置→(KB, Acc) 映射, 在给定带宽/截止下选预算内验证准确率最高
的配置, 锁定后在目标域测试(不得用目标域标签调配置); 另报目标域 Oracle
为上限, 与 S2 分列。
指标: Acc、平均上传字节、mean/P95 端到端延迟、Deadline Miss Rate、
Accuracy under Deadline、有效识别成功率(超时样本计入分母, 记为失败)。

### E6 扩展(P1, 仅估算)
WebP、模糊/噪声、JPEG 增强训练基线(CE+JPEGAug / DDO+JPEGAug)、真实网络
回放等只报告预计成本, 不启动。

## 5. 公平性规则(硬约束)

1. 不修改 DuPo 核心算法; 不改第三章实验协议; 不覆盖已有结果。
2. 不使用目标域数据选择超参 / λ / checkpoint / 编码配置。
3. 所有条件用同一套已确定模型; 不按压缩质量重新训练或选模。
4. 模型选择严格沿用第三章源域验证协议(综合得分 S_val)。
5. 负结果、性能反转、异常全部保留并报告; 不只挑 DuPo 获胜的子集。
6. 每个条件缓存记录: 数据集/域、图像 ID 与标签、变换参数、编码器版本、
   预处理参数、特征维度、样本顺序、指纹。

## 6. 环境审计后的实现决定 (v1.1, 2026-12-24, 跑任何条件之前锁定)

1. **复现基准口径**: Clean 基准锚定 `experiment_results/Ch3-Supplement/unified_main.md`
   (3 seeds mean±std, R_joint 选中强度), 不用论文表 3 的单 run/中位数口径
   (PACS DuPo 统一口径 88.10±1.86, 论文表 3 的 89.94 是单 run 最高)。
2. **种子**: 评估在缓存特征上进行, 成本与种子数无关, 因此直接评估全部 3 seeds
   (1,2,3), 报 mean±std 与逐种子配对差; 不做"单种子筛查"简化。
3. **方法清单**: 五核心 (CE-Only, DDO, DuPo-L, DuPo-V, DuPo) + 两个零额外编码
   成本的对照 (DDO-L2, DuPo-Rand) = 7 方法。头文件映射由代码读取
   source_selection_{ds}.json 的 R_joint 现场解析 (与 build_ch3_supplement.cell()
   同一逻辑), 不硬编码强度。
4. **扰动施加范围**: 每个 (数据集 × 条件) 编码三个样本子集:
   目标域 test (PACS art 2048 / CUB-P 3047, 主结果) + 源域 test (photo 334 /
   CUB 5790, 参照) + 源域 heldout_val (PACS 267 / CUB 1198, train_aug 划分,
   供 E5-S2 策略映射)。共 19 条件 × 2 数据集。
5. **E2 语义**: 先对原图做短边降采样 (仅当 min(w,h)>目标; LANCZOS, 保持宽高比),
   再走与训练完全相同的 CLIP 预处理 (Resize 224 BICUBIC → CenterCrop →
   Normalize)。分辨率条件不叠加 JPEG。
6. **E4 计费口径**: 传输对象 = 压缩图像本身, 成本 = 实际 JPEG 编码字节数
   (逐图记录, 各方法共享同一编码)。特征/概念激活传输属于扩展项 (E6), 不与
   E4 混算。
7. **缓存格式与隔离**: 条件特征缓存写到 `cache/nossdav2027/{ds}/`, 格式与
   `cache/{ds}_target_test.pt` 完全一致 (encode_image 原始 fp16 输出, 未归一化;
   归一化在模型 forward 内 float32 做 —— main_cached.py:20-22 口径)。绝不覆写
   cache/ 下任何既有文件 (calibration json 的 sha256 链锚定它们)。
8. **等价性闸门 (跑条件前必须全过)**:
   a. 用既有 `cache/{ds}_target_test.pt` 复算 7 方法×3 seeds, 与各
      target_eval.json 记录值逐 seed 一致 (容差 0.01pp, 预期精确为 0);
   b. 用本管线重编码 clean 并复算, 与 a 的逐 seed 结果一致 (容差 0.1pp);
   c. 3 seeds 均值与 unified_main.md 的 mean±std 一致 (打印对照)。
   任何一项失败: 停止, 排查后再继续。
9. **环境**: 解释器固定 `D:/anaconda3/envs/trl4060/python.exe`; CLIP 权重显式传
   `F:/CLIP-OOD/clip_weights/ViT-L-14.pt` (绝不触发默认下载); 不用 `-X utf8`;
   CUDA 编码与 E3 计时要求 GPU 独占 (跑前查同卡 python 计算进程)。
10. **统计**: 核心比较 (DuPo−DDO, DuPo−DuPo-V 等每质量档) 用逐图配对 bootstrap
    95% CI (10000 次重采样, 同图不同条件视为配对样本); 跨方法共享同一编码与
    特征, 差异只来自分类头。

## 7. Phase 2 附录 (v1.2, 2026-12-24, GPT 外审批准版, 跑前冻结)

### P2-A JPEG-Aug 训练对照 (P0)

- 视图: 对源域全训练集每图做 5 个真实 JPEG 重编码视图 (PIL, 4:2:0, 非 progressive),
  质量 ∈ {30,45,60,75,90}, 训练时每次访问均匀随机取一视图 (RandPair view_gen,
  seed×1000003+11 既有公平性约定)。真实图像重编码→冻结 CLIP 重提特征,
  禁止特征层模拟。缓存 cache/{ds}_train_aug_jpeg.pt (L2 归一化 fp16, 与 train_aug 同式)。
- 三臂 (λ_aug_ce=1, 其余训练条件与第三章 COMMON 逐项一致: 100 epochs / lr=wd=1e-4 /
  batch 128(PACS)·256 / model_selection=final / --target_eval none / --save_head
  --no_save_model / train_subset_cache + source_val_cache):
  1. CE+JPEGAug: α=0;
  2. DDO+JPEGAug: α = DDO 论文口径 (PACS 1, CUB 2, 从 selection json 解析);
  3. DuPo+JPEGAug: hybrid, λ = DuPo 论文口径强度 (PACS 2×, CUB 4×, 从
     Hybrid-ISDA calibration_{ds}.json 取 repr(float(scan[mult])))。
- 预注册性质: 增强质量集合与强度均为预先固定的单一配置, 无搜索, 不根据目标域结果
  调整。3 seeds。presets 先登记 + 批次指纹 + git 提交后才开训。
- 报告: clean / 各 JPEG 档 / 退化 / Rate-Accuracy / 等精度节省 / 训练成本增量;
  与无增强对应方法逐 seed 配对比较。

### P2-B 加密传输配置 (P0)

- 密集质量轴 (原始分辨率): 新增 q ∈ {5,15,25,35,45,55,65,70,80,90}, 与 Phase 1 的
  {10,20,30,40,50,60,75,85,95} + clean 合成 20 个原始分辨率配置。逐图记录实际字节,
  若与原图盘上字节完全相同则记 bytes_equal_original (识别重复变换, 不做特征级去重)。
- 联合配置: q∈{95,75,50,30,10} × 短边∈{384,256,160,96} (先降采样 LANCZOS 再 JPEG),
  加上已有的原始分辨率列与 clean 共 25 个逻辑配置。原图较小 → 高分辨率档可能大量
  退化为恒等变换, 按实测 (final 短边, bytes) 如实报告, 不预设重编码更小。
- 范围: PACS/CUB 的 target_test + source_test + heldout_val 全部新条件。

### P2-C E4b 更高等精度目标 (P0)

- 保留 CE-clean 锚 (−1/−2/−3/−5/−10pp); 新增 DDO-clean 锚:
  {DDO clean, −0.5, −1, −2, −3, −5, −10}pp, 全方法共享同一绝对目标。
- 输出: 最低实测字节配置 (含对应 cond 名)、实际达到精度、vs DDO / vs 最强 JPEG-Aug
  的节省、逐 seed 独立结果。
- 统计: 逐图配对 bootstrap (B=2000, 图像级重采样), 每次重采样后重做最低成本配置
  选择, 记录无法达标比例; Saving 的 95% CI 取重采样分布 2.5/97.5 分位。
- Oracle frontier 与源域可部署策略分列, 不得混用。

### P2-D E5 策略扩展 (P0)

- S3 保守尺寸策略: 配置 c 可行 iff 源域 P95 编码字节延迟 ≤ deadline; 在可行集内取
  源域验证 acc 最高者; 可行集空 → 回退最低平均字节配置 (记录回退)。
- S4 有效成功率最大化策略: 在源域 heldout_val 上逐图估计
  P(correct ∧ est-latency≤deadline) (correct 取 3 seeds 均值, est-latency 用逐图
  val 字节), 取最大者; 全零可行 → 回退最低字节配置 (记录)。
- 所有方法共享候选集与网络条件; 每策略报告 mean KB / mean & P95 latency /
  miss rate / acc / eff-acc / gap-to-Oracle; 分开报告"同模型换策略"与"同策略换
  模型"两个视角。

### P2-E S2 失效分析 (P0)

全 (数据集×带宽×deadline) 网格汇总: S2 选择算法逐步复述; 误差分解
A 体积估计偏差 (val mean bytes vs target mean bytes, 逐配置)、B 跨域精度偏差
(val acc vs target acc)、C 平均延迟 vs P95 尾部超时、D 候选集稀疏、E 优化目标
(val acc) 与指标 (eff acc) 不一致 (以 S4 对照量化); S2 vs S1 逐格胜平负;
S2 判不可行但实际存在有效配置的清单。

### P2-F 扩展与调查 (P1/P2)

- LADV + LADA: Phase 1 同款 19 条件 × 3 子集 (头已齐, 只编码评估); 时间允许再加
  密集/联合轴。
- 高分辨率原图调查: 检查 LADV/LADA/AwA2 及 CUB/PACS 是否存在更高分辨率原图;
  禁止人工放大充当高分辨率。
- 真实系统验证: 仅产出环境可行性 + 方案文档 (HTTP 上传/真实编解码/可控带宽/
  墙钟计时), 与模拟分开报告; 本期不实施。
- DRAT 轻量自适应传输: 仅在 S2/S3/S4 失效分析后产出方案书 (算法/复杂度/部署
  成本/预计收益), 提交外审后才允许大规模实验。客户端不得运行完整 CLIP,
  不得用目标域标签拟合。

## 8. 修订记录

- 2026-12-24 v1: 初版(基于 GPT 外审协议 + 论文 Table 2/3 基准)。
- 2026-12-24 v1.1: 环境审计完成后锁定实现决定 (口径/种子/方法/范围/E2 语义/
  E4 计费/缓存隔离/三重闸门/环境/统计), 此后才允许运行任何扰动条件。
- 2026-12-24 v1.2: GPT 外审批准 Phase 2, 冻结 P2-A~P2-F 附录 (JPEG-Aug 三臂/
  密集质量轴/联合配置/E4b 高目标/S3/S4/失效分析/扩展调查), 此后才允许 Phase 2
  训练与编码。
- 2026-12-24 v1.3: GPT 外审复核后修订 E4b 统计口径 —— bootstrap 增加 pair 模式
  (每次重采样重算 DDO clean 锚, 消除 fixed 口径在 Δ=0 处 33–47% 的 DDO survivor
  不可行偏倚), fixed 口径保留并标注 survivor 条件性; 对照分类强化为"最强外部对照
  (DDO+JPEGAug/CE+JPEGAug)"与"自身扩展 (DuPo+JPEGAug)"两级, 不得混用。
