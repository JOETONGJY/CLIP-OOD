# 第四章 X3 双路概念判别头与独立验证任务

## 1. 建议的论文主线

同一个概念在冻结模型中保留了预训练阶段形成的语义联系，在源域适配后又能反映当前类别之间的区别。第四章研究如何让分类器同时利用这两种信息。Free Adapter 负责学习源域特征，双路概念判别头 X3 负责将原始概念与适配概念共同用于决策。

使用同一组概念文本 E。冻结分支输入 r = E z，适配分支输入 c = E (z + Adapter(z))。两路均只读概念响应，使用同一个源域 train_core，不依赖测试批次。无 Free 时令 c = r，可以单独考察分类头。训练 Free 时沿用历史 DDO 训练头，训练后用 X3 替换分类头，无需重新训练视觉编码器。

- 原始分支用干净训练集均值中心化每个概念，再逐样本 L2 归一化。对每个类别，计算白化空间中的方向相似度。省去对所有类别相同的查询长度因子，后续标准化消去该因子。
- 适配分支直接使用概念响应，用带类别偏置的线性判别分数保留距离信息，复用 X1。
- 每路独立拟合 M = S/tr(S) + D/tr(D) + λI/K。S 为类内散布，D 为同图增强差分的二阶矩之和，K 为概念数。类别中心 μ 仅用干净样本。令 w = M⁻¹μ。原始路得分为 wᵀx / √(μᵀw)，适配路为 wᵀc − μᵀw/2。原始路 λ=0.01，适配路 λ=1。两组分数各自减去该样本的类别均值、L2 归一化后等权相加。无需学习融合权重。
- 第三章修改优化目标，第四章改变概念分类结构。建议突出两路表示与决策规则的互补，二阶统计和等权融合属于既有技术。是否构成文献层面的新颖性尚需进一步核查。

## 2. 正文建议用表

复用 r2 五个训练种子，先在每个种子内按目标域等权，再按六数据集等权。± 为种子间样本标准差。无 Free 的 X3 为确定性拟合。PACS 为 Photo 到三个未见域，OfficeHome 为 Real 到三个未见域。LanCE 外部对照取 [CVPR 2025 论文表 1、图 4](https://openaccess.thecvf.com/content/CVPR2025/papers/Zeng_Explaining_Domain_Shifts_in_Language_Concept_Erasing_for_Interpretable_Image_CVPR_2025_paper.pdf)，六项平均自行汇总。训练划分和增强与原文有差异，消融看本地对照。

|方法|CUB|AWA2|LADA|LADV|PACS|OfficeHome|平均准确率 %|
|---|---:|---:|---:|---:|---:|---:|---:|
|LanCE 原文|59.60|87.66|80.00|68.01|89.75|83.64|78.11|
|本地基线|55.47|85.87|81.17|68.21|85.21|80.47|76.07 ± 0.63|
|Free|61.71|85.13|81.57|68.77|91.34|83.30|78.64 ± 0.19|
|X3|64.23|88.32|82.84|71.70|94.36|87.34|81.47|
|X3 + Free|66.23|88.52|83.12|72.48|96.14|87.50|82.33 ± 0.16|

X3 与完整模型相对原文分别高 3.36、4.22 个百分点。完整模型比 Free 高 3.70，30 个数据集与种子配对均为正；比 X3 高 0.87，26/30 为正，六项均值均为正。剔除 PACS 后仍分别高 3.47 与 0.68。结论限于平均准确率和本实验，不主张超加性或各数据集统计显著。

## 3. 哪些对照支撑结构设计

|固定使用 Free 的对照|六集平均 %|
|---|---:|
|只读适配概念，X1|81.20|
|双头都读适配概念|81.30|
|两路分别读原始和适配概念，都用角度评分|81.09|
|两路分别读原始和适配概念，都用距离评分|81.77|
|原始路距离、适配路角度|81.58|
|原始路角度、适配路距离，X3|82.33|

双头只读适配概念与完整模型相差 1.03 个百分点。不同决策规则搭配的收益包含输入归一化与正则强度的差异，不能全部归因于角度公式。两路只用干净训练样本拟合时为 81.64，合并增强拟合为 82.32，配对拟合为 82.33。现有证据支持增强信息的价值，无法证明精确配对独有优势。保留强对照，避免将微小差值写成创新贡献。

## 4. 证据范围

最初在种子 1–3 的源域留出集筛选单路方案，按 clean 和七视图均值各占一半选参数。看过六集目标结果后才提出双路组合，属于探索性开发，五种子只确认训练波动。下一步在新任务上固定方案检验，禁止据测试精度调整强度、权重、种子和统计口径。双路是否具有更强的概念语义解释性需另测。

复核入口和原始产物如下。禁止覆盖现有结果。

~~~text
F:\CLIP-OOD\model\reference_head.py
F:\CLIP-OOD\model\joint_readout.py
F:\CLIP-OOD\model\concept_metric.py
F:\CLIP-OOD\run_joint_readout.py
F:\CLIP-OOD\audit_reference_head.py
F:\CLIP-OOD\experiment_results\joint_src123.json
F:\CLIP-OOD\experiment_results\joint_eval_all.json
F:\CLIP-OOD\experiment_results\reference_eval_all.json
F:\CLIP-OOD\experiment_results\reference_controls.json
F:\CLIP-OOD\experiment_results\reference_summary.json
~~~

## 5. 给 GLM 的任务

### Session A，优先，GPU 独立验证

工作目录 F:\CLIP-OOD。固定 DomainNet Real → Painting。该任务仅一个目标域，不与 LanCE 多目标平均直接比较。已在本地核对训练缓存共 120906 条、345 类，标签与训练清单逐条一致，概念 390 个。未运行完整增强缓存、训练或最终评估。本项目其他章节用过 DomainNet，本轮验证范围仅指 X3 新域对。预计耗时主要来自约 97 万个视图编码，建议单独占用显卡。

先读 F:\CLIP-OOD\confirm_reference_domainnet.py 和 F:\CLIP-OOD\build_split_aug_cache.py。检查实际原图、标签、显存和磁盘。完整缓存脚本会覆盖同名缓存，若已有缓存先检查并复用，不能覆盖。已有任务运行时勿重复启动。缓存生成如需分块续跑可另写脚本，保持划分与增强一致。不要在正式缓存路径运行 --smoke。每阶段确认返回码。训练采用原 I0、I7ddo，100 轮最终权重，seed 1–3，不用目标域选参。

~~~powershell
Set-Location -LiteralPath 'F:\CLIP-OOD'
$py = 'D:\anaconda3\envs\trl4060\python.exe'
if (!(Test-Path 'cache/DomainNet_train_aug.pt')) {
    if (Test-Path 'cache/DomainNet_train_aug_meta.json') { throw 'Check orphaned metadata first' }
    & $py build_split_aug_cache.py --dataset DomainNet --full_train --batch 32
    if ($LASTEXITCODE -ne 0) { throw 'Cache failure' }
}
& $py confirm_reference_domainnet.py --check
if ($LASTEXITCODE -ne 0) { throw 'Validation failure' }
& $py run_i_matrix_phase1.py --datasets DomainNet --arms I0,I7ddo --seeds 1,2,3 --run_suffix r2
if ($LASTEXITCODE -ne 0) { throw 'Training failure' }
& $py confirm_reference_domainnet.py --out experiment_results/glm_x3_domainnet.json
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failure' }
~~~

请检查新训练结果与检查点逐一对应，报告 base、free、x3、x1_free、x3_free 的逐种子值和配对差，确定性 x3 单列。保留日志和任何异常。若资源不足或需修补接口，请独立新建 glm_x3_ 前缀文件，不改核心公式，记录差异。交付 F:\CLIP-OOD\doc\GPT\GLM_X3_DomainNet.md。

### Session B，可并行，CPU 核查

读取 F:\CLIP-OOD\experiment_results\reference_controls.json。独立复算第 2、3 节，核对 F:\CLIP-OOD\experiment_results\codex_ch4_five.json，逐目标域、逐数据集报告增益和去除单个数据集的敏感性。避免把确定性结果看成五次独立样本。交付 F:\CLIP-OOD\doc\GPT\GLM_X3_独立核查.md。无需重训。

### Session C，可并行，CPU 机制验证

在独立进程设 CUDA_VISIBLE_DEVICES=-1。只读 CUB、PACS、OfficeHome 的源域留出集与五种子 I7ddo 检查点。按 F:\CLIP-OOD\model\reference_head.py 拟合固定 X3。统计原始角度路和适配判别路各自单独答对、共同答对、同时答错的样本比例，以及融合对各类分歧样本的挽回率。分别报告干净和七种增强的结果。只使用 train_core 拟合，记录 CPU 文本编码与历史 GPU 的精度差异。不要调权重或读取目标标签。交付 F:\CLIP-OOD\doc\GPT\GLM_X3_分支互补性.md 与独立原始 JSON。
