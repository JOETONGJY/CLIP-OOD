# 第四章第二轮初筛与 GLM 并行任务

2026-12-16。目标是筛选 SRDA 替代方案。以下为源域适配版实验，不代表各论文原算法在本任务中的性能。没有修改原 DDO 或 Free 的训练代码。

## 1. 同协议比较

复用 I0、I7ddo 的 r2 最终检查点，种子 1/2/3。源域 train_core 拟合，独立 heldout_val 记录 clean、aug，测试时只用单张图像。六数据集等权，PACS 从 Photo 出发、OfficeHome 从 Real 出发，各自三个未见域等权。10 个域对 × 2 个基座 × 3 个种子的 60 个基线逐项与上轮核对一致。原文数值见 [LanCE 表 1、图 4](https://openaccess.thecvf.com/content/CVPR2025/papers/Zeng_Explaining_Domain_Shifts_in_Language_Concept_Erasing_for_Interpretable_Image_CVPR_2025_paper.pdf)。78.11 为按本研究六项汇总所得。原文与本地的训练集划分和增强不同，归因需看本地对照。

|路线|单独|与 Free 组合|单独相对原文|组合相对本地 Free|组合超本地 Free 的数据集数|
|---|---:|---:|---:|---:|---:|
|本地原头|76.52|78.65|−1.59|0|—|
|岭回归|73.67|73.87|−4.44|−4.78|1|
|DS-AL 双激活|74.74|75.62|−3.37|−3.03|1|
|ProKeR 核残差|76.82|78.11|−1.29|−0.54|2|
|LDC 混淆校正|76.06|77.48|−2.05|−1.17|0|
|CBM-Suite 非线性重建|75.03|75.43|−3.08|−3.22|0|
|类内白化原型头|79.23|80.84|+1.12|+2.19|6|
|类内白化 + BiMC 校准|79.26|80.85|+1.15|+2.20|6|
|上轮配对概念判别头|80.16|81.13|+2.05|+2.48|6|
|合并增强普通 LDA|79.62|80.84|+1.51|+2.19|6|

## 2. 各论文与实际移植范围

- [DS-AL，AAAI 2024](https://ojs.aaai.org/index.php/AAAI/article/download/29670/31145)。在中心化并归一的概念上共享 512 维随机投影，ReLU 主流用岭回归预测中心化标签，Tanh 支流拟合剩余误差。批量求解，未做增量更新。相对单 ReLU 支流，双流有 Free 时仅 +0.52。
- [ProKeR，CVPR 2025，式 13–15](https://openaccess.thecvf.com/content/CVPR2025/papers/Bendou_ProKeR_A_Kernel_Perspective_on_Few-Shot_Adaptation_of_Large_Vision-Language_CVPR_2025_paper.pdf)。以原分类器归一分数为先验，线性核与 512 维随机傅里叶特征近似的 RBF 核拟合残差。相对去先验的同核模型，组合 +2.46，但仍不及原 Free。
- [LDC，CVPR 2025，ICD 模块](https://openaccess.thecvf.com/content/CVPR2025/papers/Li_Logits_DeConfusion_with_CLIP_for_Few-Shot_Learning_CVPR_2025_paper.pdf)。学习从现有 logits 减去类别混淆残差，交叉熵加 0.1 倍平均绝对残差。省略视觉中间层与自适应融合。
- [CBM-Suite，CVPR 2026，§4.2](https://openaccess.thecvf.com/content/CVPR2026/papers/Tapli_Rethinking_Concept_Bottleneck_Models_From_Pitfalls_to_Solutions_CVPR_2026_paper.pdf)。改为概念到概念的两层 ReLU 网络，随机增强输入重建干净概念，联合分类和弹性网。未重建原文的图像编码器或概念集筛选。两个神经网络都用 AdamW、24 轮、每轮每图抽一个视图、批量 512、学习率 0.003。
- [Controllable Feature Whitening，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Cho_Controllable_Feature_Whitening_for_Hyperparameter-Free_Bias_Mitigation_ICCV_2025_paper.pdf)。借用重加权白化，改为类别等权的概念空间变换，不使用原文偏差属性与双编码器。对每类干净和增强概念计算中心，减去各类中心估计共享类内散布 S。用 (S + tr(S)/K · I) 的逆平方根对减去全局中心的概念白化，再逐样本归一。干净原型与增强原型分别归一后相加，以余弦相似度分类。K 为概念数。
- [BiMC，CVPR 2025，式 3](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Enhancing_Few-Shot_Class-Incremental_Learning_via_Training-Free_Bi-Level_Modality_Calibration_CVPR_2025_paper.pdf)。将干净类中心作为参考库，按增强原型到各干净原型的余弦相似度做 softmax，系数 10。用加权参考替代同类干净中心。只移植视觉原型校准。无白化时单独 50.92、组合 57.42，加入类内白化后比固定同类原型仅多 0.007 个百分点，不能单独主张创新。

## 3. 应保留的候选和风险

|数据集|LanCE|类内白化|白化 + Free，均值 ± 样本标准差|上轮配对头 + Free|
|---|---:|---:|---:|---:|
|CUB|59.60|57.04|64.94 ± 0.50|63.84|
|AWA2|87.66|87.78|87.82 ± 0.74|87.54|
|LADA|80.00|81.96|83.18 ± 0.31|81.93|
|LADV|68.01|69.50|71.33 ± 0.31|71.89|
|PACS|89.75|92.59|91.95 ± 0.58|96.33|
|OfficeHome|83.64|86.53|85.82 ± 0.06|85.24|

白化头无 Free 时是确定性解，不能视作三次独立训练。组合相对本地 Free 的 18 个配对均值有 17 个为正，PACS 一次 −0.09。AWA2 对原文仅 +0.16，落在种子波动范围内。Free 加到白化头后在 PACS、OfficeHome 回退。不能宣称全面显著提升。

有 Free 时，未经白化的原型 57.12、总体白化 79.62、类内白化 80.84。只用干净概念拟合类内白化 80.54。改用匹配增强差分加干净类内散布 80.83。类内白化与上一轮共享度量的数学关系紧密，适合做替代分类头，不宜包装成两个独立创新。与合并增强 LDA 的 80.8355 相比只有 +0.0062。保留上轮配对头为平均准确率主候选，白化头为备选。不要逐数据集择优拼表。

## 4. 可复制给 GLM 的并行任务

所有 session 在 F:\CLIP-OOD 下运行。以下各段先设置变量。不要修改共用训练代码、已有缓存或结果。单机 RTX 4060 8GB 上建议只开一个 GPU 训练进程，其他 session 同时做 CPU 分析。如果分在不同显卡或主机，可按数据集拆训练，确保共享文件路径隔离。

~~~powershell
$py = 'D:/anaconda3/envs/trl4060/python.exe'
~~~

### Session A，优先，训练随机性确认

执行前检查 seed 4、5 是否已有相同任务运行。与上一轮清单中的训练任务相同，只跑一次。共 24 次训练。新评估脚本同时支持上轮与本轮方案，不必分别重训。

~~~powershell
& $py run_i_matrix_phase1.py --datasets CUB,PACS,AWA2,LADA,LADV,OfficeHome --arms I0,I7ddo --seeds 4,5 --run_suffix r2
if ($LASTEXITCODE -ne 0) { throw "training failed" }
& $py run_ch4_candidates.py --methods proto metric --seeds 4 5 --target --out experiment_results/glm_a_s45.json
if ($LASTEXITCODE -ne 0) { throw "evaluation failed" }
& $py report_ch4_candidates.py experiment_results/glm_a_s45.json
~~~

返回新种子 JSON、失败记录和逐数据集结果。比较 base、within_mean、metric、pooled。种子 4、5 没有旧参考表，需另核验训练配置和检查点。先独立报告新种子，再合并。勿按结果调参。

### Session B，CPU 可立即并行，核查结论

读取 experiment_results/ch4_compare_v1.json。独立写 glm_b_audit.py，按 seed → 域等权 → 数据集等权重建主表。对每个数据集输出 within_mean、metric、pooled 相对 base 的配对差及标准差。另做逐个剔除数据集的敏感性分析，尤其剔除 PACS，输出 experiment_results/glm_b_audit.md。禁止将同一无 Free 确定性解作三次独立样本。

### Session C，CPU 可立即并行，机制诊断

独立写 glm_c_geometry.py。仅从 train_core 取 CUB、PACS、AWA2 的原始与增强概念，比较总体、类内、增强差分散布的特征谱、有效秩和类间中心距离变化。比较白化前后同图增强的余弦漂移与最近异类原型间隔。只读旧输入，独立输出 experiment_results/glm_c_geometry.json，不读取目标标签做选参。CPU 上生成概念请在独立进程启动前设置 CUDA_VISIBLE_DEVICES=-1，注明与历史 GPU 编码的精度差异。

### Session D，第二张卡或排队，概念解释性核查

独立实现 glm_d_intervene.py。先确认 CUB 属性与概念列逐项映射，映射无法验证则明确记录，禁止按目标集最佳列匹配。固定 Free，在同一来源的概念向量上比较原头、配对头和白化头。用源域留出样本做概念干预和随机同数量概念对照，固定训练统计，不重拟合分类器。输出 experiment_results/glm_d_intervene.md，记录干预定义、覆盖率及变化。

## 5. 本轮复现

~~~powershell
& $py -m unittest tests_ch4_candidates tests_concept_metric
& $py run_ch4_candidates.py --methods ridge dsal proker ldc cbm --target --out logs/ch4_first_recheck.json
& $py run_ch4_candidates.py --methods proto metric --target --out logs/ch4_compare_recheck.json
& $py run_ch4_candidates.py --methods proto --clean-only --target --out logs/ch4_clean_recheck.json
& $py report_ch4_candidates.py experiment_results/ch4_candidates_v1.json experiment_results/ch4_compare_v1.json experiment_results/ch4_proto_clean_v1.json
~~~

评估器默认只跑源域，指定 --target 才读目标缓存。输出文件已存在会拒绝覆盖。跨方法初筛已多次查看同批目标结果，属于探索性比较。新种子不能代替新域外部验证。
