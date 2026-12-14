# 第四章 CCFP 实现接口与数据事实报告

**性质**：为 GPT 的 CCFP 公式级设计提供工程事实依据（外审 2026-12-14 阶段指令第二阶段交付物）
**生成方法**：ccfp-fact-sheet workflow（4 个事实提取员按 A/B/C/D 维度回答外审全部 23 问 + 4 个对抗抽检员独立复核：抽查 19 条、确认 12、dispute 7 条已按 id 挂回对应事实并标注修正）
**铁律**：每条事实附当前代码 file:lines 与原文引用；张量形状/归一化断言经解释器对实际缓存文件实测；读不出的如实进 gaps
**置信度分级**：数据实测（解释器对缓存/checkpoint 实测）> 代码实测（解释器对代码行为实测）> 代码通读 > 推断

---

## 一、维度 A · 数据来源

### A1 cache/CUB_train.pt 的 feats 形状/dtype/是否 L2 归一化 (实测行范数)、labels/attrs 含义与 dtype

实测 (torch 2.9.1, D:/anaconda3/envs/trl4060/python.exe): cache/CUB_train.pt 顶层仅 3 个键 ['feats','labels','attrs']。feats=(5990,768) torch.float16, 未做 L2 归一化 —— 实测行 L2 范数 min=15.710938, max=21.296875, mean=18.171875 (即 CLIP encode_image 的原始 fp16 输出; L2 归一化在模型 forward 里按 float32 做)。labels=(5990,) torch.int64, 含 200 个唯一类别, 取值 0..199 (annos 里 cls_label-1)。attrs=(5990,312) torch.float32, 实测全零 (max abs = 0.0): CUB 数据集 __getitem__ 恒返回零属性向量 (cub_data.py L87 'CUB 没有 concept label'), 312 维 = cub_concepts.txt 的 len(concept2id)=312 (该文件 readlines 计 312 行, 末行无换行符故 wc -l 报 311)。写入端 encode_features.py 用 shuffle=False 的 DataLoader 逐 batch 追加, 样本顺序 = 数据集 annos (cub_train.txt) 顺序。

置信度：**数据实测**
> F:\CLIP-OOD\encode_features.py:36-40
> ```
> torch.save({
>         'feats': torch.cat(feats).cpu(),   # fp16 (N, 768), encode_image 原始输出(未归一化)
>         'labels': torch.cat([l.view(-1) for l in labels]).long(),
>         'attrs': torch.cat([a.view(a.size(0), -1) for a in attrs]).float(),
>     }, out_path)
> ```
> F:\CLIP-OOD\main_cached.py:20-22
> ```
> 两份缓存的归一化方式不同: cache/<ds>_train.pt 是编码器原始输出 (未归一化, 归一化在模型 forward 里按 float32 做),
> cache/<ds>_train_aug.pt 是 L2 归一化后的 fp16。两者走的是同一条 forward 路径, 差别只有 fp16 舍入
> ```
> F:\CLIP-OOD\main_cached.py:109-111
> ```
> self.feats = d['feats']    # fp16 (N,768)
>         self.labels = d['labels']  # long (N,)
>         self.attrs = d['attrs']    # float (N,C)
> ```
> F:\CLIP-OOD\data\CUB\cub_data.py:84-87
> ```
> label = int(cls_label) - 1
> 
>         # CUB 没有 concept label
>         attr_label = torch.tensor([0] * len(self.concept2id))
> ```

### A2 cache/CUB_train_aug.pt 顶层键、clean_feats/aug_feats 结构、aug_feats 有几个视图及各视图形状、是否归一化 (实测)、split 键内容

实测: 顶层键为 ['clean_feats','aug_feats','labels','image_paths','split']。clean_feats=(5990,768) float16, 实测行 L2 范数 min=0.999822 / max=1.000177 / mean=1.000000 —— 已 L2 归一化 (编码器 float32 输出归一化后存 fp16)。aug_feats 是 dict, 含 7 个视图: solarize / equalize / posterize / autocontrast / grayscale / blur / colorjitter, 每个视图均为 (5990,768) float16 且全部 L2 归一化 (实测各视图行范数均在 0.9998~1.0002, 无零行)。labels=(5990,) int64; image_paths 是长度 5990 的相对路径列表 (如 '001.Black_footed_Albatross/Black_Footed_Albatross_0009_34.jpg', 与 meta 的 train_list=data/CUB/cub_train.txt + image_root 对应)。split 为 dict, 含两个 python list (非 tensor, 代码侧用 torch.as_tensor(...,dtype=long) 转换): train_core=4790 个全局下标、heldout_val=1200 个全局下标, 实测两者不相交、并集恰为 0..5989 全体、各自升序 (builder 的 stratified_split 返回 sorted tensor)。meta json 记录: seed 42 按类分层 80/20、ViT-L/14、7 种扰动的参数与逐样本固定 seed (20261126+index)。

置信度：**数据实测**
> F:\CLIP-OOD\build_split_aug_cache.py:172-173
> ```
> f0 = clip_model.encode_image(torch.stack([preprocess(p) for p in pils]).to(args.device)).float()
>             f0 = (f0 / f0.norm(dim=-1, keepdim=True)).half().cpu()
> ```
> F:\CLIP-OOD\build_split_aug_cache.py:190-191
> ```
> torch.save({"clean_feats": clean, "aug_feats": aug, "labels": labels,
>                 "split": {"train_core": tr, "heldout_val": va}}, out)
> ```
> F:\CLIP-OOD\cache\CUB_train_aug_meta.json:72-79
> ```
> "split": {
>   "ratio": 0.8,
>   "seed": 42,
>   "method": "stratified by class",
>   "n_train_core": 4790,
>   "n_heldout_val": 1200,
> ```
> F:\CLIP-OOD\build_split_aug_cache.py:64-65
> ```
> def stratified_split(labels, ratio=0.8, seed=42):
>     """按类分层。逐类用独立 rng，类别顺序稳定；返回 (train_core, heldout_val) 的升序 LongTensor。"""
> ```
> F:\CLIP-OOD\main_cached.py:274-277
> ```
> out = {"cache": path, "cache_sha256": sha, "split_name": "heldout_val", "n": int(idx.numel()),
>                "clean": run(d["clean_feats"][idx]), "aug": {}}
>         for aug_name, t in d["aug_feats"].items():
>             out["aug"][aug_name] = run(t[idx])
> ```

### A3 原始与增强是否逐图片严格对应: 实测 train_aug 的 clean_feats 与 cache/CUB_train.pt feats 在同下标的范数差/余弦 (判断是否同一图片的两次编码), labels 是否一致

是, 逐图片严格对应 (同一下标 = 同一张图片的两次 CLIP 编码, 差异仅为 'float32 下 L2 归一化 + fp16 舍入')。实测: 两份 labels 逐位相等 (torch.equal = True); 同一下标在各自归一化后的余弦相似度 min=0.999949, p1=0.999996, median=0.999999, mean=0.999999; 归一化空间逐样本相对 L2 误差 median=1.321e-03, max=1.010e-02 —— 与 main_cached.py 文档串中预告的 '逐样本相对误差中位数 1.3e-3' 一致 (该文档串本身是本仓库当前代码的一部分)。注意: 若直接拿未归一化的 CUB_train.feats 与已归一化的 clean_feats 比较会得到约 0.94 的相对误差, 这是归一化差异 (范数约 18 vs 1), 不是不同图片。佐证: (1) AugPairFeatureDataset/_make_train_subset/knowledge_bank 三处都有 '标签逐位相等, 否则不能配对' 的硬断言; (2) CUB aug 缓存带 5990 条 image_paths。唯一保留: 构建 CUB 这份缓存的原始脚本未入库 (build_split_aug_cache.py L3-4), 逐图对应由上述实测 + meta + 断言共同支撑, 而非由原始构建代码直接证明。

置信度：**数据实测**
> F:\CLIP-OOD\main_cached.py:21-22
> ```
> cache/<ds>_train_aug.pt 是 L2 归一化后的 fp16。两者走的是同一条 forward 路径, 差别只有 fp16 舍入
> (2026-11-26 实测: 逐样本相对误差中位数 1.3e-3, 对 27 个分类头在 heldout_val 上的 Acc 影响不超过 0.08 个百分点)。
> ```
> F:\CLIP-OOD\main_spda.py:216-219
> ```
> assert torch.equal(a["labels"].long(), self.labels.long()), \
>             "aug 缓存与训练缓存标签不一致: 样本顺序不同, 不能配对"
>         assert len(a["aug_feats"]) == 7, \
>             f"aug 缓存视图数 {len(a['aug_feats'])} != 7 (§2o 配对视图协议)"
> ```
> F:\CLIP-OOD\model\knowledge_bank.py:91-92
> ```
> assert torch.equal(torch.as_tensor(aug["labels"])[idx], labels), \
>             "aug 缓存与 train 缓存样本顺序/标签不一致"
> ```
> F:\CLIP-OOD\build_split_aug_cache.py:133-139
> ```
> labels = torch.load(os.path.join("cache", f"{a.dataset}_train.pt"), map_location="cpu")["labels"].long()
>     assert len(ds) == len(labels), f"数据集 {len(ds)} 与缓存 {len(labels)} 长度不一致"
>     # 抽样核对“annos 顺序 = 缓存顺序”（两处标签都对得上才继续）
>     rng = np.random.default_rng(0)
>     probe = rng.choice(len(labels), size=min(64, len(labels)), replace=False)
>     bad = [int(i) for i in probe if int(ds.annos[int(i)].split(",")[1]) != int(labels[int(i)])]
>     assert not bad
> ```
> F:\CLIP-OOD\build_split_aug_cache.py:3-4
> ```
> CUB 的这一份（cache/CUB_train_aug.pt）是 P1 时做的，脚本没有入库；P4 要在 AwA2 / LADV / PACS 上
> ```

### A4 train_core 索引映射: main_cached.py 的 _make_train_subset 与 model/knowledge_bank.py 的 _load_train_core 中 idx 的来源、维度、与 feats 的对应关系 (全局下标还是子集局部下标), AugPairFeatureDataset (main_spda.py) 取子集时用哪种

idx 的唯一来源是增强缓存 aug["split"]["train_core"] (Python list → torch.long 一维 tensor, CUB 维度 4790), 语义是【全量训练缓存的全局下标】(取值 0..5989, 代码有 0<=idx.max()<N 的越界断言), 不是子集局部下标。三处映射方式: (1) main_cached._make_train_subset: 全局 idx 逐项核对 (无重复/与 heldout 不相交/并集=全集/子集标签与训练缓存逐位一致) 后 FeatureDataset(train_cache, index=idx) —— index 物化为新张量 v[index], 得到的子集数据集内部使用【局部下标 0..4789】, 局部位置 i ↔ 全局 idx[i]; (2) knowledge_bank._load_train_core: 同样取全局 idx, 返回四元组 (feats[idx] 局部, labels[idx] 局部, idx 全局, split_sha) —— 调用方 build_knowledge_bank 的类内下标 cls_idx 是【局部】的, CDG 计算增强视图差分时用 sel = idx[cls_idx[c]] 把局部映射回全局 (注释原话 'train_core 局部下标 → 全局原始下标'), 因为 clean_feats/aug_feats 都在完整训练集索引空间; (3) AugPairFeatureDataset (main_spda.py): __init__ 先断言 aug 缓存与训练缓存 labels 逐位相等, 然后把同一个全局 index tensor 同时施加到 self.feats (训练缓存) 和 self.views (增强视图) 上 —— 即取子集用的也是【全局下标】, 且两边同步物化, 配对关系不因子集化错位; 其调用点 main_cached._prepare_datasets 在 lambda_aug_ce>0 时从 subset_path 的 split['train_core'] 构造 aug_index 传入。

置信度：**代码实测**
> F:\CLIP-OOD\main_cached.py:234-249
> ```
> aug = torch.load(subset_path, map_location="cpu", weights_only=False)
>         idx = torch.as_tensor(aug["split"]["train_core"], dtype=torch.long)
>         val_idx = torch.as_tensor(aug["split"]["heldout_val"], dtype=torch.long)
>         n = len(full_ds.labels)
>         assert idx.numel() > 0 and int(idx.min()) >= 0 and int(idx.max()) < n, "train_core 下标越界"
>         ...
>         return FeatureDataset(train_cache, index=idx), info
> ```
> F:\CLIP-OOD\main_cached.py:106-108
> ```
> d = torch.load(cache_path, map_location="cpu")
>         if index is not None:                                    # P1: 只取子集 (按给定下标物化为新张量)
>             index = torch.as_tensor(index, dtype=torch.long)
>             d = {k: v[index] for k, v in d.items() if torch.is_tensor(v)}
> ```
> F:\CLIP-OOD\model\knowledge_bank.py:34-49
> ```
> d = torch.load(train_cache, map_location="cpu", weights_only=False)
>     feats = d["feats"].float()
>     labels = torch.as_tensor(d["labels"]).long()
>     split_sha = None
>     if subset_path:
>         split = torch.load(subset_path, map_location="cpu", weights_only=False)["split"]
>         idx = torch.as_tensor(split["train_core"], dtype=torch.long)
>         ...
>     else:
>         idx = torch.arange(labels.size(0))
>     feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
>     return feats[idx], labels[idx], idx, split_sha
> ```
> F:\CLIP-OOD\model\knowledge_bank.py:95-100
> ```
> sel = idx[cls_idx[c]]                    # train_core 局部下标 → 全局原始下标
>             d_parts = []                             # (clean/aug 均为完整训练集索引空间)
>             for _vn, v in aug["aug_feats"].items():
>                 zv = v[sel].float()
>                 zv = zv / zv.norm(dim=-1, keepdim=True).clamp_min(1e-8)
>                 d_parts.append(zv - clean[sel])
> ```
> F:\CLIP-OOD\main_spda.py:229-234
> ```
> if index is not None:
>             index = torch.as_tensor(index, dtype=torch.long)
>             self.feats = self.feats[index]
>             self.labels = self.labels[index]
>             self.attrs = self.attrs[index]
>             self.views = [v[index] for v in self.views]
> ```
> F:\CLIP-OOD\main_cached.py:206-214
> ```
> aug_index = None
>             if subset_path:
>                 aug_index = torch.as_tensor(
>                     torch.load(subset_path, map_location="cpu", weights_only=False)
>                     ["split"]["train_core"], dtype=torch.long)
>             view_seed = int(getattr(self.args, "seed", 0)) * 1000003 + 11
>             aug_ds = AugPairFeatureDataset(train_cache,
>                                            os.path.join("cache", f"{name}_train_aug.pt"),
>                                            index=aug_index, view_seed=view_seed)
> ```

### A5 标签/类别索引/heldout_val 隔离: classname2id 来源, heldout_val 与 train_core 的互斥断言在哪几行, heldout_val 只用于什么 (_evaluate_source_val 的调用时机)

classname2id 来源: Processed_CUB_Dataset.__init__ 读 data/CUB/CUB_200_2011/classes.txt, 构造 {类名(去掉 '001.' 前缀4字符、下划线转空格、小写): int(id)-1}; 数据集对象经 data.get_dataset_classes 以 split='train', meta_root='data/CUB' 构建后挂到 train_dataset.classname2id; 知识臂侧 main_cached._compute_knowledge_bank 用 id2name = {v: k for k, v in self.train_dataset.classname2id.items()} 反查类名 (vtj 编码按 id 升序, build_knowledge_bank 断言 text_class_ids 与 train_core 类别一致)。互斥断言共 3 处: main_cached.py L240-241 (np.intersect1d 为空 + 两者个数之和==n), main_spda.py L266-267 (同两条), model/knowledge_bank.py L43-44 (train_core + heldout_val != 完整训练集 则报错); 之上还有 _evaluate_source_val 的同文件 SHA256 一致性断言 (L262-263: --train_subset_cache 与 --source_val_cache 必须是同一份缓存)。heldout_val (1200 样本) 的全部用途: (1) 定义 train_core 的补集 (上述断言); (2) 训练完全结束后的源域增强验证 _evaluate_source_val —— 在 heldout_val 下标上取 clean_feats[idx] 与全部 7 个增强视图 t[idx], 走与目标域评估相同的 _evaluate 路径, 输出逐项 Acc/CE + 两种均值, 写入结果 json 的 'source_val' 键; 调用时机在 main.py run() 训练循环之后、grad_diag 之后、finally 之前 (L1062-1063), 仅当 args.source_val_cache 非空; 该分支硬性要求 beta==0 (属性标签填零, 不参与损失)。它不进入训练梯度、不参与目标域评估; meta json 另注明这 1200 个样本对旧 27 个 Stage-0 头不是独立验证集 (那些头见过全训练集), 正式选参须用 train_core 重训的头。

置信度：**代码实测**
> F:\CLIP-OOD\data\CUB\cub_data.py:46-50
> ```
> with open(data_root.replace("images", "classes.txt"), "r") as f:
>             self.classname2id = {
>                 x.split(" ")[1][4:].replace("_", " ").lower().rstrip(): (int(x.split(" ")[0]) - 1)
>                 for x in f.readlines()
>             }
> ```
> F:\CLIP-OOD\data\__init__.py:21-26
> ```
> train_dataset = Processed_CUB_Dataset(args,
>                                               data_root=os.path.join(args.data_dir,"CUB/CUB_200_2011/images"),
>                                               split="train",
>                                               meta_root="data/CUB",
> ```
> F:\CLIP-OOD\main_cached.py:240-241
> ```
> assert not np.intersect1d(idx.numpy(), val_idx.numpy()).size, "train_core 与 heldout_val 有交集"
>         assert idx.numel() + val_idx.numel() == n, "train_core + heldout_val 不等于完整训练集"
> ```
> F:\CLIP-OOD\model\knowledge_bank.py:43-44
> ```
> assert idx.numel() + len(split["heldout_val"]) == labels.numel(), \
>             "train_core + heldout_val != 完整训练集"
> ```
> F:\CLIP-OOD\main.py:1060-1063
> ```
> # P1 (2026-11-26): 源域增强验证 —— heldout_val 上的干净 + 扰动 Acc / CE。放在训练与梯度诊断之后;
>             # 与目标域评估是互不相干的两步: --target_eval none 时上面从未读过目标域特征缓存
>             if getattr(self.args, "source_val_cache", ""):
>                 self.source_val = self._evaluate_source_val()
> ```
> F:\CLIP-OOD\main_cached.py:264-266
> ```
> idx = torch.as_tensor(d["split"]["heldout_val"], dtype=torch.long)
>         labels = torch.as_tensor(d["labels"])[idx]
>         n_concept = self.train_loader.dataset.attrs.size(1)
> ```
> F:\CLIP-OOD\main.py:1174-1175
> ```
> 'source_val': getattr(self, "source_val", None),
>                 'train_subset': getattr(self, "train_subset_info", None),
> ```

### A6 训练期目标域读取路径: target_eval=none 时 target_test_loader 是什么 (main_cached.py L184-190 附近), 全仓 grep 训练主循环是否还有其他读 cache/{DS}_target_test.pt 的路径 (eval 脚本除外, 分别列出)

target_eval='none' 时 target_test_loader = None (main_cached.py L189): 目标域特征缓存全程不读取, 训练主循环在 main.py L943/L959-960 由 eval_target_none 短路, self._evaluate(self.target_test_loader,...) 永不调用, target_metrics 恒 None, L1043-1048 打日志 'Target Acc: (not evaluated...)'; 且 best-metrics 的 target 更新仅在 target_metrics 非 None 时发生 (L965)。三种取值: per_epoch (默认, DataLoader 每轮读 cache/{DS}_target_test.pt), final_only (_LazyTargetLoader 延迟到第一次也是唯一一次最终评估才 torch.load), none (完全不读)。全仓 grep '_target_test.pt' 共 14 个 .py 命中, 分类: 【训练主循环】仅 main_cached.py 自己 (L179 target_cache 路径; L192-193 per_epoch 的 DataLoader; L124-143 final_only 的 _LazyTargetLoader); main.py 本体零命中 (图像管线, 不碰 cache/*.pt)。【读目标域缓存的非 eval 训练入口/筛选脚本】run_srda_plus.py L216 (§2m 七臂筛选的自包含训练器, load_data 在训练开始前一次性把目标域缓存读入并逐臂 eval_ood —— 与 main_cached 主循环不同路径, 属历史筛选协议), main_m3.py L151 (历史 M3 实验入口, 启动即读)。【事后目标域评估 eval 脚本】eval_heads_targets.py L79/L108, eval_srda_plus_targets.py L281/L287, eval_srda_plus_semantic.py L109。【离线诊断/画图脚本】ds_diagnostic.py L128, p0_probe_validation.py L37, p1_aug_consistency.py L100, subspace_energy_analysis.py L49, descriptor_selection.py L224-228, energy_all_datasets.py L18-28, gen_mechanism_figures.py L247/L251, modality_misalignment2.py L35。当前活跃的知识臂 runner (run_knowledge_matrix.py / run_i_matrix_phase1.py / main_knowledge.py) 自身零命中目标域缓存读取, 走 main_cached + --target_eval none (main_knowledge.py L14 用法示例)。

置信度：**代码实测**
> F:\CLIP-OOD\main_cached.py:186-193
> ```
> elif tev == 'none':
>             # P1: 训练期间完全不评估目标域, 目标域特征缓存全程不读取 (上面的目标域数据集对象只用文本侧的划分表)。
>             # 目标域结果在源域选择规则与结果锁定之后, 用 --save_head 保存的分类头做事后评估 (eval_heads_targets.py)。
>             self.target_test_loader = None
>             target_note = "不评估 (--target_eval none)"
>         else:
>             self.target_test_loader = DataLoader(
>                 FeatureDataset(target_cache), batch_size=self.args.batch_size, shuffle=False, num_workers=0)
> ```
> F:\CLIP-OOD\main.py:940-943
> ```
> eval_target_every_epoch = getattr(self.args, 'target_eval', 'per_epoch') == 'per_epoch'
>         # P1 (2026-11-26): --target_eval none —— 训练期间完全不评估目标域 (目标域结果只在源域选择锁定后,
>         # 用已保存的分类头做事后评估, 见 eval_heads_targets.py)
>         eval_target_none = getattr(self.args, 'target_eval', 'per_epoch') == 'none'
> ```
> F:\CLIP-OOD\main.py:957-960
> ```
> source_metrics = self._evaluate(self.source_test_loader, 'source')
>                 is_last = self._selection_epoch(epoch, self.args.epochs)
>                 target_metrics = (self._evaluate(self.target_test_loader, 'target')
>                                   if ((eval_target_every_epoch or is_last) and not eval_target_none) else None)
> ```
> F:\CLIP-OOD\main_cached.py:181-185
> ```
> if tev == 'final_only':
>             # 目标域不参与训练与选模: 特征缓存也等到最终评估时才读 (见 _LazyTargetLoader)。
>             # 目标域数据集对象 (划分表与属性标签) 仍由上面 get_dataset_classes 构建。
>             self.target_test_loader = _LazyTargetLoader(target_cache, self.args.batch_size)
> ```
> F:\CLIP-OOD\run_srda_plus.py:216-220
> ```
> t = torch.load(f"cache/{ds}_target_test.pt", map_location="cpu", weights_only=False)
>     t_feats, t_labels = norm_rows(t["feats"]), t["labels"].long()
>     return (clean.to(device), labels.to(device),
>             {k: v.to(device) for k, v in views.items()},
>             t_feats.to(device), t_labels.to(device))
> ```
> F:\CLIP-OOD\eval_heads_targets.py:79-79
> ```
> FeatureDataset(os.path.join("cache", f"{self.args.dataset}_target_test.pt")),
> ```
> F:\CLIP-OOD\eval_srda_plus_targets.py:281-287
> ```
> t = torch.load(os.path.join("cache", f"{ds}_target_test.pt"),
> ```
> F:\CLIP-OOD\main_knowledge.py:14-14
> ```
> --source_val_cache cache/CUB_train_aug.pt --target_eval none --lambda_aug_ce 0.5 \
> ```

**本维度 gaps（未能从代码/数据得出明确答案的问题）**：

- cache/CUB_train_aug.pt 的原始构建脚本不在仓库中 (build_split_aug_cache.py L3-4 自述 'CUB 的这一份是 P1 时做的, 脚本没有入库'; 该脚本是 P4 期参数化后的 AwA2/LADV/PACS 版, 产物 schema 相同但不含 image_paths, 而 CUB 的缓存实测含 5990 条 image_paths)。因此 A3 的逐图对应结论由实测余弦/标签逐位相等 + meta json (train_list=cub_train.txt, image_paths) + 三处硬断言共同支撑, 而非由原始构建代码直接证明。
- cache/CUB_train.pt 本身不含 image_paths 或任何行级元数据: 'feats[i] ↔ cub_train.txt 第 i 行' 的对应关系只能由 encode_features.py 的 shuffle=False 管线顺序 + build_split_aug_cache.py L133-139 的 annos 顺序抽样核对 (64 个探针) 间接保证, 没有逐行路径存档。
- CUB 的 attrs 全为 0 (312 维零向量, 实测 max abs=0.0): 若 CCFP 数学设计计划使用属性/概念监督信号, CUB 侧不存在真实属性标签 (cub_data.py L87 恒零); _evaluate_source_val 也硬性要求 beta==0。这是设计输入事实, 需外审知晓。
- aug 缓存的 zero-row 语义随构建开关而变: build_split_aug_cache.py 默认只编码 heldout_val、train_core 行填 0 (L148-150), 仅 --full_train 才编全训练集。CUB 实测无零行 (全部范数≈1, 即全训练集编码), 但后续若复用其他数据集的 train_aug 缓存, 需先确认是否为 --full_train 版本 (AugPairFeatureDataset 的零行断言 main_spda.py L223-227 只在配对训练路径上兜底)。本轮未实测 AwA2/LADV/PACS 的 aug 缓存 (任务范围仅 CUB)。
- CUB_train_aug_meta.json 记录构建时 git commit 9ee8163 (2026-11-25); 现行 stratified_split 代码 (seed 42, 逐类 default_rng(seed+c), sorted 输出) 与 meta 声明一致, 但本轮未重放验证当前代码能逐位复现该 split, 也未核验 9ee8163 至 HEAD 间划分生成逻辑无变更。

## 二、维度 B · 模型结构

### B1 KnowledgeCBM 完整前向顺序: model/knowledge_cbm.py 的 forward 逐行 (z 归一化 → knowledge → adapter → E → 双头), 注明每步行号与返回三元组结构

clip_cbm_knowledge.forward (model/knowledge_cbm.py L57-81) 逐行顺序: (1) L59 visual_features = self.clip_model.encode_image(images).float() —— 缓存管线中 clip_model 已被替换为 _IdentityEncoder (main_cached.py L45-48, L313), encode_image 原样返回缓存特征 (CUB_train.pt feats 为 fp16 未归一化, row-norm 15.71–21.30, 实测); (2) L60 z = visual_features / norm(dim=-1) —— L2 归一化在模型 forward 内做 (aug 视图缓存已归一化, 此步幂等); (3) L61 E_eff = self._effective_E() —— 知识臂强制 cal_rank=0 (L37-38 守卫), 故 E_eff = 冻结 concept_embeddings; (4) L64-65 原始分支: concept_ori = z @ E_eff.T → logits_ori = self.classifier(concept_ori), 直接读原始 z; (5) L68 z_k, _ = self.knowledge(z) —— 知识模块返回 (z', q); (6) L69 z_a, r = self.adapter(z_k) —— Free Adapter 返回 (z̃, 已投影残差); L70 记录 _last_adapter_res_norm; (7) L71-72 concept_inv = z_a @ E_eff.T → logits_inv = self.inv_classifier(concept_inv) —— 测试主输出; (8) L75-79 DDO 等权双头 L1 正则 (不依赖 batch 特征, 仅依赖冻结张量+头参数); (9) L81 返回三元组 (concept_inv, (logits_ori, logits_inv), regularizer) —— 与父类 main_concept, cls_preds, regularizer 同构, main.py L446 按 concept_preds, cls_preds, reg_loss 消费。注意: 与父类 headonly shared+dual 路径 (cbm_models.py L1146-1166) 唯一差异 = 不变分支插入 knowledge+adapter (L58 注释明示)。

置信度：**数据实测**
> F:\CLIP-OOD\model\knowledge_cbm.py:57-81
> ```
> def forward(self, images):
>         # 与父类 headonly shared+dual 路径逐行镜像, 唯一差异 = 不变分支插入 knowledge + adapter
>         visual_features = self.clip_model.encode_image(images).float()
>         z = visual_features / visual_features.norm(dim=-1, keepdim=True)
>         E_eff = self._effective_E()                              # cal_rank=0 → 冻结 E
>         # 原始分支: z → E → ori 头 (直接读原始 z, 辅助监督)
>         concept_ori = z @ E_eff.T
>         logits_ori = self.classifier(concept_ori)
>         # 不变分支: knowledge(z) → Free Adapter → E → inv 头 (测试主输出)
>         z_k, _ = self.knowledge(z)
>         z_a, r = self.adapter(z_k)
>         self._last_adapter_res_norm = float(r.norm(dim=-1).mean().detach())
>         concept_inv = z_a @ E_eff.T
>         logits_inv = self.inv_classifier(concept_inv)
>         ddo_proj = self._domain_projection(E_eff)
>         regularizer = torch.abs(self.classifier[1:](ddo_proj))
>         regularizer = regularizer + self.eta_ddo_inv * torch.abs(
>             self.inv_classifier[1:](self._ddo_proj_for_inv(E_eff)))
>         self._reg_unweighted = regularizer.detach()
>         return concept_inv, (logits_ori, logits_inv), regularizer
> ```
> F:\CLIP-OOD\main_cached.py:45-48
> ```
> class _IdentityEncoder(nn.Module):
>     """encode_image 恒等桩: 输入已是缓存特征(必须是 nn.Module 才能替换注册的子模块)"""
>     def encode_image(self, x):
>         return x
> ```
> F:\CLIP-OOD\main_cached.py:313
> ```
> self.model.clip_model = _IdentityEncoder()   # 替换后显存释放, 训练零 GPU 负载
> ```
> F:\CLIP-OOD\main.py:446
> ```
> concept_preds, cls_preds, reg_loss = self.model(images)
> ```

### B2 ori head: 输入是什么 (z 还是 z')、classifier 结构 (Sequential 各层)、logits 输出形状、类别后验 q_c 如何获取 (有没有现成 softmax 路径)

ori head 输入是原始归一化 z (不是 z'): knowledge_cbm.py L64 concept_ori = z @ E_eff.T (未经 knowledge/adapter 变换), L65 logits_ori = self.classifier(concept_ori)。classifier 结构 (cbm_models.py L966-970 make_classifier, 与父类共享): nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, C)) —— Flatten 在位 0, LayerNorm 在位 1, Linear 在位 2; checkpoint 实测 classifier.1.weight (312,) (CUB K=312), classifier.2.weight (200,312) → logits 形状 (B, C), CUB (B,200), PACS (B,7)。类别后验: 模型内没有任何现成 softmax 路径 —— forward 返回原始 logits; 训练用 nn.CrossEntropyLoss (main.py L297 定义, L456-459 CE(logits_ori)+λ_inv·CE(logits_inv), CE 内部 log_softmax); 源域/目标域评估用 argmax (main.py L657; eval_srda_plus_targets.py L218-219); 仓库中唯一对 logits 显式 softmax 的路径是双头一致性损失 (main.py L555-556: p_o=torch.softmax(logits_ori,dim=-1), log_p_i=torch.log_softmax(logits_inv,dim=-1), 默认 cons_weight 关闭)。若要 q_c 需调用方自行 softmax(logits_ori, dim=-1)。勿混淆: CDG 知识模块内部另有 log_softmax(z@mu_hat.T/tau_s) (knowledge_modules.py L190), 那是检索用的类别后验, 不是 ori/inv 分类头的后验。

置信度：**代码通读**
> F:\CLIP-OOD\model\knowledge_cbm.py:63-65
> ```
>         # 原始分支: z → E → ori 头 (直接读原始 z, 辅助监督)
>         concept_ori = z @ E_eff.T
>         logits_ori = self.classifier(concept_ori)
> ```
> F:\CLIP-OOD\model\cbm_models.py:966-970
> ```
>         def make_classifier():
>             return nn.Sequential(
>                 nn.Flatten(),
>                 nn.LayerNorm(len(concept_names)),
>                 nn.Linear(len(concept_names), len(class_names)))
> 
>         self.classifier = make_classifier()          # 原始头 (辅助)
> ```
> F:\CLIP-OOD\main.py:297
> ```
>             'cls': nn.CrossEntropyLoss(),
> ```
> F:\CLIP-OOD\main.py:456-459
> ```
>                     cls_loss = (
>                         self.loss_fns['cls'](logits_ori, labels)
>                         + self.args.lambda_inv * self.loss_fns['cls'](logits_inv, labels)
>                     )
> ```
> F:\CLIP-OOD\main.py:555-556
> ```
>                 p_o = torch.softmax(logits_ori, dim=-1)
>                 log_p_i = torch.log_softmax(logits_inv, dim=-1)
> ```

**⚠️ 对抗抽检 dispute（B2）**：答案断言 '仓库中唯一对 logits 显式 softmax 的路径是双头一致性损失 (main.py L555-556)' 的仓库级'唯一'量词被驳倒。反例: ds_diagnostic.py L104 'prob_diff = float((torch.softmax(logits_a, -1) - torch.softmax(logits_b, -1)).abs().max())' 对分类头类 logits 显式 softmax (logits_a = head(z_te @ E.T), 随后 L105-106 用 argmax 对 y_te 算 acc, 确为类别 logits); p1_aug_consistency.py L76-77 'p_orig = F.softmax(head(a_tr[orig_idx_t]), dim=1); p_aug = F.softmax(head(aug_acts), dim=1)' 以及 L184-185 同式, head 由 F.cross_entropy(head(...), y) 训练 (L61/L68), dim=1 即类别维。其余全部核对属实: knowledge_cbm.py L63-65/L67-72、cbm_models.py L966-972/L973-976、main.py L297/L456-460/L555-556/L657、eval_srda_plus_targets.py L218-219、knowledge_modules.py L190 引用逐字一致; cons_weight 默认 0.0 (args.py L117); CUB checkpoint 实测 classifier.1.weight (312,), classifier.2.weight (200,312); PACS 知识臂 checkpoint 实测 classifier.2.weight (7,48) → (B,7)。核心结论 (模型内无现成 q_c softmax 路径, 需调用方自行 softmax(logits_ori, dim=-1)) 不受影响。

> 修正：把'唯一'限定到模型与主管线: 在模型 forward 与 main.py 训练/评估 + eval_srda_plus_targets.py 内, 唯一对双头类 logits 的显式 softmax 是 main.py L555-556 双头一致性损失 (默认 cons_weight=0.0 关闭, args.py L117; main.py 其余 softmax 命中 L336/357/489-498/639-646 均为描述符 residual 权重 softmax, 非类别 logits)。仓库中另有的显式 logits softmax 位于诊断脚本: ds_diagnostic.py L104、p1_aug_consistency.py L76-77 与 L184-185。

### B3 inv head: 输入 (knowledge(z) 经 adapter 后)、inv_classifier 结构

inv head 输入是 knowledge(z) 经 Free Adapter 后的 z_a 再投影到概念空间: knowledge_cbm.py L68-72: z_k, _ = self.knowledge(z) → z_a, r = self.adapter(z_k) → concept_inv = z_a @ E_eff.T → logits_inv = self.inv_classifier(concept_inv), 形状 (B, C)。inv_classifier 结构与 classifier 完全相同: cbm_models.py L973-974 在 ch4_mode 含 'headonly' 时创建 self.inv_classifier = make_classifier() (即 Sequential(Flatten, LayerNorm(K), Linear(K,C))); headonly 下双头均存在。知识模块内部 (knowledge_modules.py L109-111 base): q = self._knowledge(z); return self.refine(z, q), q —— RefinementMLP.forward (L68-71) 返回 z' = z + σ(g0)·W2(GELU(W1([z; q−z]))), W2 零初始化 ⇒ 初始 z'=z; Free Adapter free 变体 z̃ = z' + W_up·GELU(W_down·z'), up 零初始化 ⇒ 初始恒等。测试主输出 = logits_inv (main.py L460 main_logits = logits_inv; eval_srda_plus_targets.py L218 logits = out[1][1])。

置信度：**代码通读**
> F:\CLIP-OOD\model\knowledge_cbm.py:67-72
> ```
>         # 不变分支: knowledge(z) → Free Adapter → E → inv 头 (测试主输出)
>         z_k, _ = self.knowledge(z)
>         z_a, r = self.adapter(z_k)
>         self._last_adapter_res_norm = float(r.norm(dim=-1).mean().detach())
>         concept_inv = z_a @ E_eff.T
>         logits_inv = self.inv_classifier(concept_inv)
> ```
> F:\CLIP-OOD\model\cbm_models.py:973-976
> ```
>         if ch4_mode in ("headonly", "full", "full_e", "full_m", "full_m7", "full_mc", "full_align"):
>             self.inv_classifier = make_classifier()  # invariant 头 (测试主输出)
>         else:
>             self.inv_classifier = None
> ```
> F:\CLIP-OOD\model\knowledge_modules.py:109-111
> ```
>     def forward(self, z):
>         q = self._knowledge(z)
>         return self.refine(z, q), q
> ```
> F:\CLIP-OOD\model\knowledge_modules.py:68-71
> ```
>     def forward(self, z, q):
>         g = torch.sigmoid(self.g0)
>         h = torch.nn.functional.gelu(self.W1(torch.cat([z, q - z], dim=-1)))
>         return z + g * self.W2(h)
> ```

### B4 概念映射: concept_embeddings 形状/来源/是否冻结 buffer, concept = z @ E.T 的维度语义 (K 为何值, CUB/PACS 各多少)

来源: cbm_models.py L877-879 —— attr_texts = clip.tokenize(concept_names); self.concept_embeddings = self.clip_model.encode_text(attr_texts).float(); 再行归一化 /= norm(dim=-1)。concept_names 来自数据集 concept2id 键序 (main.py L196)。形状: (K, 768); K = 概念数, CUB K=312 / PACS K=48 (checkpoint 实测: CUB classifier.1.weight (312,), classifier.2.weight (200,312); PACS (48,), (7,48); cbm_models.py L893-894 注释明示 'CUB 312 / AWA2 133 / LADA 240 / PACS 48')。冻结状态: 训练期 concept_embeddings 是普通张量属性 —— 既非 register_buffer 也非 nn.Parameter (L878-879 直接赋值), 因此不在 state_dict (CUB_Kcdg checkpoint 22 键中无 concept_embeddings, 实测), 不进优化器; requires_grad=False 由 CLIP 全参数冻结 (L874) 传递。B7 泄漏审计臂 concept_dict='random' 可替换为随机单位方向 (L883-892), 默认 'real'。E_eff: _effective_E (cbm_models.py L1010-1021) 在 cal_rank=0 时原样返回冻结 E; 知识臂守卫禁止 cal_rank>0 (knowledge_cbm.py L37-38)。维度语义: concept = z @ E.T 是 (B,768)@(768,K) → (B,K) 概念激活 (未归一化内积, 无 softmax); 评估重建侧 (eval_srda_plus_targets.py L186) 把 E 注册为 buffer 并由同一 CLIP encode_text 同源重算 (L262), MISSING_OK 列表 (L31) 允许其缺席于 checkpoint。关联张量: CDG 知识库 buffer 实测 P_bank (C·M,768) = CUB (1600,768)=200×8 / PACS (56,768)=7×8, mu (C,768), U (C,768,8), eigvals (C,8), sigma (C,), refine.g0 (768,)。

置信度：**数据实测**
> F:\CLIP-OOD\model\cbm_models.py:873-879
> ```
>         self.clip_model, preprocess = clip.load(args.CLIP_type, device=self.device)
>         for p in self.clip_model.parameters(): p.requires_grad = False
> 
>         # concept_embeddings (与 clip_cbm_orth 相同)
>         attr_texts = clip.tokenize(concept_names).to(self.device)
>         self.concept_embeddings = self.clip_model.encode_text(attr_texts).float()
>         self.concept_embeddings /= self.concept_embeddings.norm(dim=-1, keepdim=True)
> ```
> F:\CLIP-OOD\model\cbm_models.py:893-894
> ```
>         # P2 (外审 f9f2a0b): 字典身份记录 —— 各数据集 K 不同 (CUB 312 / AWA2 133 / LADA 240 / PACS 48),
>         # 写入结果 json 供审计复核 (K / 维数 / 种子 / 内容摘要)
> ```
> F:\CLIP-OOD\model\cbm_models.py:1010-1021
> ```
>     def _effective_E(self):
>         """P4 低秩概念校准: 返回 E' = E + ΔE 并缓存锚定统计; cal_rank=0 时原样返回冻结 E。"""
>         if self.cal_rank > 0:
>             ...
>         return self.concept_embeddings
> ```
> F:\CLIP-OOD\model\knowledge_cbm.py:37-44
> ```
>         if getattr(self, "cal_rank", 0) > 0:
>             raise ValueError("知识臂不支持 P4 概念校准 (与知识模块位置冲突)")
>         ...
>         D = int(self.concept_embeddings.size(1))                 # 视觉特征维 (ViT-L/14 = 768)
> ```
> F:\CLIP-OOD\checkpoints\CUB_Kcdg_aug_seed1_final.pth:state_dict 实测 (22 键)
> ```
> classifier.1.weight: (312,) float32 | classifier.2.weight: (200, 312) | inv_classifier.2.weight: (200, 312) | adapter.down.weight: (32, 768) | adapter.up.weight: (768, 32) | knowledge.P_bank: (1600, 768) | knowledge.mu: (200, 768) | knowledge.U: (200, 768, 8) | knowledge.eigvals: (200, 8) | knowledge.sigma: (200,) | knowledge.refine.g0: (768,) | 无 concept_embeddings 键
> ```
> F:\CLIP-OOD\checkpoints\PACS_Kcdg_aug_seed1_final.pth:state_dict 实测
> ```
> classifier.1.weight: (48,) | classifier.2.weight: (7, 48) | knowledge.P_bank: (56, 768) | knowledge.mu: (7, 768) | knowledge.eigvals: (7, 8)
> ```
> F:\CLIP-OOD\eval_srda_plus_targets.py:186
> ```
>     m.register_buffer("concept_embeddings", E)
> ```

### B5 Free Adapter: model/adapter.py 的 ProtectedLowRankAdapter — free 变体的 forward 公式 (逐行)、rank 默认、down/up 初始化、residual() 与 forward 返回值、零初始化含义

free 变体 forward 公式 (adapter.py): L93-94 forward: r = self.project(self.residual(z_inv), B_safe); return z_inv + r, r。其中 L72-73 residual(): return self.up(self.act(self.down(z_inv))) 即 f_θ(z) = W_up·GELU(W_down·z) (模块 docstring L4 数学式); L77-78 project(): variant=='free' 时原样返回 r (无投影) ⇒ free 变体 z̃ = z_inv + W_up·GELU(W_down·z_inv)。rank 默认 32: 构造器 L41 def __init__(self, dim, rank=32, variant="free", seed=0, detach_basis=True); args.py L59 --adapter_rank default=32; knowledge_setup 默认 adapter_rank=32 (knowledge_cbm.py L30); 实测 CUB/PACS checkpoint adapter.down.weight (32,768) / adapter.up.weight (768,32) 均无 bias。初始化 (L53-59): 在 torch.random.fork_rng(devices=[]) + 专用 Generator(seed) 内构造 —— down = nn.Linear(dim, rank, bias=False), nn.init.normal_(down.weight, std=0.01, generator=g); up = nn.Linear(rank, dim, bias=False), up.weight.zero_()。零初始化含义: up 全零 ⇒ 初始 f_θ(z)≡0 ⇒ z̃=z_inv 初始恒等残差 (初始行为=原始 SRDA, docstring L4; self-test '零初始化恒等' 实测 OK, SELFTEST: PASS)。fork_rng + 专用 generator 使 Adapter 初始化零净消耗全局 RNG (外审 aab0086 P0, L50-52 注释), 同 seed 下 Free/Q/Dual 初始化逐位一致。返回值约定: forward 第二返回值 = 实际加到 z_inv 上的已投影残差 (dual 下含 Q/B_s 投影), 供残差范数监控 (L91-92 docstring); 未投影的原始 f_θ 输出用 residual() 获取。free 变体 q_basis buffer 为 None (L61), 不需要 set_protected_bases; 知识臂固定用 free (knowledge_cbm.py L48-49 variant="free"; gate_init 透传默认 -4.0 见 main_cached.py L310-312)。参数量: rank 32 无 bias ⇒ 2×768×32 = 49,152 (实测 shape 一致)。

置信度：**数据实测**
> F:\CLIP-OOD\model\adapter.py:41-60
> ```
>     def __init__(self, dim, rank=32, variant="free", seed=0, detach_basis=True):
>         super().__init__()
>         ...
>         with torch.random.fork_rng(devices=[]):
>             g = torch.Generator().manual_seed(int(seed))
>             self.down = nn.Linear(dim, rank, bias=False)
>             self.up = nn.Linear(rank, dim, bias=False)
>             with torch.no_grad():
>                 nn.init.normal_(self.down.weight, std=0.01, generator=g)
>                 self.up.weight.zero_()
>         self.act = nn.GELU()
>         self.register_buffer("q_basis", None)
> ```
> F:\CLIP-OOD\model\adapter.py:72-73
> ```
>     def residual(self, z_inv):
>         return self.up(self.act(self.down(z_inv)))
> ```
> F:\CLIP-OOD\model\adapter.py:77-78
> ```
>         if self.variant == "free":
>             return r
> ```
> F:\CLIP-OOD\model\adapter.py:90-94
> ```
>     def forward(self, z_inv, B_safe=None):
>         """返回 (z̃, 已投影残差)。第二返回值 = 实际加到 z_inv 上的量 (供残差范数监控,
>         dual 下已含 Q/B_s 投影); 未投影的原始 f_θ 输出用 residual() 获取。"""
>         r = self.project(self.residual(z_inv), B_safe)
>         return z_inv + r, r
> ```
> F:\CLIP-OOD\model\knowledge_cbm.py:48-49
> ```
>         self.adapter = ProtectedLowRankAdapter(D, rank=int(adapter_rank),
>                                                variant="free", seed=int(adapter_seed))
> ```
> F:\CLIP-OOD\model\adapter.py:self_test 实测输出 (CPU)
> ```
> OK  [free] 零初始化恒等 | OK  [free] free 不投影 (残差=原样) | OK  [q_protected] 零初始化恒等 | OK  [dual_protected] 零初始化恒等 | OK  backward+step 后 up.weight 更新  [|Δ|=1.00e-02] | OK  detach_basis=True 时 B_safe 无投影路径梯度 | SELFTEST: PASS
> ```

### B6 SRDA 原插入位置 vs 现知识模块位置: main_spda.py 或 model/cbm_models.py 中 clip_cbm_subspace 的 suppress 调用行 (z→z_inv 的 SRDA 抑制块), 与 knowledge_cbm.py 中 knowledge(z) 的调用行 — 两者是否同一功能位

是同一功能位: 都处在 'L2 归一化后的 z' 与 '不变分支概念投影 (·@E.T)' 之间, 且都只喂 inv 分支、ori 分支绕过。SRDA 抑制块位置: (a) 基类 clip_cbm_subspace.forward cbm_models.py L1095-1111 —— full_align 内联 z_inv = z − γ·(z@B_adapt)@B_adapt.T (L1096-1098), 样本自适应 suppress_adaptive (L1109, 定义 L1043-1054), 标量软抑制 z_inv = self.suppress(z) (L1111, suppress 定义 L1082-1089); (b) SPDA 子类 main_spda.py clip_cbm_spda.forward L58-68 —— B_safe = qr(B_adapt − QQᵀB_adapt), z_inv = z − γ·(z@B_safe)@B_safe.T (L68); (c) SRDA+ clip_cbm_srda_plus.forward L148-153 同式, 再 L158-160 把 z_inv 送入 adapter(z_inv, B_safe)。知识模块位置: knowledge_cbm.py L68-69 z_k, _ = self.knowledge(z) → z_a, r = self.adapter(z_k), L71 concept_inv = z_a @ E_eff.T。两者对比: (1) 槽位相同 —— 归一化 z 之后、inv 头概念投影之前; ori 头在两系中都直接读原始 z (knowledge_cbm.py L64; main_spda.py L106/L192); (2) 但数学不同 —— 知识臂完全没有 SRDA 抑制: headonly 模式下 domain_basis=None (cbm_models.py L925-927), knowledge_cbm.py L33-40 守卫强制 headonly/cal_rank=0/无 ddo_proj_suppressed; SRDA 的 z→z_inv 是逐样本线性域抑制 (γ·BBᵀ), 知识+adapter 是恒等保持的非线性门控残差精炼 (初始 z'=z: W2 零初始化 + g=σ(gate_init), knowledge_modules.py L64-71) 叠加零初始化低秩残差 (初始恒等); (3) SRDA+ 中 adapter 在抑制之后作用 (z_inv → adapter, main_spda.py L158-160), 而知识臂 adapter 直接作用在 z 的精炼输出上, 无抑制级。

置信度：**代码通读**
> F:\CLIP-OOD\model\cbm_models.py:1082-1089
> ```
>     def suppress(self, z):
>         """z_inv = z − γ·BBᵀz (无 subspace 或 γ=0 时原样返回)"""
>         if self.domain_basis is None:
>             return z
>         gamma = self.get_gamma()
>         if isinstance(gamma, float) and gamma == 0.0:
>             return z
>         return z - gamma * (z @ self.domain_basis) @ self.domain_basis.T
> ```
> F:\CLIP-OOD\model\cbm_models.py:1108-1111
> ```
>         elif self.gate_type != "scalar":
>             z_inv = self.suppress_adaptive(z)
>         else:
>             z_inv = self.suppress(z)
> ```
> F:\CLIP-OOD\model\cbm_models.py:925-927
> ```
>         else:
>             self.domain_basis = None
>             self.subspace_dim = 0
> ```
> F:\CLIP-OOD\main_spda.py:62-68
> ```
>         B_adapt = torch.linalg.qr(self.domain_basis + self.delta_B)[0]   # (768, m)
>         # SPDA: 抑制前剔除类别判别子空间重叠 (等价于 (I−QQᵀ)B_adapt, 免 768² 投影)
>         B_filt = B_adapt - self.cls_basis @ (self.cls_basis.T @ B_adapt)
>         B_safe = torch.linalg.qr(B_filt)[0]
> 
>         gamma = self.get_gamma()
>         z_inv = z - gamma * (z @ B_safe) @ B_safe.T
> ```
> F:\CLIP-OOD\main_spda.py:156-160
> ```
>         # SRDA+ (§2o): 受保护 Adapter 仅作用于不变分支 (原始头/对齐正则路径不变);
>         # 禁用时 (self.adapter 不存在) 与父类逐位等价。
>         z_inv_head = z_inv
>         if getattr(self, "adapter", None) is not None:
>             z_inv_head, r = self.adapter(z_inv, B_safe=B_safe)
> ```
> F:\CLIP-OOD\model\knowledge_cbm.py:33-40
> ```
>         if self.ch4_mode != "headonly":
>             raise ValueError(f"clip_cbm_knowledge 需 ch4_mode='headonly' (实际 {self.ch4_mode})")
>         if self.c3_weight_mode != "none":
>             raise ValueError("知识臂仅支持 weight_mode='none' (公共训练条件)")
>         if getattr(self, "cal_rank", 0) > 0:
>             raise ValueError("知识臂不支持 P4 概念校准 (与知识模块位置冲突)")
>         if self.ddo_proj_suppressed:
>             raise ValueError("知识臂不支持 ddo_proj_suppressed (headonly 无抑制基)")
> ```

**⚠️ 对抗抽检 dispute（B6）**：'SRDA 的 z→z_inv 是逐样本线性域抑制 (γ·BBᵀ)' 中'逐样本'量词与被比较模型不符。SPDA/SRDA+ 均为 full_align 模式: cbm_models.py L935-937 gamma_logit = nn.Parameter(torch.zeros(1)) (标量可学习), gate_type 映射 (L931) 中 full_align → 'scalar'; main_spda.py L67-68 'gamma = self.get_gamma(); z_inv = z - gamma * (z @ B_safe) @ B_safe.T' 的 get_gamma (cbm_models.py L1002-1008) 返回 torch.sigmoid(gamma_logit) 即批共享标量 γ, 非逐样本。逐样本 γ(x) 仅存在于 SADS 变体 (suppress_adaptive, cbm_models.py L1043-1054, 仅 gate_type != 'scalar' 即 full_e/full_m/full_m7/full_mc 时走 L1109)。该答案自身 (a) 条已并列列出标量与自适应两分支, 与'逐样本'总括句自相矛盾。其余全部核对属实: 全部引用 (cbm_models.py L1082-1089/L1108-1111/L925-927/L1095-1098, main_spda.py L58-68/L148-153/L156-160, knowledge_cbm.py L33-40, ori 头读原始 z 于 main_spda.py L106/L192) 逐字一致; '同一功能位' (归一化 z 之后、不变分支概念投影之前, ori 分支绕过) 与 headonly 下 domain_basis=None 的结论正确。

> 修正：改为: 'SRDA 的 z→z_inv 是对 z 线性的域抑制 γ·BBᵀz —— 标量模式 (full_align/SPDA/SRDA+ 实际路径, cbm_models.py L935-937 + get_gamma L1002-1008) γ 为批共享可学习标量; 仅 SADS 变体 (suppress_adaptive L1043-1054, gate_type∈{energy,mlp,mlp_zd}) 才逐样本 γ(x)'。线性 vs 非线性的对比结论与'同一功能位'判断均维持不变。

### B7 DDO 损失依赖的张量: domain_concept_projection 的计算式与形状、classifier[1:]/inv_classifier[1:] 的含义 (哪几层)、regularizer 的完整表达式与形状

domain_concept_projection: cbm_models.py L992 self.domain_concept_projection = self.diffs @ self.concept_embeddings.T —— init 时一次预计算的冻结张量。self.diffs = domain_diffs.clone() (L768), domain_diffs 形状 (num_prompts, num_classes, 768) (reliability.py L103 文档, L147 stack), num_prompts = 1 源模板 × 204 目标模板 = 204 (load_descriptor_bank('original') 实测 len source=1/len target=204; descriptor_redundancy buffer (204,) 与 checkpoint 一致) ⇒ 投影形状 (204, C, K): CUB (204,200,312), PACS (204,7,48)。classifier[1:] 含义: make_classifier (L966-970) 的 Sequential(Flatten,LayerNorm(K),Linear(K,C)) 去掉第 0 层 Flatten, 即 [LayerNorm(K), Linear(K,C)] 两层; inv_classifier[1:] 同构。知识臂 regularizer 完整表达式 (knowledge_cbm.py L75-79): regularizer = |classifier[1:](ddo_proj)| + eta_ddo_inv · |inv_classifier[1:](_ddo_proj_for_inv(E_eff))|; 其中 ddo_proj = self._domain_projection(E_eff) (L75) 在 cal_rank=0 时返回冻结的 domain_concept_projection (cbm_models.py L1023-1027); _ddo_proj_for_inv(E) 在 ddo_proj_suppressed=False (知识臂守卫强制) 时返回 self.diffs @ E.T (L1034-1035), 数值与前者相同 (同一冻结 diffs/E)。形状: 两项均 (204, C, C) —— CUB (204,200,200), PACS (204,7,7) (mock 数值验证 broadcast 正确); abs 逐头施加后再相加 (cbm_models.py L1157-1160 注释: 先求和再 abs 会让两头域响应互相抵消)。依赖张量清单: 冻结 self.diffs、冻结 concept_embeddings (知识臂 cal_rank=0 ⇒ E_eff=E)、两头 [1:] 层的 LayerNorm/Linear 参数、标量 eta_ddo_inv (默认 1.0, cbm_models.py L843)。关键事实: 知识臂 DDO 正则完全不依赖 batch 特征 z/knowledge/adapter —— 是文本侧冻结投影上的常量输入过两头参数, 只训练两头参数。标量化: 训练用 _ddo_norm_loss 默认 l1 = torch.abs(reg_loss).mean() (main.py L151), 以 alpha·orth_loss 进 total_loss (main.py L539); 未加权响应另存 self._reg_unweighted (knowledge_cbm.py L79)。

置信度：**数据实测**
> F:\CLIP-OOD\model\cbm_models.py:992
> ```
>         # DDO 等权正交正则的投影 (与 clip_cbm_orth weight_mode="none" 一致)
>         self.domain_concept_projection = self.diffs @ self.concept_embeddings.T
> ```
> F:\CLIP-OOD\model\cbm_models.py:1023-1027
> ```
>     def _domain_projection(self, E):
>         """DDO 正则的域-概念投影: 校准开启时随 E' 动态计算, 否则用 init 预计算的冻结投影"""
>         if self.cal_rank > 0:
>             return self.diffs @ E.T
>         return self.domain_concept_projection
> ```
> F:\CLIP-OOD\model\cbm_models.py:1029-1035
> ```
>     def _ddo_proj_for_inv(self, E):
>         """B5 (2026-11-30, GPT 代码审查 3.2): 不变头的 DDO 投影。默认 = self.diffs @ Eᵀ ..."""
>         if not self.ddo_proj_suppressed:
>             return self.diffs @ E.T
> ```
> F:\CLIP-OOD\model\knowledge_cbm.py:74-79
> ```
>         # DDO 等权双头 L1 正则 (与父类 headonly shared+dual 完全一致; abs 逐头施加)
>         ddo_proj = self._domain_projection(E_eff)
>         regularizer = torch.abs(self.classifier[1:](ddo_proj))
>         regularizer = regularizer + self.eta_ddo_inv * torch.abs(
>             self.inv_classifier[1:](self._ddo_proj_for_inv(E_eff)))
>         self._reg_unweighted = regularizer.detach()
> ```
> F:\CLIP-OOD\reliability.py:103
> ```
>     domain_diffs : torch.Tensor, shape (num_prompts, num_classes, feat_dim)
> ```
> F:\CLIP-OOD\reliability.py:147
> ```
>     domain_diffs = torch.stack(diffs_list, dim=0).to(device)
> ```
> F:\CLIP-OOD\main.py:151
> ```
>         return torch.abs(reg_loss).mean()
> ```
> F:\CLIP-OOD\main.py:537-539
> ```
>             total_loss = (
>                     cls_loss
>                     + self.args.alpha * orth_loss
> ```
> F:\CLIP-OOD\model\cbm_models.py:1157-1160
> ```
>             # DDO 等权正交正则: 两头分别约束 (按设计公式 ‖h_o[1:](proj)‖ + eta·‖h_inv[1:](proj)‖)
>             # 注意 abs 在求和之前逐头施加 —— 若先求和再取 abs (|A+B|), 两头域响应可互相抵消
>             # (h_o=-h_inv 时损失为 0 但两头都未被正交约束), 这是 2026-09-11 排查发现的实现偏差,
> ```
> F:\CLIP-OOD\checkpoints\CUB_Kcdg_aug_seed1_final.pth:实测
> ```
> descriptor_redundancy: (204,) float32 (num_prompts=204); classifier.2.weight (200,312) ⇒ regularizer 形状 (204,200,200); PACS 对应 (204,7,7) (mock broadcast 验证通过)
> ```

**本维度 gaps（未能从代码/数据得出明确答案的问题）**：

- 未对 clip_cbm_knowledge 做端到端真实 batch 前向执行 (需 CLIP 权重与数据集): B1/B2/B3 的前向行为依据是源码逐行读取 + adapter.py 单元自测 CPU PASS + checkpoint 形状一致性, 非真实前向运行结果
- concept_embeddings.requires_grad=False 由 CLIP 参数冻结循环 (cbm_models.py L874) 按 torch 语义推断, 未构造完整模型实测其 requires_grad 属性
- CUB 的 classes.txt (类别源文件) 在仓库外数据目录 (cub_data.py L46 data_root.replace('images','classes.txt')), 未能直接核对; C=200 由 checkpoint classifier.2.bias (200,) 与训练缓存 200 类实测间接确认
- D=768 的声明 (knowledge_cbm.py L44 注释 ViT-L/14=768) 由缓存张量实测 (5990,768) 与知识库 buffer (mu (C,768), P_bank (·,768)) 一致确认, 但 CLIP encode_text 输出本身未现场重新编码验证 (需加载 CLIP 权重)
- B6 '同一功能位' 的判定是对代码槽位的结构性解读 (两系均在归一化 z 与 inv 分支概念投影之间、ori 分支绕过), 数学语义不同 (线性域抑制 vs 门控残差精炼+低秩残差), 该差异判断为代码解读而非数值实验

## 三、维度 C · 训练与梯度

### C1 CachedTrainingSession 完整训练流程: TrainingSession.__init__ 初始化顺序 (_prepare_datasets/_init_model/_init_optimizer 行号), run() 的 epoch/step 循环结构

初始化链 (main.py): TrainingSession.__init__ (main.py:42-55) 先 _setup_device (行45), 再 _init_components (行47); _init_components (main.py:69-74) 顺序为 _prepare_datasets(行70) → _init_model(行71) → _init_optimizer(行72) → _init_loss_fns(行73) → _init_ld_dro(行74)。CachedTrainingSession (main_cached.py:146) 无自己的 __init__, 只覆写 _prepare_datasets (main_cached.py:147) 和 _init_model (main_cached.py:285-313, 末尾行313 把 clip_model 换成无参 _IdentityEncoder); 因为 _init_optimizer 在 _init_model 之后执行, 知识模块/Adapter 在 knowledge_setup (main_cached.py:305-312) 注册的参数必然落入优化器。run() (main.py:855-861) 先 _make_run_name + RunLock 再进 _run (main.py:902): 覆盖保护 _check_run_conflicts(行906) → 头部日志(含 'Model selection protocol' 行910-911) → 初始化 epoch_metrics/grad_diag_records/_completed_epochs (行931-936) → target_eval 开关解析 (行940-943) → epoch 循环 `for epoch in range(self.args.epochs)` (行947-1055): 每 epoch 依次为 RunLock 心跳(948) → 可选 _grad_diag(952-953) → _train_epoch(955) → 源域 _evaluate(957) → is_last=_selection_epoch(958) → 目标域评估(959-960, target_eval 控制跳过) → _log_domain_weights(963) → best-target 监视(965-977) → 末 epoch 选模/存 final checkpoint(982-996) → epoch_metrics 追加(1003-1025)。step 循环在 _train_epoch (main.py:436): 每 batch `self.optimizer.zero_grad(set_to_none=True)`(行444) → forward(行446) → 损失组装 → `total_loss.backward()`(行560) → `self.optimizer.step()`(行561) → 可选 apply_delta_freeze 钩子(行563-564)。训练循环之后 (仍在 _run 的 try 内): _grad_diag("final")(行1057-1058) → 若 --source_val_cache 非空调 _evaluate_source_val(行1062-1063)。finally 块: --save_head 存头(行1090-1098), 写结果 json(行1100-1204)。知识臂实际入口 main_knowledge.py:51-69 = preflight 硬校验(行32-48: 强制 headonly/weight_mode=none/cal_rank=0/target_eval=none/lambda_aug_ce>0/train_subset_cache) + CachedTrainingSession.run()。

置信度：**代码通读**
> F:\CLIP-OOD\main.py:69-74
> ```
> def _init_components(self):
>         self._prepare_datasets()
>         self._init_model()
>         self._init_optimizer()
>         self._init_loss_fns()
>         self._init_ld_dro()
> ```
> F:\CLIP-OOD\main.py:855-861
> ```
> self.run_name = self._make_run_name()
>         self._lock = RunLock(f"logs/locks/{self.run_name}.lock", what=f"run_name={self.run_name}")
>         with self._lock:
>             self._run()
> ```
> F:\CLIP-OOD\main.py:947-960
> ```
> for epoch in range(self.args.epochs):
>                 self._lock.heartbeat()
>                 ...
>                 train_metrics = self._train_epoch(epoch)
> 
>                 source_metrics = self._evaluate(self.source_test_loader, 'source')
>                 is_last = self._selection_epoch(epoch, self.args.epochs)
>                 target_metrics = (self._evaluate(self.target_test_loader, 'target')
>                                   if ((eval_target_every_epoch or is_last) and not eval_target_none) else None)
> ```
> F:\CLIP-OOD\main.py:436-446
> ```
> for batch_idx, batch in enumerate(progress_bar):
>             ...
>             images, labels, attr_labels = batch[0], batch[1], batch[2]
>             feats_aug = batch[3].to(self.device, non_blocking=True) if len(batch) > 3 else None
>             ...
>             self.optimizer.zero_grad(set_to_none=True)
> 
>             concept_preds, cls_preds, reg_loss = self.model(images)
> ```
> F:\CLIP-OOD\main.py:560-564
> ```
> total_loss.backward()
>             self.optimizer.step()
>             # E1 干预 (2026-11-21): 冻结象限的 δ 每个 step 后回零 (无掩码时为 no-op)
>             if hasattr(self.model, 'apply_delta_freeze'):
>                 self.model.apply_delta_freeze()
> ```
> F:\CLIP-OOD\main_cached.py:146-147
> ```
> class CachedTrainingSession(TrainingSession):
>     def _prepare_datasets(self):
> ```
> F:\CLIP-OOD\main_cached.py:285-313
> ```
> def _init_model(self):
>         super()._init_model()          # 原逻辑: 真 CLIP 编码文本/concept/SVD
>         ... (I7 adapter 换型 / 知识臂换型 + knowledge_setup) ...
>         self.model.clip_model = _IdentityEncoder()   # 替换后显存释放, 训练零 GPU 负载
> ```
> F:\CLIP-OOD\main.py:1060-1063
> ```
> # P1 (2026-11-26): 源域增强验证 —— heldout_val 上的干净 + 扰动 Acc / CE。放在训练与梯度诊断之后;
>             # 与目标域评估是互不相干的两步: --target_eval none 时上面从未读过目标域特征缓存
>             if getattr(self.args, "source_val_cache", ""):
>                 self.source_val = self._evaluate_source_val()
> ```

**⚠️ 对抗抽检 dispute（C1）**：'只覆写' 措辞不是穷尽陈述 (次要, 不影响初始化链结论)。C1 称 'CachedTrainingSession (main_cached.py:146) 无自己的 __init__, 只覆写 _prepare_datasets (147) 和 _init_model (285-313)'。grep 实测该类共覆写 4 个方法: _prepare_datasets (147), _make_train_subset (229), _evaluate_source_val (251), _init_model (285-313), 另有新增方法 _compute_knowledge_bank (315)。

> 修正：改为: 'CachedTrainingSession 无自己的 __init__; 与初始化链相关的覆写为 _prepare_datasets (main_cached.py:147) 和 _init_model (285-313, 末行 313 换 _IdentityEncoder); 另覆写 _make_train_subset (229) 与 _evaluate_source_val (251), 并新增 _compute_knowledge_bank (315)'。初始化顺序结论 (_prepare_datasets → _init_model → _init_optimizer, 知识/Adapter 参数必然落入优化器) 经 main.py:69-74 复核无误。

### C2 各 loss 的计算位置: CE(ori)/CE(inv)/DDO(reg)/aug CE 的行号与组合公式, lambda_inv/lambda_aug 默认值, 总 loss 表达式

所有 loss 在 main.py::_train_epoch 内组装。forward 返回三元组 `concept_preds, cls_preds, reg_loss = self.model(images)` (main.py:446)。分类损失 (双头, main.py:451-460): `cls_loss = CE(logits_ori, labels) + lambda_inv * CE(logits_inv, labels)` (行456-459); p4_grad_mode='no_ori' 时只留 `lambda_inv * CE(logits_inv)` (行453-454); 单头/LD 关闭时 `cls_loss = CE(cls_preds, labels)` (行480)。LD 臂 (ld_mode≠none, 默认 'none') 用鲁棒 CE 替换 cls_loss (行464-478), 不叠加原始 DDO 正则。属性 BCE (行482-485): beta>0 才算, 否则恒 0。DDO 正则 (行487): `orth_loss = self._ddo_norm_loss(reg_loss)`, 默认 ddo_norm='l1' → `torch.abs(reg_loss).mean()` (行149-151); reg 张量本身在模型 forward 里算 — 知识臂 (clip_cbm_knowledge.forward, model/knowledge_cbm.py:75-79): `regularizer = |classifier[1:](ddo_proj)| + eta_ddo_inv * |inv_classifier[1:](_ddo_proj_for_inv(E))|`, 即双头 [1:] (LayerNorm+Linear) 响应逐头先 abs 后相加。KL 正则 (行492-499), graph Laplacian (行502-505), full_align 对齐 (行508-512), P4 校准锚定 cal_loss (行516-522), 语义关系 rel_loss (行525-527)。aug CE (行531-535): feats_aug (batch[3], 行439) 存在且 lambda_aug_ce>0 时, 配对视图过同一 forward, `aug_ce_loss = CE(logits_aug, labels)` (双头取 logits_aug[1] 不变头, 行534)。总损失 (main.py:537-547): `total_loss = cls_loss + alpha*orth_loss + beta*concept_loss + lambda_kl*kl_loss + lambda_graph*graph_loss + align_loss + cal_loss + lambda_rel*rel_loss + lambda_aug_ce*aug_ce_loss`; 双头一致性项另行追加 (行551-558): `total_loss += cons_weight * KL(p_inv||p_ori)` (no_ori 臂跳过)。args.py 默认值: alpha=1 (行12), beta=0 (行13), lambda_kl=0.01 (行14), lambda_graph=0.1 (行104-105), lambda_inv=1.0 (行126-127), lambda_aug_ce=0.0 (行65-66), cons_weight=0.0 (行117-118), lambda_cal=0.01 (行23-24), lambda_rel=0.0 (行81-82), eta_ddo_inv=1.0 (行128-129, 在模型 forward 内作用于不变头 DDO)。§2v/§2w 知识臂 r2 协议下的实际有效损失 (preflight 强制, main_knowledge.py:43-48: target_eval=none, lambda_aug_ce>0=0.5, beta=0, weight_mode=none, cal_rank=0): total = CE_ori + 1.0*CE_inv + 1.0*DDO双头L1 + 0.5*CE_aug; kl/graph/align/cal/rel/cons 逐项为 0 (weight_mode=none→kl 0; subspace 模型无 desc_laplacian→graph 0; headonly→align None; cal_rank=0→cal 0; 无 sem_anchor→rel 0; cons_weight 默认 0)。

置信度：**代码通读**
> F:\CLIP-OOD\main.py:451-459
> ```
> if isinstance(cls_preds, tuple):
>                 logits_ori, logits_inv = cls_preds
>                 if getattr(self.args, 'p4_grad_mode', 'shared') == 'no_ori':
>                     cls_loss = self.args.lambda_inv * self.loss_fns['cls'](logits_inv, labels)
>                 else:
>                     cls_loss = (
>                         self.loss_fns['cls'](logits_ori, labels)
>                         + self.args.lambda_inv * self.loss_fns['cls'](logits_inv, labels)
>                     )
>                 main_logits = logits_inv
> ```
> F:\CLIP-OOD\main.py:482-487
> ```
> if self.args.beta > 0:
>                 concept_loss = self.loss_fns['concept'](concept_preds, attr_labels.float())
>             else:
>                 concept_loss = torch.tensor(0.0, device=images.device)
> 
>             orth_loss = self._ddo_norm_loss(reg_loss)
> ```
> F:\CLIP-OOD\main.py:531-535
> ```
> aug_ce_loss = torch.tensor(0.0, device=images.device)
>             if feats_aug is not None and getattr(self.args, 'lambda_aug_ce', 0.0) > 0:
>                 _, cls_preds_aug, _ = self.model(feats_aug)
>                 logits_aug = cls_preds_aug[1] if isinstance(cls_preds_aug, tuple) else cls_preds_aug
>                 aug_ce_loss = self.loss_fns['cls'](logits_aug, labels)
> ```
> F:\CLIP-OOD\main.py:537-547
> ```
> total_loss = (
>                     cls_loss
>                     + self.args.alpha * orth_loss
>                     + self.args.beta * concept_loss
>                     + self.args.lambda_kl * kl_loss
>                     + self.args.lambda_graph * graph_loss
>                     + align_loss
>                     + cal_loss
>                     + getattr(self.args, 'lambda_rel', 0.0) * rel_loss
>                     + getattr(self.args, 'lambda_aug_ce', 0.0) * aug_ce_loss
>             )
> ```
> F:\CLIP-OOD\main.py:551-558
> ```
> cons_w = self.args.cons_weight
>             if cons_w > 0 and isinstance(cls_preds, tuple) \
>                     and getattr(self.args, 'p4_grad_mode', 'shared') != 'no_ori':
>                 logits_ori, logits_inv = cls_preds
>                 p_o = torch.softmax(logits_ori, dim=-1)
>                 log_p_i = torch.log_softmax(logits_inv, dim=-1)
>                 cons = (p_o * (p_o.log() - log_p_i)).sum(-1).mean()
>                 total_loss = total_loss + cons_w * cons
> ```
> F:\CLIP-OOD\args.py:126-127
> ```
> parser.add_argument('--lambda_inv', type=float, default=1.0,
>                         help='loss weight of invariant head (aux ori head has weight 1)')
> ```
> F:\CLIP-OOD\args.py:65-66
> ```
> parser.add_argument('--lambda_aug_ce', type=float, default=0.0,
>                         help='§2o 匹配增强训练: 配对光度视图 CE 权重 (与 args.beta 的属性 BCE 无关, 勿混用)')
> ```
> F:\CLIP-OOD\model\knowledge_cbm.py:74-79
> ```
> # DDO 等权双头 L1 正则 (与父类 headonly shared+dual 完全一致; abs 逐头施加)
>         ddo_proj = self._domain_projection(E_eff)
>         regularizer = torch.abs(self.classifier[1:](ddo_proj))
>         regularizer = regularizer + self.eta_ddo_inv * torch.abs(
>             self.inv_classifier[1:](self._ddo_proj_for_inv(E_eff)))
>         self._reg_unweighted = regularizer.detach()
> ```
> F:\CLIP-OOD\main_knowledge.py:43-48
> ```
> if getattr(args, "target_eval", "none") != "none":
>         raise ValueError("知识臂协议 target_eval=none (目标域事后评估走 eval_srda_plus_targets.py)")
>     if getattr(args, "lambda_aug_ce", 0.0) <= 0:
>         raise ValueError("公共训练条件要求 CE^aug (lambda_aug_ce=0.5)")
> ```
> F:\CLIP-OOD\main.py:134-151
> ```
> def _ddo_norm_loss(self, reg_loss):
>         """DDO 正则的范数 ..."""
>         if getattr(self.args, "ddo_norm", "l1") == "l2c":
>             return self.model.ddo_l2c_closed_loss()
>         if getattr(self.args, "ddo_norm", "l1") == "l2":
>             ...
>             return (reg_loss ** 2).mean()
>         if reg_loss is None:
>             return 0.0
>         return torch.abs(reg_loss).mean()
> ```

**⚠️ 对抗抽检 dispute（C2）**：preflight 强制清单归因错误 (次要)。C2 称知识臂 r2 有效损失的条件为 'preflight 强制, main_knowledge.py:43-48: target_eval=none, lambda_aug_ce>0=0.5, beta=0, weight_mode=none, cal_rank=0'。逐行核对 main_knowledge.py:32-48: preflight 根本不检查 beta — beta=0 只来自 args.py:13 的默认值与 r2 协议命令行 (main_knowledge.py docstring 第 12 行), 无任何硬校验兜底; weight_mode=none 的强制在 38-40 行、cal_rank=0 在 41-42 行 (不在 43-48); 43-48 行实际只强制 target_eval=none (43-44)、lambda_aug_ce>0 (45-46)、train_subset_cache 非空 (47-48)。损失合成结论本身经逐项核对与代码一致: total = CE_ori + 1.0·CE_inv + 1.0·双头DDO-L1 + 0.5·CE_aug, kl=0 (weight_mode=none 时 get_domain_weights 返回 (None,None), cbm_models.py:1056-1060), graph=0 (desc_laplacian 仅 clip_cbm_orth pr_graph 注册, cbm_models.py:294, subspace 无此属性), align=0 (headonly 下 get_alignment_losses 返回 None, cbm_models.py:1076-1080), cal=0 (cal_rank=0), rel=0 (sem_anchor 需 cal_rank>0 且 lambda_rel>0 才挂载, main.py:277), cons=0 (cons_weight 默认 0)。

> 修正：把 beta=0 从 'preflight 强制' 清单移出, 改注为 'args 默认值 + r2 协议命令行约定 (preflight 无 beta 硬校验)'; 行号引用改为 'weight_mode=none / cal_rank=0 强制在 main_knowledge.py:38-42, target_eval=none / lambda_aug_ce>0 / train_subset_cache 强制在 43-48'。损失合成公式维持原结论不变。

### C3 梯度接收: 知识模块参数/Adapter 参数/两头参数/概念字典 E 分别是否可训、是否进 optimizer (_init_optimizer 参数筛选逻辑; 有无 requires_grad=False 的模块列表)

_init_optimizer (main.py:285-292) 无任何参数筛选: `self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)` — 整个模型 parameters() 一把全进, 无 param groups。解释器实测 (CPU 复刻 tests_knowledge.py 的 headonly+CDG+Adapter 换型, Dm=512 合成集): 换型完成后 model.parameters() 共 15 个张量 = 双头 8 (classifier/inv_classifier 各 LN weight+bias + Linear weight+bias) + knowledge.refine 5 (W1.weight/bias, W2.weight/bias, g0) + Adapter 2 (down.weight, up.weight), 全部 requires_grad=True, 全部在 AdamW param_groups 中 (NOT IN OPTIMIZER: []); 对 ori CE + inv CE + DDO 正则 backward 后 15 个参数全部获得非零梯度。逐类结论: (1) 知识模块参数可训且进 optimizer — RefinementMLP W1/W2/g0 是普通 nn.Parameter (model/knowledge_modules.py:60-66), 在 knowledge_setup (model/knowledge_cbm.py:45-47) 注册, 时序上必然先于 _init_optimizer (main.py:70-72 顺序保证); (2) Free Adapter 可训且进 optimizer — down/up 两个 bias=False Linear, up 零初始化 (model/adapter.py:53-59), 注册于 knowledge_setup (knowledge_cbm.py:48-50); (3) 两头 (classifier/inv_classifier) 均可训且进 optimizer (model/cbm_models.py:966-974, headonly 下 inv_classifier 存在); (4) 概念字典 E (concept_embeddings) 不可训、不进 optimizer — 它是普通张量属性, 既非 nn.Parameter 也非 buffer (model/cbm_models.py:877-879 `self.concept_embeddings = ...encode_text...; self.concept_embeddings /= norm`), requires_grad=False, 解释器实测 E.grad_fn=None、backward 后 E.grad=None, 对 autograd 是常量。requires_grad=False 的模块只有 CLIP 主干 (model/cbm_models.py:874 `for p in self.clip_model.parameters(): p.requires_grad = False`), 但 main_cached 入口在 _init_optimizer 之前已把 clip_model 换成无参 _IdentityEncoder (main_cached.py:313), 故缓存管线的优化器里根本没有 CLIP 参数; 原始图像入口 main.py 下 CLIP 参数会在 optimizer 的 param list 里但永不收到梯度。P4 校准参数 cal_U/cal_V 仅 cal_rank>0 时存在 (cbm_models.py:906-910), domain_residual 仅 weight_mode∈{residual,prior_residual,pr_graph} 时是可训 Parameter (cbm_models.py:869) — 知识臂被守卫禁用这两者 (knowledge_cbm.py:35-38 '知识臂仅支持 weight_mode=none' / '不支持 P4 概念校准'; main_knowledge.py:38-42 preflight 同)。lr=1e-4, weight_decay=1e-4 (args.py:140-141)。

置信度：**代码实测**
> F:\CLIP-OOD\main.py:285-292
> ```
> def _init_optimizer(self):
>         """init optimizer"""
>         self.optimizer = torch.optim.AdamW(
>             self.model.parameters(),
>             lr=self.args.lr,
>             weight_decay=self.args.weight_decay
>         )
> ```
> F:\CLIP-OOD\model\cbm_models.py:877-879
> ```
> attr_texts = clip.tokenize(concept_names).to(self.device)
>         self.concept_embeddings = self.clip_model.encode_text(attr_texts).float()
>         self.concept_embeddings /= self.concept_embeddings.norm(dim=-1, keepdim=True)
> ```
> F:\CLIP-OOD\model\cbm_models.py:873-874
> ```
> self.clip_model, preprocess = clip.load(args.CLIP_type, device=self.device)
>         for p in self.clip_model.parameters(): p.requires_grad = False
> ```
> F:\CLIP-OOD\model\knowledge_cbm.py:45-50
> ```
> self.knowledge = build_knowledge_module(knowledge_type, dim=D, gate_init=gate_init,
>                                                 **(knowledge_kwargs or {}))
>         self.knowledge.to(self.device)
>         self.adapter = ProtectedLowRankAdapter(D, rank=int(adapter_rank),
>                                                variant="free", seed=int(adapter_seed))
>         self.adapter.to(self.device)
> ```
> F:\CLIP-OOD\model\knowledge_modules.py:60-66
> ```
> self.W1 = nn.Linear(dim * 2, bottleneck)                # bias=True (批准配置)
>         self.W2 = nn.Linear(bottleneck, dim)                    # bias=True
>         ...
>         nn.init.zeros_(self.W2.weight)                          # W2 weight+bias 均置零
>         nn.init.zeros_(self.W2.bias)
>         self.g0 = nn.Parameter(torch.full((dim,), float(gate_init)))
> ```
> F:\CLIP-OOD\model\adapter.py:53-59
> ```
> with torch.random.fork_rng(devices=[]):
>             g = torch.Generator().manual_seed(int(seed))
>             self.down = nn.Linear(dim, rank, bias=False)
>             self.up = nn.Linear(rank, dim, bias=False)
>             with torch.no_grad():
>                 nn.init.normal_(self.down.weight, std=0.01, generator=g)
>                 self.up.weight.zero_()
> ```
> F:\CLIP-OOD\main_cached.py:313
> ```
> self.model.clip_model = _IdentityEncoder()   # 替换后显存释放, 训练零 GPU 负载
> ```
> F:\CLIP-OOD\model\knowledge_cbm.py:35-38
> ```
> if self.c3_weight_mode != "none":
>             raise ValueError("知识臂仅支持 weight_mode='none' (公共训练条件)")
>         if getattr(self, "cal_rank", 0) > 0:
>             raise ValueError("知识臂不支持 P4 概念校准 (与知识模块位置冲突)")
> ```
> F:\CLIP-OOD\model\cbm_models.py:906-910
> ```
> if self.cal_rank > 0:
>             K = self.concept_embeddings.size(0)
>             self.cal_U = nn.Parameter(0.02 * torch.randn(K, self.cal_rank, device=self.device))
>             self.cal_V = nn.Parameter(torch.zeros(self.cal_rank, self.concept_embeddings.size(1),
>                                                   device=self.device))
> ```

**⚠️ 对抗抽检 dispute（C3）**：梯度结论与解释器实测不符 (实质性问题)。C3 称 '对 ori CE + inv CE + DDO 正则 backward 后 15 个参数全部获得非零梯度'。我用 D:/anaconda3/envs/trl4060/python.exe 完整复刻同款 headonly+CDG+Adapter 换型 (Dm=512, 与 tests_knowledge.py 同构造) 实测: 初始状态单次 backward 后恰好 4 个参数梯度恒为零 — knowledge.refine.g0 / knowledge.refine.W1.weight / knowledge.refine.W1.bias (因 W2 weight+bias 零初始化, knowledge_cbm 前向 z+g·W2(...) 使上游链为零) 与 adapter.down.weight (因 up.weight 零初始化); 再执行一次 AdamW optimizer.step() 之后 backward 才 15/15 全部非零。C3 其余结构结论全部实测复核一致: 参数张量恰 15 个 (双头 8 + knowledge.refine 5 + adapter 2), 总参数 83,080, NOT IN OPTIMIZER=[], 全部 requires_grad=True, 知识库 buffers 恰为 knowledge.{P_bank,U,eigvals,mu,mu_hat,sigma}, E 非 nn.Parameter 且 requires_grad=False、backward 后 grad=None, state_dict 不含 concept_embeddings/diffs/domain_concept_projection 三键。dim=768 模块参数量 (cdg 75,296 / mpg 75,296 / vtj 75,297 / identity 0 / capacity 75,312 / Adapter 49,152) 亦实测逐位吻合。

> 修正：该句应改为: '首个 step 的 backward 只有 11/15 参数获得非零梯度; g0、W1.weight、W1.bias、adapter.down.weight 因 W2/up 零初始化在第一个 step 梯度恒为零 (静默步), 经一次 optimizer.step() 之后的所有 backward 才 15/15 非零'。对 CCFP 数学设计的含义: 门控 g0 与知识输入支路 (W1/adapter.down) 在训练第一步不接收任何学习信号, 若新模块设计依赖首步梯度行为或诊断首步梯度, 需把这一零初始化静默步计入。

### C4 冻结清单: 哪些 buffer/参数被冻结 (E, diffs, domain_concept_projection, P_bank 等), 依据的代码行

冻结张量分三类。(a) 普通张量属性 (非 Parameter 非 buffer, 不进 state_dict, autograd 常量): ① 概念字典 E=concept_embeddings (model/cbm_models.py:877-879, subspace; 310-311, orth 基座同样); ② diffs=domain_diffs.clone() (cbm_models.py:768); ③ domain_concept_projection = diffs @ E.T (cbm_models.py:992, cal_rank=0 时 DDO 正则固定用它, 见 _domain_projection cbm_models.py:1023-1027); orth 基座另有 domain_concept_projection_full (cbm_models.py:319, 等权评价指标专用)。解释器实测: state_dict 不含 'concept_embeddings'/'diffs'/'domain_concept_projection' 三键。(b) register_buffer (进 state_dict 但无梯度): ④ 知识库全部统计 — CDG: mu/mu_hat/U/eigvals/sigma/P_bank (model/knowledge_modules.py:166-187, P_bank 注释 '冻结'), MPG: P (行205), VTJ: p_c/t_c (行226-227); 文件头声明 '知识库一次性构建后冻结 (register_buffer)' (行13); 解释器实测知识臂 buffers 恰为 knowledge.{P_bank,U,eigvals,mu,mu_hat,sigma}; ⑤ Adapter q_basis (model/adapter.py:61, set_protected_bases 注入 行64-70, free 变体为 None); ⑥ domain_basis (cbm_models.py:922, 仅含子空间模式; headonly 下 =None, 行925-927 — 知识臂即此); ⑦ reliability_prior (cbm_models.py:857/868, C3 权重臂); ⑧ descriptor_redundancy (cbm_models.py:839-840); ⑨ D1 cal_weight (cbm_models.py:798) / D2 _cal_proj=P=I−BBᵀ (cbm_models.py:823); ⑩ full_align 的 aug_basis (cbm_models.py:988); ⑪ DDO-L2 闭式 l2_G/l2_mu (cbm_models.py:457-458); ⑫ delta_freeze_mask (clip_cbm_orth, cbm_models.py:298-300)。(c) requires_grad=False 的参数模块: ⑬ CLIP 主干 (cbm_models.py:874/306), 缓存管线中已被无参 _IdentityEncoder 顶替。注意两点: 可训练参数全集 = 双头 + 知识精炼网络(W1/W2/g0) + (VTJ 的 a) + Adapter(down/up) — 解释器实测 requires_grad 参数数 = 总参数数 (83080/83080, Dm=512); headonly 模式下 gamma_logit=None 且 fixed_gamma=0.0 (cbm_models.py:961-963), 无任何 gamma/gate/delta_B 参数残留 (tests_knowledge.py:262-264 有 '无 SRDA/P4 遗留参数' 断言钉住)。checkpoint 含义: 知识臂 state_dict 只含 knowledge.*(buffer)+双头+adapter(+VTJ a), E/diffs/domain_concept_projection 需重建时外部传入 (tests_knowledge.py:317-321 断言 missing 键 ⊆ {concept_embeddings, diffs, domain_concept_projection}; eval_srda_plus_targets.wire_model 以 {"E":..., "diffs":...} 传入, tests_knowledge.py:473-474)。

置信度：**代码实测**
> F:\CLIP-OOD\model\cbm_models.py:768
> ```
> self.diffs = domain_diffs.clone()
> ```
> F:\CLIP-OOD\model\cbm_models.py:991-992
> ```
> # DDO 等权正交正则的投影 (与 clip_cbm_orth weight_mode="none" 一致)
>         self.domain_concept_projection = self.diffs @ self.concept_embeddings.T
> ```
> F:\CLIP-OOD\model\knowledge_modules.py:184-187
> ```
> p_all = p_all / p_all.norm(dim=-1, keepdim=True).clamp_min(1e-8)
>         self.register_buffer("P_bank", p_all)                    # (C*M, 768) 冻结
> ```
> F:\CLIP-OOD\model\knowledge_modules.py:12-13
> ```
>   - 全部推理无标签 (类别隶属由检索/后验注意力隐式表达), 不使用真实 y
>   - 知识库一次性构建后冻结 (register_buffer)
> ```
> F:\CLIP-OOD\model\adapter.py:61-70
> ```
> self.register_buffer("q_basis", None)        # q/dual 由 set_protected_bases 注入
>         self.dims = {"q": 0, "b_safe_dynamic": 0}
> 
>     @torch.no_grad()
>     def set_protected_bases(self, Q):
>         """注入 Q (dim, k), 正交化后作 buffer (隔离梯度)。"""
> ```
> F:\CLIP-OOD\model\cbm_models.py:925-927
> ```
> else:
>             self.domain_basis = None
>             self.subspace_dim = 0
> ```
> F:\CLIP-OOD\model\cbm_models.py:836-840
> ```
> # C-1: 去冗余开关与冗余度向量 (buffer, 不参与梯度)
>         self.use_redundancy = bool(use_redundancy)
>         if descriptor_redundancy is not None:
>             self.register_buffer('descriptor_redundancy',
>                                  descriptor_redundancy.clone().float().detach())
> ```
> F:\CLIP-OOD\tests_knowledge.py:317-321
> ```
> missing, unexpected = m2.load_state_dict(sd_file, strict=False)
> check(7, "wire 式重建: 无意外键, 缺失仅限冻结张量",
>       not unexpected and set(missing) <= {"concept_embeddings", "diffs",
>                                           "domain_concept_projection"},
>       f"missing={missing}")
> ```
> F:\CLIP-OOD\tests_knowledge.py:74-78
> ```
> expect = {"cdg": 75296, "mpg": 75296, "vtj": 75297, "identity": 0, "capacity": 75312}
> for nm, m in ALL.items():
>     check(1, f"{nm} 模块参数 = {expect[nm]:,}", m.param_count() == expect[nm],
>           f"{m.param_count():,}")
> check(1, "Free Adapter 参数 = 49,152", sum(p.numel() for p in adp.parameters()) == 49152)
> ```

### C5 heldout_val 与模型选择: _evaluate_source_val 的调用点与产物, sel_protocol='final' 的语义 — heldout_val 到底参与不参与选模, 还是仅记录

结论: heldout_val 完全不参与选模, 是训练结束后的事后记录。证据链: (1) 选模语义 — model_selection 默认 'final' (args.py:217-219 'final=固定epoch/严格DG(默认)'), _selection_epoch (main.py:57-60) 使 is_last 仅在最后一个 epoch 为真; _run 开头打印 'Model selection protocol: ...' (main.py:910-911); is_last 块 (main.py:982-996) 把【训练结束那个 epoch】的 source/target 指标快照进 selected_metrics (行983-988), 存 final checkpoint checkpoints/{run_name}_final.pth (行989-994), 记录 final_metrics (行995-996)。'final' 协议下没有任何基于验证指标挑 checkpoint 或 early stopping 的逻辑 — 选的就是训练结束时的模型。(2) heldout_val 的调用点在 epoch 循环【之后】: main.py:1062-1063 `if getattr(self.args, "source_val_cache", ""): self.source_val = self._evaluate_source_val()`, 位于训练循环与 _grad_diag("final") (行1057-1058) 之后, 即 final checkpoint 已存盘、选模已锁定之后才执行; 基类实现只抛 NotImplementedError (main.py:851-853 '--source_val_cache 只在 main_cached 入口可用'), 真实实现在 main_cached.py:251-283: 读 source_val_cache 的 split["heldout_val"] 下标 (行264), 断言 beta==0 (行255), 断言与 train_subset 是同一份划分文件 (行262-263, 保证训练集与验证集不相交), 在干净特征 + 全部扰动特征上各跑一次与目标域评估同一 forward 路径的 _evaluate (行268-272), 产出 dict {cache, cache_sha256, n, clean:{acc,ce}, aug:{各扰动 acc/ce}, mean_aug_acc, mean_aug_ce} (行274-283)。(3) 产物去向: 仅写入结果 json 的 'source_val' 字段 (main.py:1174 `'source_val': getattr(self, "source_val", None)`), 不回写 selected_metrics / best_metrics / 任何模型保存逻辑。默认 source_val_cache='' (args.py:186-188) 时 heldout_val 完全不被读取。选模结果在 json 里表达为 'model_selection' (行1145) + sel_* 键 (行1191) + 'target_acc' 覆盖 (行1192-1193: final 协议取 sel 的 target_acc), 终端日志 [selected@final] (行1209-1216); best_metrics (按 target_acc 最大, 行965-977) 在 final 协议下仅作 '仅对照' (行1217-1218)。一个尚未定性的事实 (建议维度3裁决): _selection_epoch 不分支协议, model_selection='target' (历史对照) 时 is_last 同样只触发于末 epoch, 因此 target 协议下 sel_* 键记录的是末 epoch 指标而非 best-by-target; 历史口径靠 result['target_acc'] = best_metrics (行1192-1193) 承载, 汇总脚本读哪个字段决定两种协议是否可比。

置信度：**代码通读**
> F:\CLIP-OOD\main.py:57-60
> ```
> @staticmethod
>     def _selection_epoch(epoch, total_epochs):
>         """model_selection=final 时, 仅在最后一个 epoch 触发选模保存"""
>         return epoch == total_epochs - 1
> ```
> F:\CLIP-OOD\main.py:910-911
> ```
> logger.info(f"Model selection protocol: {getattr(self.args, 'model_selection', 'final')} "
>                     f"({'严格DG: 目标域不参与选模' if getattr(self.args, 'model_selection', 'final') == 'final' else '历史对照: 按target选模'})")
> ```
> F:\CLIP-OOD\main.py:982-994
> ```
> if is_last:
>                     self.selected_metrics = {
>                         'source_acc': source_metrics['source_acc'],
>                         'target_acc': target_metrics['target_acc'] if target_metrics is not None else None,
>                         'epoch': epoch,
>                         'protocol': self.args.model_selection,
>                     }
>                     if self.args.save_model:
>                         ...
>                         self._ckpt_records['final'] = self._save_run_checkpoint("final")
> ```
> F:\CLIP-OOD\main.py:1057-1063
> ```
> if getattr(self.args, 'grad_diag', False):
>                 self._grad_diag("final")
> 
>             # P1 (2026-11-26): 源域增强验证 —— heldout_val 上的干净 + 扰动 Acc / CE。放在训练与梯度诊断之后;
>             # 与目标域评估是互不相干的两步: --target_eval none 时上面从未读过目标域特征缓存
>             if getattr(self.args, "source_val_cache", ""):
>                 self.source_val = self._evaluate_source_val()
> ```
> F:\CLIP-OOD\main.py:851-853
> ```
> def _evaluate_source_val(self):
>         """P1: 训练结束后在源域留出集 (干净 + 扰动) 上的评估。只有 main_cached 入口实现 (需要增强特征缓存)。"""
>         raise NotImplementedError("--source_val_cache 只在 main_cached 入口可用")
> ```
> F:\CLIP-OOD\main_cached.py:255-264
> ```
> assert self.args.beta == 0, "--source_val_cache 只支持 beta=0 (属性标签填零, 不参与损失)"
>         path = self.args.source_val_cache
>         d = torch.load(path, map_location="cpu", weights_only=False)
>         ...
>         idx = torch.as_tensor(d["split"]["heldout_val"], dtype=torch.long)
> ```
> F:\CLIP-OOD\main.py:1174-1174
> ```
> 'source_val': getattr(self, "source_val", None),
> ```
> F:\CLIP-OOD\main.py:1191-1193
> ```
> **{f'sel_{k}': v for k, v in sel.items()},
>                 'target_acc': (sel.get('target_acc', self.best_metrics['target_acc'])
>                                if sel_mode == 'final' else self.best_metrics['target_acc']),
> ```
> F:\CLIP-OOD\args.py:217-219
> ```
> parser.add_argument("--model_selection", type=str, default='final',
>                         choices=['final', 'target'],
>                         help='F1 选模协议: final=固定epoch/严格DG(默认); target=按target_acc选best(历史对照)')
> ```
> F:\CLIP-OOD\args.py:186-188
> ```
> parser.add_argument('--source_val_cache', type=str, default='',
>                         help='训练结束后在该缓存的 split["heldout_val"] (1200 个样本) 上评估: 干净特征 + 全部扰动特征, '
>                              '逐项 Acc 与 CE 写入结果 json 的 source_val (与目标域评估走同一条 forward 路径)')
> ```
> F:\CLIP-OOD\main.py:1217-1218
> ```
> logger.info(f"Best(Source-or-target监视) Source {self.best_metrics['source_acc']:.2f}% | "
>                         f"Target {self.best_metrics['target_acc']:.2f}% (仅对照)")
> ```

**本维度 gaps（未能从代码/数据得出明确答案的问题）**：

- C2: LD 臂 (ld_mode=ld/isda/pgd) 的鲁棒 CE 内部公式在 ld_training.py (main.py:23-24 导入), 本维度仅核到 main.py 组合层与默认关闭 (args.py:221-226 ld_mode 默认 'none'); 知识臂不使用 LD 臂, 不影响其有效损失口径, 但 LD 内部公式未逐行展开。
- C5: 发现一个未定性行为 — _selection_epoch (main.py:57-60) 不分支协议, model_selection='target' 时 sel_* 键记录的是末 epoch 指标而非 best-by-target (best 走 result['target_acc'], main.py:1192-1193)。是否有意设计未在代码注释/文档中找到说明, 建议协议执行维度独立裁决 (涉及历史 target 对照 run 与新 final run 的字段可比性)。
- C5/C-D: eval_heads_targets.py / eval_srda_plus_targets.py 的事后评估是否或如何使用 heldout_val 未核验 (属维度 D 工程约束范围), 本维度仅确认训练循环内 heldout_val 不参与选模。
- C3: 'AdamW 对 requires_grad=False 参数不更新' 这一条是 PyTorch 标准语义下的推断 (该情形只出现在原始图像入口 main.py, 缓存入口 CLIP 已被无参 IdentityEncoder 顶替, 优化器中根本无 CLIP 参数 — 后者已实测); 未对各 torch 版本单独实测。
- C1: CachedTrainingSession 的 __init__/run/_run/_train_epoch 全部继承自 TrainingSession 未被覆写 — 这是从 main_cached.py 源码全文读出的 (仅覆写 _prepare_datasets/_init_model/_evaluate_source_val/_make_train_subset/_compute_knowledge_bank), 未做运行时 MRO 实测; 结论可信度高但属 code-read。

## 四、维度 D · 工程约束

### D1-1 main_cached._init_model 知识分支的换型+knowledge_setup 调用序列

序列 = 守卫断言 → 换型 __class__ → 构建知识库 kw → 推导 adapter_seed → knowledge_setup → 替换 IdentityEncoder。全部位于 main_cached.py 296-313: (1) 行 298-302 断言 `kt != 'none'` 时必须 `CBM_type == 'clip_cbm_subspace'` 且 `ch4_mode == 'headonly'`; (2) 行 303-304 `from model.knowledge_cbm import clip_cbm_knowledge; self.model.__class__ = clip_cbm_knowledge`; (3) 行 305 `kw = self._compute_knowledge_bank(kt)` (行 315-336, 委托 model/knowledge_bank.build_knowledge_bank, 只读 train_core); (4) 行 306-308 adapter_seed<0 时派生自训练 seed; (5) 行 309-312 `self.model.knowledge_setup(kt, knowledge_kwargs=kw, adapter_rank=..., adapter_seed=a_seed, gate_init=getattr(self.args, 'gate_init', -4.0))` —— gate_init 从 args 完整透传到模块 g0; (6) 行 313 `self.model.clip_model = _IdentityEncoder()`。顺序约束: knowledge_setup 必须在 _init_optimizer 之前 (main.py:69-74 _init_components 顺序为 _prepare_datasets → _init_model → _init_optimizer; main.py:287-291 AdamW(self.model.parameters()) 因此包含知识模块与 Adapter), VTJ 文本编码必须在 IdentityEncoder 替换前 (main_cached.py:296-297 注释明示)。

置信度：**代码通读**
> F:/CLIP-OOD/main_cached.py:296-313
> ```
> kt = getattr(self.args, 'knowledge_type', 'none')
>         if kt != 'none':
>             assert self.args.CBM_type == 'clip_cbm_subspace' \
>                 and getattr(self.args, 'ch4_mode', '') == 'headonly', \
>                 "知识臂需 CBM_type=clip_cbm_subspace + ch4_mode=headonly"
>             from model.knowledge_cbm import clip_cbm_knowledge
>             self.model.__class__ = clip_cbm_knowledge ... self.model.knowledge_setup(kt, knowledge_kwargs=kw, adapter_rank=..., adapter_seed=a_seed, gate_init=getattr(self.args, 'gate_init', -4.0))
>         self.model.clip_model = _IdentityEncoder()
> ```
> F:/CLIP-OOD/model/knowledge_cbm.py:29-31
> ```
> def knowledge_setup(self, knowledge_type, knowledge_kwargs=None,
>                         adapter_rank=32, adapter_seed=0, gate_init=-4.0):
>         """换型后调用: 注册知识模块 + Free Adapter (须在 _init_optimizer 之前)。
> ```

### D1-2 clip_cbm_knowledge.forward 的返回签名与训练循环的消费方式

签名 = `return concept_inv, (logits_ori, logits_inv), regularizer` (knowledge_cbm.py:81): 第一元素是不变分支概念激活 z_a@E_eff.T, 第二元素是 (ori头logits, inv头logits) 元组, 第三元素是 DDO 等权双头 L1 响应。main.py 训练循环消费 (行号): 行 446 `concept_preds, cls_preds, reg_loss = self.model(images)` 解包; 行 451-460 元组分支: `cls_loss = CE(logits_ori) + lambda_inv*CE(logits_inv)` (p4_grad_mode='no_ori' 时只剩 inv 项), `main_logits = logits_inv` (acc 用 inv 头); 行 482-485 concept_loss 仅 beta>0 时计算 (知识臂协议 beta=0, concept_preds 不进损失); 行 487 `orth_loss = self._ddo_norm_loss(reg_loss)`; 行 532-535 增强视图二次 forward 取 `cls_preds_aug[1]` 即 inv logits; 行 537-547 total_loss = cls_loss + alpha*orth_loss + beta*concept_loss + lambda_kl*kl + lambda_graph*graph + align + cal + lambda_rel*rel + lambda_aug_ce*aug_ce; 行 551-558 cons_weight>0 时 KL(p_inv||p_orig) 加进 total_loss。评估侧 (行 622-629) 同样取 logits_inv 为 main_logits。CCFP 若替换 forward, 第二元素必须保持可被 isinstance(cls_preds, tuple) 识别的双头结构 (或单头则走行 461-480 分支)。

置信度：**代码通读**
> F:/CLIP-OOD/model/knowledge_cbm.py:57-81
> ```
> z_k, _ = self.knowledge(z)
>         z_a, r = self.adapter(z_k) ... regularizer = torch.abs(self.classifier[1:](ddo_proj)) ... return concept_inv, (logits_ori, logits_inv), regularizer
> ```
> F:/CLIP-OOD/main.py:446-460
> ```
> concept_preds, cls_preds, reg_loss = self.model(images) ... if isinstance(cls_preds, tuple):
>                 logits_ori, logits_inv = cls_preds ... main_logits = logits_inv
> ```
> F:/CLIP-OOD/main.py:482-487
> ```
> if self.args.beta > 0:
>                 concept_loss = self.loss_fns['concept'](concept_preds, attr_labels.float())
>             else:
>                 concept_loss = torch.tensor(0.0, device=images.device)
> 
>             orth_loss = self._ddo_norm_loss(reg_loss)
> ```

**⚠️ 对抗抽检 dispute（D1-2）**：KL 方向标错 (唯一实质错误, 其余该条逐行核实属实)。答案称 main.py 行 551-558 'cons_weight>0 时 KL(p_inv||p_orig) 加进 total_loss', 这是照抄 main.py:549 的注释; 但代码实算 (main.py:555-557) 为 `p_o = torch.softmax(logits_ori, dim=-1); log_p_i = torch.log_softmax(logits_inv, dim=-1); cons = (p_o * (p_o.log() - log_p_i)).sum(-1).mean()`, 数学上是 D_KL(p_ori ‖ p_inv)。解释器实测: 该表达式 = F.kl_div(log_p_i, p_o) = 0.72475 (KL(ori||inv)), 而 KL(inv||ori) = 0.734, 不相等。代码注释本身把方向写反了, 事实员未核查数学就直接引用注释。对 CCFP 数学设计而言 KL 方向是承重事实, 不能沿用错误注释。

> 修正：该一致性项 = KL(p_ori ‖ p_inv), 即以原始头 softmax 为前景去约束不变头 (sum over 类别, batch 均值), 权重 cons_weight; 位置 main.py:552-558 (条件含 p4_grad_mode!='no_ori' 跳过)。main.py:549 的注释 'KL(p_inv || p_orig)' 是错误注释, GPT 设计时应以实算方向为准; 其余 D1-2 内容 (forward 签名 knowledge_cbm.py:81、main.py 446/451-460/482-487/532-535/537-547/622-629) 经逐行核对全部属实。

### D1-3 768→768 约束在哪些断言/守卫里体现

约束是结构性的 (dim 参数贯穿), 不是 forward 内的运行时 assert: (1) knowledge_cbm.py:44-46 `D = int(self.concept_embeddings.size(1))` 然后 `build_knowledge_module(knowledge_type, dim=D, ...)` —— dim 取自冻结概念字典维数 (ViT-L/14=768); Adapter 同维: knowledge_cbm.py:48-49 `ProtectedLowRankAdapter(D, rank=..., variant='free', ...)`, 其 forward 返回 z_inv + r 同维 (adapter.py:93-94); (2) 精炼分支同维: KnowledgeModuleBase.forward (knowledge_modules.py:109-111) 返回 refine(z,q), RefinementMLP.forward (68-71) 返回 `z + g * self.W2(h)`, W2 = Linear(bottleneck, dim) (行 61); (3) 守卫在 knowledge_setup: knowledge_cbm.py:33-42 拒绝非 headonly / weight_mode≠none / cal_rank>0 / ddo_proj_suppressed / 未知 knowledge_type; (4) 唯一逐位形状断言在测试层: tests_knowledge.py:88-89 T2 `zp.shape == (8, D) and q.shape == (8, D)` 及 T3 行 96 `cdg.P_bank.shape == (6 * 8, D)`。结论: CCFP 接入应在构造处沿用 dim=D 传参, 若需运行时守卫须自行添加, forward 无现成 768 断言。

置信度：**代码通读**
> F:/CLIP-OOD/model/knowledge_cbm.py:44-50
> ```
> D = int(self.concept_embeddings.size(1))                 # 视觉特征维 (ViT-L/14 = 768)
>         self.knowledge = build_knowledge_module(knowledge_type, dim=D, gate_init=gate_init,
>                                                 **(knowledge_kwargs or {})) ... self.adapter = ProtectedLowRankAdapter(D, rank=int(adapter_rank),
> ```
> F:/CLIP-OOD/model/knowledge_modules.py:68-71
> ```
> def forward(self, z, q):
>         g = torch.sigmoid(self.g0)
>         h = torch.nn.functional.gelu(self.W1(torch.cat([z, q - z], dim=-1)))
>         return z + g * self.W2(h)
> ```
> F:/CLIP-OOD/tests_knowledge.py:88-89
> ```
> check(2, f"{nm} z' {tuple(zp.shape)} q {tuple(q.shape)}",
>           zp.shape == (8, D) and q.shape == (8, D))
> ```

**⚠️ 对抗抽检 dispute（D1-3）**：'唯一逐位形状断言在测试层: tests_knowledge.py:88-89 T2 及 T3 行 96' 中 '唯一' 不成立 — tests_knowledge.py:458 还有第三处形状断言 `km.shape == (4, Dm)` (附: 球面 k-means 空簇统计, 行 453-458)。两处被引断言本身引用准确 (88-89 zp/q shape (8,D)、96 P_bank (6*8,D)), 且实质结论仍成立: knowledge_cbm.forward (57-81) 与 KnowledgeModuleBase.forward (knowledge_modules.py:109-111) 均无任何运行时 assert, 768 约束确实只是 dim=D 构造参数贯穿。属轻度过度概括。

> 修正：测试层形状断言共 3 处: tests_knowledge.py:88-89 (T2 模块前向 8×D)、:96 (T3 P_bank (48,768), 解释器实测确认)、:458 (spherical_kmeans 输出 (4,Dm))。'forward 无现成 768 断言、CCFP 须自行加运行时守卫、接入沿用 dim=D' 的核心结论不变。

### D2-1 _save_run_checkpoint 保存什么

main.py:302-311: `path = os.path.join("checkpoints", f"{self.run_name}_{tag}.pth")`; `torch.save(self.model.state_dict(), path)` —— 保存整个 model.state_dict() (含分类头/inv头/Adapter/知识模块参数与知识库 buffer/其他 buffer)。调用点: main.py:977 besttarget tag (target-选模路径), main.py:994 final tag (model_selection=final 的最后 epoch); 历史 best_{DS}*.pth 兼容路径在 975 与 991-992 (no_legacy_ckpt 时跳过)。实测 checkpoint 内容 (Kidentity/Kcapacity/Kcdg 三个 CUB final pth): classifier+inv_classifier 各 63,224、adapter 49,152、knowledge 模块参数+bank buffer、descriptor_redundancy (204,) buffer; 知识模块 bank 以 knowledge.* 前缀完整落入 checkpoint (cdg 含 mu/mu_hat/U/eigvals/sigma/P_bank 共 2,766,600 buffer + refine 75,296 参数)。注意 logs/heads 的 save_head 只存 ori 头 (main.py:1093-1098), 知识臂不可用它重建 (main_knowledge.py:63-66 有明确警告)。

置信度：**数据实测**
> F:/CLIP-OOD/main.py:302-311
> ```
> path = os.path.join("checkpoints", f"{self.run_name}_{tag}.pth")
>         torch.save(self.model.state_dict(), path)
>         logger.info(f"[checkpoint] {path}")
> ```
> F:/CLIP-OOD/checkpoints/CUB_Kcdg_aug_seed1_final.pth:0-0
> ```
> 实测: knowledge.mu (200,768) / mu_hat / U (200,768,8) / eigvals (200,8) / sigma (200,) / P_bank (1600,768) / refine.g0+W1+W2; checkpoint 总量 3,017,700 = 双头126,448+adapter49,152+refine75,296+bank2,766,600+descriptor_redundancy204
> ```

### D2-2 eval_srda_plus_targets.py wire_model 的知识分支重建序列与 write_audit=False 位置

序列 (eval_srda_plus_targets.py): 行 52-53 `kt = rc.get("knowledge_type", "none")` 且非 none 时进入知识分支; 行 58-59 `m = clip_cbm_knowledge.__new__(clip_cbm_knowledge); nn.Module.__init__(m)` shell 重建; 行 60-74 手工挂 ch4_mode='headonly'/weight_mode='none'/p4_grad_mode='shared'/eta_ddo_inv=1.0/cal_rank=0/gate_type='scalar'/fixed_gamma=0 与双头 `nn.Sequential(Flatten, LayerNorm(K), Linear(K, n_cls))`; 行 78-87 `kwd, _audit, _ = build_knowledge_bank(kt, train_cache=..., subset_path=..., knowledge_k=rc.get("knowledge_k", 4), knowledge_rank=rc.get("knowledge_rank", 8), bank_seed=rc.get("knowledge_bank_seed", 42), ..., write_audit=False)` —— write_audit=False 就在第 87 行 (不重写训练期审计 json); 行 88 `m.knowledge = build_knowledge_module(kt, dim=int(E.size(1)), **kwd)`; 行 89-102 重建 buffer 与 checkpoint 逐键对账 (t_c 容差 1e-3, 其余 rtol=1e-4/atol=1e-6, `assert torch.allclose(...) "[wire] 知识库 buffer 同源性破坏"`); 行 103-104 `m.adapter = ProtectedLowRankAdapter(int(E.size(1)), rank=rc.get("adapter_rank", 32), variant="free", seed=0)`; 行 186-203 register concept_embeddings/diffs/domain_concept_projection + clip_model 恒等 stub; 行 206-209 `m.load_state_dict(sd, strict=False)`, `assert not unexpected`, missing 仅容许 MISSING_OK = {concept_embeddings, diffs, domain_concept_projection} (行 31)。

置信度：**代码通读**
> F:/CLIP-OOD/eval_srda_plus_targets.py:78-88
> ```
> kwd, _audit, _ = build_knowledge_bank(   # write_audit=False: 不重写训练期审计 json
>             kt, train_cache=..., ... write_audit=False)
>         m.knowledge = build_knowledge_module(kt, dim=int(E.size(1)), **kwd)
> ```
> F:/CLIP-OOD/eval_srda_plus_targets.py:89-102
> ```
> for bname, bv in m.knowledge.named_buffers():          # 同源性审计: 重建 vs checkpoint
>             key = f"knowledge.{bname}" ... assert torch.allclose(sd_v, bv_v, rtol=1e-4, atol=1e-6), \
>                     f"[wire] 知识库 buffer 同源性破坏: {key} (缓存/种子与训练不一致?)"
> ```

### D2-3 新模块接入时哪些位置必须同步改 (清单)

接入 CCFP 时必须同步的位置: (1) model/knowledge_modules.py 工厂 `_KNOWLEDGE_CLS` 注册表 (行 241-243) + build_knowledge_module 分发 (行 246-264) —— 新 knowledge_type 分支; (2) args.py:68-71 `--knowledge_type choices=['none','identity','cdg','mpg','vtj','capacity']` 加选项; (3) main_cached.py:296-313 _init_model 知识分支 (若 CCFP 走 knowledge_type 通道; knowledge_setup 内部在 model/knowledge_cbm.py:43-55); (4) main_knowledge.py:32-48 preflight (若新臂复用此入口, 需满足 target_eval=none / lambda_aug_ce>0 / train_subset_cache 必填); (5) eval_srda_plus_targets.py wire_model 知识分支行 52-105: 新冻结张量要么可由 build_knowledge_bank 确定性重建 (过 89-102 对账), 要么进 checkpoint 由 load_state_dict 覆盖; 行 31 MISSING_OK 与行 206-207 unexpected 断言会拦截任何键名/结构不匹配; (6) eval_srda_plus_targets.py:232-236 glob patterns —— 新 run_tag 命名须匹配或新增 pattern; (7) tests_knowledge.py T7 wire 式重建镜像 (267-327) 与 T10 源码字符串断言 (409-411) 需同步; (8) 若加新实验臂: run_knowledge_matrix.py CONFIGS/EXPECTED (30-44)。checkpoint 本身无需改 (state_dict 全量自动包含)。

置信度：**代码通读**
> F:/CLIP-OOD/model/knowledge_modules.py:241-264
> ```
> _KNOWLEDGE_CLS = {"identity": IdentityKnowledge, "cdg": CDGKnowledge,
>                   "mpg": MPGKnowledge, "vtj": VTJKnowledge,
>                   "capacity": CapacityControlKnowledge}
> 
> 
> def build_knowledge_module(kind, dim=768, gate_init=-4.0, **kwargs):
> ```
> F:/CLIP-OOD/eval_srda_plus_targets.py:31
> ```
> MISSING_OK = {"concept_embeddings", "diffs", "domain_concept_projection"}
> ```
> F:/CLIP-OOD/main_knowledge.py:32-48
> ```
> def preflight(args):
>     """知识臂启动前硬校验 (外审 P0-E/F: 公共训练条件 + 严格 DG 协议)。"""
>     if getattr(args, "knowledge_type", "none") == "none":
>         raise ValueError(...) ... if getattr(args, "target_eval", "none") != "none":
>         raise ValueError("知识臂协议 target_eval=none (目标域事后评估走 eval_srda_plus_targets.py)")
> ```

### D3-1 CUB identity 臂 checkpoint 的可训练参数总数与分解 (实测)

checkpoints/CUB_Kidentity_aug_seed1_final.pth 实测 (state_dict): 可训练参数 175,600 = 双头 126,448 (classifier 63,224 + inv_classifier 63,224: 各含 LayerNorm(312) 624 + Linear(312→200) 62,600) + Free Adapter 49,152 (down 32×768=24,576 + up 768×32=24,576) + 知识模块 0 (identity 无 knowledge.* 键); 另有非训练 buffer descriptor_redundancy (204,), state_dict 总量 175,804。

置信度：**数据实测**
> F:/CLIP-OOD/checkpoints/CUB_Kidentity_aug_seed1_final.pth:0-0
> ```
> 实测: classifier.1.w/b 312+312, classifier.2.w/b 62400+200; inv_classifier 同; adapter.down.weight (32,768) 24576, adapter.up.weight (768,32) 24576; 无 knowledge.* 键; TOTAL 175,804 (含 descriptor_redundancy 204)
> ```

### D3-2 main.py 日志口径 (Trainable parameters) 与实测对照

main.py:270-274 在 _init_model 内打印 `Total parameters` / `Trainable parameters`, 但知识臂的 knowledge_setup 在 super()._init_model() 之后才注册知识模块与 Adapter (main_cached.py:296-312), 因此日志只计换型前的 headonly 基座。实测 training.log:933392-933393 (2026-12-13 13:58, CUB train_core 4,790 的 K 矩阵 run): `Total parameters: 427,742,961` (含冻结 CLIP) / `Trainable parameters: 126,448` (= 2×63,224 双头, 不含 Adapter 49,152 与知识模块)。即 Kidentity 真实可训练 175,600, 日志少报 49,152; Kcapacity 真实 250,912, 日志少报 124,464; Kcdg 真实 250,896。任何以日志口径做的参数量声明都会低估知识臂。

置信度：**数据实测**
> F:/CLIP-OOD/training.log:933392-933393
> ```
> 2026-12-13 13:58:56,397 [INFO] Total parameters: 427,742,961
> 2026-12-13 13:58:56,397 [INFO] Trainable parameters: 126,448
> ```
> F:/CLIP-OOD/main.py:270-274
> ```
> total_params = sum(p.numel() for p in self.model.parameters())
>         trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
>         logger.info(f"Model initialized: {self.args.CBM_type}")
>         logger.info(f"Total parameters: {total_params:,}")
>         logger.info(f"Trainable parameters: {trainable_params:,}")
> ```

### D3-3 capacity 臂 (knowledge.mlp) 参数数

实测 (构造模块 + checkpoint 双重核验): CapacityControlMLP(768, bottleneck=48) = 75,312 = g0 (768,) + W1.weight (48,768) 36,864 + W1.bias 48 + W2.weight (768,48) 36,864 + W2.bias 768; CUB_Kcapacity checkpoint 中 knowledge.* 恰为这些键, 该臂可训练总量 250,912 (126,448 双头 + 49,152 Adapter + 75,312 capacity)。参照: RefinementMLP (cdg/mpg/vtj 共用精炼) = 75,296 (W1 1536→32 = 49,184 + W2 32→768 = 25,344 + g0 768), VTJ 另加标量 a = 75,297。仓库内既有的 de facto 预算口径见 knowledge_modules.py:75-76 注释: 容量对照 75,312 ≈ A/B 的 75,296, 差 16 —— 即每知识模块 ~7.5 万参数是与既有臂对齐的规模参考。

置信度：**数据实测**
> F:/CLIP-OOD/model/knowledge_modules.py:74-77
> ```
> class CapacityControlMLP(nn.Module):
>     """无知识容量对照臂主体: 768→48→768 带 bias = 74,544 + 门控 768 = 75,312 参数
>     (≈ A/B 的 75,296, 差 16; 输入仅 z, 无知识库)。W2 零初始化 ⇒ 初始 z'=z。
> ```
> F:/CLIP-OOD/checkpoints/CUB_Kcapacity_aug_seed1_final.pth:0-0
> ```
> 实测: knowledge.mlp.g0 (768,) 768; W1.weight (48,768) 36864; W1.bias 48; W2.weight (768,48) 36864; W2.bias 768; state_dict 总量 251,116, 可训练 250,912
> ```

### D4-1 run_knowledge_matrix.py 的敏感耦合点

(1) EXPECTED 冻结协议字典 (行 41-44) 含 `"gate_init": -4.0` 等键, check_run (行 109-126) 对已存在 json 的 run_config 逐键核对, 字段缺失即 stop —— 实测 §2v 全部 seed1 结果 json (CUB/PACS × Kidentity/Kcapacity/Kcdg/Kmpg2/4/8/Kvtj 共 14 份) 的 run_config 中 gate_init 字段缺失 (这些 run 早于 --gate_init 参数加入), 因此今天重跑 run_knowledge_matrix 会因 `gate_init: 字段缺失 (预期 -4.0)` 拒绝续跑而非 skip; 若改 args.py 中 gate_init 默认值, 新启动 run 会写入新值, 与冻结协议 EXPECTED 冲突。(2) run_tag→产物命名耦合: 行 69-74 artifacts() 期望 checkpoints/{name}_final.pth / _besttarget.pth / logs/heads/{name}.pt / logs/weights/{name}, name = `{ds}_{tag}_seed{seed}`, tag 来自 main.py:_make_run_name 的 run_tag 覆盖逻辑 (main.py:894-899) —— 改 run_tag 生成规则即破坏预检。(3) 行 136-141 git clean-or-die: tracked 未提交修改一律拒绝启动。(4) val_eq (行 83-88) 数值走 float、其余走 str —— 改 args 类型 (int/float) 会被吸收, 但改枚举字面量 (如 'headonly') 会让历史 json 校验 stop。

置信度：**数据实测**
> F:/CLIP-OOD/run_knowledge_matrix.py:41-44
> ```
> EXPECTED = {"epochs": 100, "batch_size": 128, "alpha": 1, "beta": 0, "tau": 0.8,
>             "protect_k": 0, "weight_mode": "none", "lambda_aug_ce": 0.5,
>             "target_eval": "none", "CBM_type": "clip_cbm_subspace",
>             "ch4_mode": "headonly", "adapter_rank": 32, "gate_init": -4.0}
> ```
> F:/CLIP-OOD/logs/results/CUB_Kidentity_aug_seed1.json:run_config
> ```
> 实测: gate_init=<absent> (§2v 全部 14 份 seed1 json 均无 gate_init 字段; G2K*/HNF/K*_seed2,3 等后跑 json 有 gate_init=-2.0/-4.0)
> ```

### D4-2 run_gate_ablation.py / run_headonly_family.py 的敏感耦合点

run_gate_ablation.py: 行 24 `GATE_INIT = -2.0`, 行 52 命令行显式传 `"--gate_init", str(GATE_INIT)`, 行 33-36 EXPECTED gate_init=-2.0 —— gate_init 默认值变化不影响它, 但它 import `artifacts, existing_artifacts, val_eq` 自 run_knowledge_matrix (行 20), 重命名/移动这些函数会破坏。run_headonly_family.py: 行 46-49 EXPECTED 含 gate_init=-4.0, 但 knowledge_cmd (行 62-70) 与 HNF_RUN (行 34-44) 命令行均【不传】--gate_init —— 依赖 args.py:78-80 的默认 -4.0; 若改 args 默认值, 该脚本重跑/续跑将产生与冻结协议不一致的新 run 并被自己的 check_run 或后续审计判为不一致。两脚本均有 git_clean_or_die (run_gate_ablation.py:39-44, run_headonly_family.py:52-57)。两者 check_run 同样要求历史 json 具备全部 EXPECTED 字段 (缺失即 stop)。

置信度：**代码通读**
> F:/CLIP-OOD/run_headonly_family.py:46-49
> ```
> EXPECTED = {"epochs": 100, "batch_size": 128, "alpha": 1, "beta": 0, "tau": 0.8,
>             "protect_k": 0, "weight_mode": "none", "lambda_aug_ce": 0.5,
>             "target_eval": "none", "CBM_type": "clip_cbm_subspace",
>             "ch4_mode": "headonly", "gate_init": -4.0}
> ```
> F:/CLIP-OOD/run_gate_ablation.py:20-24
> ```
> from run_knowledge_matrix import artifacts, existing_artifacts, val_eq
> 
> PY = sys.executable
> CLIP = "ViT-L/14"
> GATE_INIT = -2.0
> ```
> F:/CLIP-OOD/args.py:78-80
> ```
> parser.add_argument('--gate_init', type=float, default=-4.0,
>                         help='精炼门控 g0 初始化 (§2v 解除静音消融: -2; 默认 -4 与 K14 一致; ...')
> ```

### D4-3 run_i_matrix_phase1.py 的敏感耦合点 (I0/I2/I5/I7ddo 等历史臂)

(1) 行 42-72 各臂命令: I0/I7/I7ddo 走 main_cached.py 且 `--CBM_type clip_cbm --weight_mode none` (I7/I7ddo 另加 `--adapter free`); main_cached.py:288-295 的 I7 分支以 `CBM_type=='clip_cbm' and adapter!='none'` 为触发条件并换型 clip_cbm_ddo_adapter (main_cached.py:51-100, 其 forward 逐行镜像 clip_cbm_orth) —— 改 adapter 默认值 (args.py:56-58 default 'none')、改该守卫或改 clip_cbm_orth.forward 都会改变 I0/I7ddo 行为或其重训等价性。(2) 行 76-78 expect 字典 {dataset, seed, epochs, lambda_aug_ce, CBM_type, adapter, cal_rank} 与行 104-113 续跑校验逐键比较已存 json 的 run_config, 不一致即 `sys.exit(1)` —— 新增/改名这些 args 或改变其默认值会令 expect 取到新默认而与旧 json 不符。(3) 行 31-40 公共协议参数 (train_subset_cache/source_val_cache/aug_subspace_file/target_eval none/lambda_aug_ce/no_legacy_ckpt/save_head) 与 main_cached._make_train_subset 的五条断言 (main_cached.py:238-243, 划分文件结构 {split:{train_core,heldout_val}, labels}) 和 aug 配对 view_seed 派生 (main_cached.py:211-214, `seed*1000003+11`) 硬耦合 —— 改派生公式或断言破坏 rng_audit 复现与 T8。(4) 结果文件名 `{ds}_{tag}_{suffix}_seed{seed}.json` 依赖 --run_tag `I?_aug` 命名, eval_srda_plus_targets.py:232-236 的 glob (`*_I?_aug_seed*.json` 等, 单字符 `I?`) 依赖此命名。(5) wire_model 读 run_config 的 knowledge_type/knowledge_k/knowledge_rank/knowledge_bank_seed/adapter_rank/train_subset_cache 带默认回退 (eval_srda_plus_targets.py:78-87, 103-104) —— 改名这些 args 会使历史 json 重建取错回退值。

置信度：**代码通读**
> F:/CLIP-OOD/run_i_matrix_phase1.py:104-113
> ```
> prev = json.load(open(result_path, encoding="utf-8"))
>                 rc = prev.get("run_config", {})
>                 bad = {k: (rc.get(k), v) for k, v in expect.items() if rc.get(k) != v}
>             ...
>             if bad:
>                 print(f"[refuse] {name} 配置不一致 {bad} —— 请改 --run_suffix 或删除旧文件", flush=True)
>                 sys.exit(1)
> ```
> F:/CLIP-OOD/main_cached.py:288-295
> ```
> if getattr(self.args, 'CBM_type', '') == 'clip_cbm' \
>                 and getattr(self.args, 'adapter', 'none') != 'none':
>             self.model.__class__ = clip_cbm_ddo_adapter ... self.model.adapter_setup(getattr(self.args, 'adapter', 'free'),
>                                      rank=getattr(self.args, 'adapter_rank', 32), seed=a_seed)
> ```

### D4-4 tests_knowledge / 其他被历史路径锁定的耦合

tests_knowledge.py:409-411 T10 对 main_cached.CachedTrainingSession._init_model 源码做字符串断言: 必须含 `"kt != 'none'"` 与 `"getattr(self.args, 'knowledge_type', 'none')"` —— 重构该函数 (变量改名、分支重写) 会直接打挂 T10; T10 还调用 main_knowledge.preflight 校验 5 配置与拒绝路径 (423-447)。tests T1 硬编码参数期望 {cdg:75296, mpg:75296, vtj:75297, identity:0, capacity:75312} 与 Adapter 49,152 (行 74-78) —— 改任何既有模块结构都需同步。另: run_knowledge_matrix.py:136-141 / run_gate_ablation.py:39-44 / run_headonly_family.py:52-57 的 git-clean 门意味着任何未提交改动都会阻止历史 runner 启动 (行为约束)。knowledge_bank 审计 json 路径 `cache/knowledge_bank_{dataset}_{kt}[_K{k}].json` (knowledge_bank.py:172-177) 被训练/评估共用, 改命名会破坏审计对账与 eval 的 write_audit=False 语义。

置信度：**代码通读**
> F:/CLIP-OOD/tests_knowledge.py:409-411
> ```
> src = inspect.getsource(__import__("main_cached").CachedTrainingSession._init_model)
>     check(10, "知识分支由 knowledge_type != 'none' 守卫 (默认不触发)",
>           "kt != 'none'" in src and "getattr(self.args, 'knowledge_type', 'none')" in src)
> ```
> F:/CLIP-OOD/model/knowledge_bank.py:172-177
> ```
> os.makedirs("cache", exist_ok=True)
>     # MPG 的 K 三档 (K2/K4/K8) 共用 kt="mpg", 审计文件必须按 K 独立命名, 防止互相覆盖
>     k_suffix = f"_K{int(knowledge_k)}" if kt == "mpg" else ""
>     audit_path = os.path.join("cache", f"knowledge_bank_{dataset}_{kt}{k_suffix}.json")
> ```

### D5-1 tests_knowledge.py T1-T11 各测试主题与可复用性

T1 (行 72-78) 参数量严格匹配预注册 {cdg:75296, mpg:75296, vtj:75297, identity:0, capacity:75312} + Adapter 49,152 —— 模式可复用, 期望值须为 CCFP 重写。T2 (81-90) 输入输出 B×768 + 初始 z'==z 逐位 (identity-preserving) —— 对任何 768→768 恒等初始化新模块直接适用。T3 (93-144 + 453-458) CDG 专属: M=8/±配对/sqrt(clamp(λ−σ²,0))/后验手算/公式可区分性/spherical_kmeans —— 仅当 CCFP 含类条件库时部分适用, 手工重构造+可区分性对照的方法论可移植。T4 (147-159) batch 独立性 (单样本/批内/重排一致) —— 直接适用。T5 (162-202) 多步 backward/step 逐参数非零梯度 + 冻结 buffer 逐位不变 —— 直接适用 (含 VTJ a 标量与 Adapter up/down)。T6 (240-264) 模型级: ori 头不经知识模块、DDO = 双头 [1:] 先 abs 后加 (含 LayerNorm)、ori 扰动不影响 inv、无 SRDA/P4 遗留参数 —— 对接管不变分支的 CCFP 直接适用。T7 (267-327) 真实 torch.save/load + wire_model 式 __new__ 重建 + load 前 buffer 对账 + 重建后 logits 逐位一致 —— 模式直接适用, 需加 CCFP 的 kw/buffer。T8 (330-405) train_core 严格性: 非连续索引手工协方差/β 迹匹配/heldout 扰动不变性/SHA256 审计 —— CDG bank 专属核验 + 通用的 bank 隔离方法论 (若 CCFP 有自己的 bank builder 应同样测)。T9 (docstring 行 11) GPU smoke 独立执行, 实现在 run_smoke_knowledge.py (5 配置 × 2 epoch × seed 901, main_knowledge 入口)。T10 (408-451) 既有路径隔离 (源码字符串断言) + preflight 5 配置 + I7 Adapter 恒等 —— 部分适用, 源码断言需随 CCFP 改动同步。T11 (461-484) HNF (headonly-no-Free) wire 分支重建逐位一致 —— HNF 专属, wire 分支模式对新分支可复制。

置信度：**代码通读**
> F:/CLIP-OOD/tests_knowledge.py:3-13
> ```
> T1  参数量严格匹配预注册
> T2  输入输出 B×768; 初始输出与输入严格相等
> T3  CDG 库数学: 形状/±配对/sqrt(clamp(λ−σ_c²,0)) 缩放(σ²=方差, 与实现同式核验)/后验
> T4  batch 独立性
> T5  多步 backward/step: 逐参数梯度核验; 冻结知识库逐位不变
> T6  原始头不受知识模块影响; DDO 双头等价 ([1:] 含 LayerNorm, 先 abs 后加)
> T7  真实文件 torch.save/torch.load + wire_model 式重建: concept/双 logits/预测一致
> T8  train_core 严格性: 非连续索引 aug 配对手工协方差/β 迹匹配/heldout 不变性/SHA256
> T9  GPU smoke —— 独立执行 (需批准), 本文件不含
> T10 既有路径隔离 + smoke 入口参数检查 (5 配置 preflight 全过)
> T11 HNF wire 分支重建验收 (headonly-no-Free: 双头恢复 + 逐位一致)
> ```
> F:/CLIP-OOD/run_smoke_knowledge.py:1-2
> ```
> """§2v smoke test: 知识臂接线验证 (CUB × 2 epochs × seed 901, 5 配置串行)。
> 目的: 知识库构建 / 前反传 / 双头训练 / 源域评估 / checkpoint 保存全链走通, 非结果判读。"""
> ```

**本维度 gaps（未能从代码/数据得出明确答案的问题）**：

- CCFP 参数预算无冻结数字: 仓库内不存在任何 CCFP 专项参数预算声明; 仅能给出 de facto 参照 —— 每个知识模块 ~75k 参数 (cdg/mpg 75,296 / vtj 75,297 / capacity 75,312, knowledge_modules.py:14 注释与实测一致), 现有知识臂整臂可训练上限 250,912 (Kcapacity 实测)。预算决定权在 GPT 数学设计, 本维度无法从代码推出。
- 768→768 无运行时断言: clip_cbm_knowledge.forward 与 knowledge_setup 均无形状 assert, 同维性完全靠 dim=D 传参结构 + T2 测试保证; 若 CCFP 设计要求硬守卫 (如 forward 内 assert z.size(-1)==768), 属新增改动, 现状未提供。
- CCFP 接入通道未定: 现有两个入口约束不同 —— main_cached._init_model 直接换型 (仅断言 CBM_type/ch4_mode, main_cached.py:300-302), main_knowledge.py preflight 另要求 target_eval=none / lambda_aug_ce>0 / train_subset_cache 必填 (main_knowledge.py:32-48); CCFP 走哪个入口、是否放宽 preflight 由冻结设计决定, 本维度只列出现状约束。
- wire_model 的 Adapter 以 seed=0 重建 (eval_srda_plus_targets.py:103-104) 而训练侧 adapter_seed 默认派生自训练 seed (main_cached.py:306-308); 当前无害 (load_state_dict strict=False 用 sd 覆盖全部 Adapter 权重, 行 206), 但若 CCFP 引入'重建而非加载'的新冻结张量, 必须像 build_knowledge_bank 一样做到同种子确定性, 否则 89-102 对账断言会拦下。
- 本轮为只读审计, 未执行 tests_knowledge.py / run_smoke_knowledge.py, T1-T11 的'当前通过状态'未由本轮复跑验证 (仅代码主题与结构核实); repo 最近提交 6a7190e 声称 T11 验收 72/72 全过, 未独立复核。
- 历史 §2v seed1 的 14 份结果 json 缺 gate_init 字段是事实 (run_config 实测), 但由此产生的行为后果 (run_knowledge_matrix 重跑会在预检阶段全量 stop) 未实际执行脚本验证, 系从 check_run 代码逻辑 (run_knowledge_matrix.py:109-126, 字段缺失即 stop) 推得 —— 属高置信代码推演而非运行验证。


---

## 五、第一阶段审计交付（已完成，commit `b8aae3d`）

pre-handoff-audit workflow（8 agents，三维度 + 逐项对抗验证）产出 7 条实锤 findings，全部修复并验证：

| # | 级别 | 问题 | 修复 | 验证 |
|---|---|---|---|---|
| 1 | high | 三 runner 数值比较 int-vs-float 使 27 个已完成 run 的 skip 分支全部误报 stop | 类型感知 `val_eq`（数值走 float，其余 str） | dry-run：G2 8 skip / family 5 skip 恢复可达 |
| 2 | medium | family check_run 缺 knowledge_type 校验 | 按臂传入期望 kt | dry-run 通过 |
| 3 | medium | ablation check_run 缺 knowledge_k 校验（MPG K 值污染可静默 skip） | mpg 臂校验 k | dry-run 通过 |
| 4 | low | eval 重建经 build_knowledge_bank 无条件重写训练期审计 json（vtj 的 text_emb_sha256 设备相关） | `write_audit=False` 开关，评估侧不落盘 | 代码审查 |
| 5 | low | main_knowledge `--save_head` 产物仅含 ori 辅助头与警告矛盾 | 运行时显式警告（保留参数以维持 r2 协议命令行对齐） | 代码审查 |
| 6 | low | tests 文件头缺 T11 条目 | 补齐 | — |
| 7 | low | 文档 §九 W₂ Fro 区间"5.5-6.4"仅覆盖 CUB（PACS 4.73-5.42） | 区间修正并注明来源 | 解释器实测复核 |

测试回归：tests_knowledge.py **72/72** 通过。

## 六、尚未解决问题与实现风险（供 GPT 设计参考）

1. **类别后验 q_c 无现成路径**：模型内部对双头 logits 的显式 softmax 只有 cons_weight（默认 0.0，关闭）的一致性损失（B2 dispute 确认）——CCFP 的 m(z)=Σ q_c m_c 需调用方自行 `softmax(logits_ori, dim=-1)`；且 ori 头是辅助头，其校准状态（无温度机制、受 DDO+CE 联合塑形）是设计必须回答的开放问题。
2. **梯度静默步**：零初始化组件（W₂/up）使上游（g₀/W₁/adapter.down）在首个 step 梯度恒为零，一次 optimizer.step() 后才全部激活（C3 dispute 解释器实测：4/15 → 15/15）——CCFP 若含零初始化组件同样适用，学习率/warmup 设计需考虑。
3. **main.py:549 KL 方向注释与实算相反**：实算 = KL(p_ori ‖ p_inv)（ori 头为前景约束 inv 头，main.py:552-558，cons_weight 门控）——涉及一致性/净化损失方向的设计以实算为准；该注释属代码缺陷，修正需外审批准（不改行为）。
4. **参数预算口径**：类别条件 mask C×768（CUB 153.6K / PACS 5.4K，相差 28×）与全局 Mask（768）及旧模块预算（75K）口径互不相同——capacity 匹配方案需设计裁定（见 §四 D3 实测参数分解）。
5. **类别条件化强度依赖 C**：PACS 仅 7 类，动态 mask 的类别分化空间有限；类别条件 vs 全局 mask 的差异预计只在 C 类多的数据集（CUB/AWA2）可观察——首轮解读需预设该边界。
6. **fp16 缓存归一化不一致**：train 缓存未归一化（范数 ~18），aug 缓存已归一化（A1/A2 实测）——CCFP 的统计量计算必须沿用 knowledge_bank 的"先归一化再使用"约定，否则踩归一化错配坑。

## 七、交付状态

- 审计与事实工作流合计 16 agents / ~450 次工具调用（pre-handoff-audit + ccfp-fact-sheet），全部断言带 file:lines 引用与置信度分级
- 修复 commit：`b8aae3d`（7 findings）+ `9d771a7`（草稿清理）；本报告由 journal 程序化生成（引用逐字保真）
- 边界承诺已遵守：未实现 CCFP、未修改 Free Adapter、未动历史实验定义、未使用 GPU、未启动新目标域评价
