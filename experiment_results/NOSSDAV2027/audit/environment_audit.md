# 环境审计结论 (2026-12-24)

五路并行只读审计(方法代码 / checkpoint / 数据 / 已有结果 / 工程约定)+ 缺口审查,
共 6 个审计代理、300 次工具调用。以下为影响 E1–E5 实现的结论。

## 可直接复用

| 资产 | 位置 | 说明 |
|---|---|---|
| 分类头(全部可训练产物) | `logs/heads/{run}.pt` | 7 方法×3 seeds×PACS/CUB 共 42 个论文口径头全部在盘; 头内含 run_config 可完整重建模型; sha256 在 source_selection 与 target_eval json 双重锁定 |
| 冻结 CLIP ViT-L/14 | `clip_weights/ViT-L-14.pt` (932MB) | 概念嵌入 E 与 reliability 缓存键绑定其 sha256 前 16 位, 必须用本地文件 |
| 事后评估链 | `eval_heads_targets.py` HeadEvaluator | run_config 重建 + strict 换头 + 训练管线同一前向; validate_stage0 已对 27 头逐位验证 |
| 原始图像 | `data/pacs/PACS/`(205MB, art 2048 张 227×227 JPEG), `data/CUB/CUB_200_2011`(11788 张)+`CUB-200-Painting`(3047 张 JPEG) | PIL 可读; PACS 源 photo_test 334 / 目标 art_test 2048; CUB 源 test 5790 / 目标 3047 |
| 划分 | `cache/{ds}_train_aug.pt` split.train_core/heldout_val | seed42 分层 80/20, heldout_val = 源域验证集 (E5-S2 用) |
| 特征缓存范式 | `encode_features.py` + `build_split_aug_cache.py` | 扰动→编码→缓存+meta 模板; target_test 口径 = encode_image 原始 fp16 未归一化 |
| 开销基准 | `bench_ch3_overhead.py` | 计时脚手架(同步+墙钟/预热/重复/显存/独占 GPU 守卫); 推理只含概念投影+头, E3 需扩展 |
| Clean 基准 | `experiment_results/Ch3-Supplement/unified_main.md` | PACS: CE 85.73±1.37 / DDO 87.27±1.04 / DuPo-L 87.01±1.09 / DuPo-V 87.68±2.56 / DuPo 88.10±1.86; CUB: 48.46±0.35 / 56.20±0.67 / 56.73±0.59 / 57.23±0.45 / 57.93±0.37 |

## 关键事实

1. **五方法推理计算图逐位一致**: logits = classifier(LN(L2norm(feat) @ E.T));
   LD/DDO 正则只进训练损失, 评估永远用干净 logits (main.py:127 守卫)。
   方法间差异只在分类头权重数值 → RQ4 有结构性证据。
2. **训练协议**: model_selection=final; λ 强度只按源域 heldout_val 的综合得分
   R_joint 选择并 git 锁定; 训练全程不读目标域; 事后目标域评估有 sha256 守卫。
3. **论文口径头映射**(build_ch3_supplement.cell()):
   PACS: DuPo=hybrid_isda_x2, DuPo-V=viscov_isda_x1, DDO=p4_dose_a1,
   DuPo-L=p4_isda_lang_x1, DDO-L2=p4_l2_a1, DuPo-Rand=hybridrand_x1, CE=p4_dose_a0;
   CUB: DuPo=hybrid_isda_x4, DuPo-V=viscov_isda_x4, DDO=p1_dose_a2,
   DuPo-L=s1c_isda_x4, DDO-L2=s1b_orig_l2_a2, DuPo-Rand=hybridrand_x4, CE=p1_dose_a0。
   (实现代码仍从 source_selection json 现场解析, 此处仅为审计快照。)
4. **环境**: 训练/评估环境 = `D:/anaconda3/envs/trl4060/python.exe`
   (py3.10.19, torch 2.9.1+cu126, OpenAI clip, PIL 12.0); 根目录 venv 缺 clip/pandas
   不可用。GPU RTX 4060 8GB 空闲(桌面应用占 ~2.4GB)。F 盘余 346G。
5. **CUB 标签**: txt 内 1-based, loader 内减一; 划分文件与缓存标签逐位断言锚定。
   PACS 标签 0-based 直接用。
6. **磁盘/缓存体积**: 19 条件×3 子集×2 数据集 ≈ 24 万次编码, 特征缓存 ~0.5GB fp16。

## 已规避的坑(审计发现)

- 根目录 `best_CUB.pth`/`best_CUB_selfinal.pth` 是 2026-11-20 1-epoch smoke 覆盖后
  的废权重; `best_*.pth` 全部不用于本实验。
- `checkpoints/` 下 I0–I7ddo 是第四章 SRDA+ 命名空间, 与第三章无关。
- 评估 CLIP 权重必须显式传本地路径, 默认 'ViT-L/14' 会触发下载且身份链断裂。
- 新脚本不加 `-X utf8` (AWA2 概念嵌入陷阱; 本批只用 PACS/CUB 不触发, 但防扩集埋雷)。
- 条件缓存一律写 `cache/nossdav2027/` 新路径, 严禁覆写既有 cache/*.pt。
- PACS 源域 batch=128 / CUB=256 为数据集级协议差异(仅影响训练, 本批不训练)。
- PACS art 与 CUB-P 原图本身是 JPEG(质量未知), E1 是有损→有损重编码, 报告注明;
  Q95 档应≈clean, 作为管线漂移参照。

## 审计裁决的三个矛盾

1. 缓存归一化: target_test/train = **未归一化** fp16 (归一化在 forward 内);
   train_aug = L2 归一化。条件缓存走前者。
2. 方法行数: unified_main.md 为 8 方法行; 本实验按 §6.3 取 7 方法(不含 Random-ISDA)。
3. E4 计费: 按 GPT 协议取**压缩图像字节**, 特征传输留作 E6 扩展。
