import argparse


def get_args():
    parser = argparse.ArgumentParser(description="domain-invariant CBM.")

    # HYPERPARAMETERS ##
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--wandb', action="store_true", default=False)
    # parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument("--alpha", type=float, default=1, help="orthogonality loss weight")
    parser.add_argument("--beta", type=float, default=0, help="concept supervision weight")
    parser.add_argument("--lambda_kl", type=float, default=0.01, help="KL reg weight for domain residual (prior_residual strategy)")
    parser.add_argument('--lambda_anchor', type=float, default=0.1,
                        help='projector-diff anchor weight: ||P_adapt-P_text||_F^2 (full_align)')
    parser.add_argument('--lambda_visual', type=float, default=0.1,
                        help='visual calibration weight: ||P_adapt-P_aug||_F^2 (full_align)')
    parser.add_argument('--protect_k', type=int, default=0,
                        help='SPDA: 类别判别子空间维数; 0=按 tau_c 能量阈值自适应')
    parser.add_argument('--cal_rank', type=int, default=0,
                        help='P4 低秩概念校准: ΔE=U Vᵀ 的秩 r; 0=关闭 (冻结 E)')
    parser.add_argument('--lambda_cal', type=float, default=0.01,
                        help='P4 概念校准锚定权重: lambda_cal * ||ΔE||_F^2')
    parser.add_argument('--p4_grad_mode', type=str, default='shared',
                        choices=['shared', 'detach', 'frozen', 'no_ori'],
                        help='B4 梯度隔离四臂 (2026-11-30, GPT Phase 1 第一优先; 仅 cal_rank>0 且双头下定义): '
                             'shared=现状 (原始分支 CE+DDO 与不变分支共享 E′, 默认逐位不变); '
                             'detach=臂 B 原始分支用 E′.detach() (值同现状, 仅断开对 U/V 的梯度, CE 与 DDO 同时隔离); '
                             'frozen=臂 C 原始分支用冻结 E (未校准投影); '
                             'no_ori=臂 D 原始头整体退出训练 (损失只剩 λ_inv·CE_inv 与不变头 DDO)')
    parser.add_argument('--ddo_proj_suppressed', action='store_true', default=False,
                        help='B5 (GPT 代码审查 3.2): 不变头的 DDO 投影先过与 z_inv 相同的视觉抑制 '
                             '(D P_vis Eᵀ) 对照历史 D Eᵀ —— training–inference alignment; 默认关闭 = 历史行为')
    parser.add_argument('--concept_dict', type=str, default='real', choices=['real', 'random'],
                        help='B7 泄漏审计 (GPT Phase 1 第 4 项; CBM-Suite 式随机概念对照): '
                             'random = 用同维数 (K×768) 的种子随机单位方向替换真实概念字典 '
                             '(概念激活与 DDO 投影全链走随机 E) —— 若精度接近 real 则概念通道在承载'
                             '非概念类别信息 (泄漏), 若大幅下降则概念语义真实有效; real = 历史行为')
    parser.add_argument('--concept_seed', type=int, default=0,
                        help='B7: 随机概念字典的种子 (与训练 seed 相互独立)')
    parser.add_argument('--cal_weight_file', type=str, default='',
                        help='D1 概念可靠性加权锚定: ω 文件 (compute_concept_weights.py 产出; 默认取 '
                             'omega_stability 键, 可用 --cal_weight_key 换); 空=统一 Frobenius 锚定 (历史 P4)')
    parser.add_argument('--cal_weight_key', type=str, default='omega_stability',
                        help='D1: ω 文件内的键名 (omega_stability / omega_disc)')
    parser.add_argument('--cal_weight_shuffle', type=int, default=0,
                        help='D1 对照: 同分布随机打乱 ω 的种子 (0=不打乱); 区分"加权语义"与"非均匀强度"')
    parser.add_argument('--cal_residual', type=str, default='free', choices=['free', 'domain_orth', 'random_orth'],
                        help='D2 域正交补受限残差: ΔE = U(VP)ᵀ, P=I−BBᵀ (buffer 固定基, 梯度隔离); '
                             'domain_orth=冻结 B_text (单头与 SRDA 的 v1 统一固定基, SRDA 实际 B_safe 版本后置); '
                             'random_orth=同维随机正交子空间对照 (cal_proj_seed); free=历史行为')
    parser.add_argument('--cal_proj_seed', type=int, default=0,
                        help='D2: random_orth 对照子空间的种子')
    # §2o SRDA+ 正式集成 (2026-12-05, 外审 cfcf21a 批准; 仅 main_spda 管线消费)
    parser.add_argument('--adapter', type=str, default='none',
                        choices=['none', 'free', 'q_protected', 'dual_protected'],
                        help='SRDA+ 受保护低秩 Adapter 变体 (仅作用于不变分支; none=原始 SRDA)')
    parser.add_argument('--adapter_rank', type=int, default=32, help='Adapter 低秩秩 r (§2m 首选 32)')
    parser.add_argument('--adapter_seed', type=int, default=-1,
                        help='Adapter 初始化 generator 种子; -1 (默认) = 随训练 seed 派生 '
                             '(§2q: 同训练 seed 下 Free/Q/Dual 初始化一致)')
    parser.add_argument('--adapter_no_detach_basis', action='store_true', default=False,
                        help='Dual 残差投影基不 detach (默认 detach, 隔离梯度, SRDA 梯度路径不变)')
    parser.add_argument('--lambda_aug_ce', type=float, default=0.0,
                        help='§2o 匹配增强训练: 配对光度视图 CE 权重 (与 args.beta 的属性 BCE 无关, 勿混用)')
    # §2v 知识利用臂 (V2.2.1, 仅 main_cached; 需 CBM_type=clip_cbm_subspace + ch4_mode=headonly)
    parser.add_argument('--knowledge_type', type=str, default='none',
                        choices=['none', 'identity', 'cdg', 'mpg', 'vtj', 'capacity'],
                        help='不变分支知识模块 (SRDA 位置替换): none=关闭 / identity=恒等基准 / '
                             'cdg=类条件分布 / mpg=多原型 / vtj=视觉-文本联合 / capacity=无知识容量对照')
    parser.add_argument('--knowledge_k', type=int, default=4,
                        help='MPG 每类原型数 K (消融维度 2/4/8)')
    parser.add_argument('--knowledge_rank', type=int, default=8,
                        help='CDG 类内协方差低秩秩 r (设计 A3: r=8)')
    parser.add_argument('--knowledge_bank_seed', type=int, default=42,
                        help='知识库构建种子 (k-means/采样库), 与训练 seed 解耦')
    parser.add_argument('--gate_init', type=float, default=-4.0,
                        help='精炼门控 g0 初始化 (§2v 解除静音消融: -2; 默认 -4 与 K14 一致; '
                             '仅改门控初始值, W2 零初始化与其余结构不动 —— 外审批准范围)')
    # §2x CCFP V1 (仅 main_cached/main_ccfp; 需 CBM_type=clip_cbm_subspace + ch4_mode=headonly;
    # 外审公式级设计冻结版: 有界软 Mask 768 参数 + L_suff 0.5 + L_pur 1.0)
    parser.add_argument('--ccfp_type', type=str, default='none',
                        choices=['none', 'insure_soft', 'global', 'classcond'],
                        help='Module1 = CCFP 特征净化: insure_soft=b=0 (INSURE-Soft 对照) / '
                             'global=全局 Fisher-Stability 先验 / classcond=类别条件先验+收缩')
    parser.add_argument('--ccfp_lambda_suff', type=float, default=0.5,
                        help='类别信息保持损失权重 (设计 5.3 固定 0.5)')
    parser.add_argument('--ccfp_lambda_pur', type=float, default=1.0,
                        help='配对净化损失权重 (设计 5.3 固定 1.0)')
    parser.add_argument('--ccfp_alpha', type=float, default=0.01,
                        help='Fisher 相对正则化 alpha (eps_F = max(0.01*mean(VW), 1e-8); '
                             '001 实证冻结口径)')
    parser.add_argument('--ccfp_shrink', type=float, default=64,
                        help='类别先验向全局收缩常数 (omega_c = n_c/(n_c+shrink); 首轮固定 64)')
    parser.add_argument('--lambda_rel', type=float, default=0.0,
                        help='A1 语义关系约束权重: top-k 邻域 Gram 结构保持; 0=关闭')
    parser.add_argument('--anchor_topk', type=int, default=5,
                        help='A1: 语义邻域 top-k')
    parser.add_argument('--redundancy', action="store_true", default=False,
                        help='C-1 去冗余 RW-DDO: logits 减 log(c_j), 冗余描述符降话语权')
    parser.add_argument('--redundancy_topk', type=int, default=0,
                        help='C-1: 冗余统计稀疏化 top-k; 0=全矩阵')
    parser.add_argument('--freeze_delta_file', type=str, default='',
                        help='E1 干预: 冻结象限掩码文件 (含 "indices" LongTensor); 空=关闭。'
                             '掩码内描述符的 residual 每个 step 后强制回零, 权重退化为先验')
    parser.add_argument('--grouped_weights', action="store_true", default=False,
                        help='E3 方案 B: 近重复簇级分组加权 (簇级先验+残差, 抑制重复计权:'
                             '单元素簇复制下相对份额严格不变, 全单元素簇时严格退化回 RW-DDO)')
    parser.add_argument('--cluster_threshold', type=float, default=0.9,
                        help='E3: 方向 |cos| 聚簇阈值 (仅依据离线相似度分布选择, 不按目标精度调)')
    parser.add_argument('--inject_file', type=str, default='',
                        help='E3 扰动实验: 注入描述符列表 json (含 "prompts"); 空=关闭。'
                             '仅实验驱动层使用, 在数据集构建前 patch target_text_prompts')
    parser.add_argument('--cls_rank', type=int, default=16,
                        help='M2 class-conditional selection: low-rank correction rank r')
    parser.add_argument('--lambda_cls_sparse', type=float, default=0.01,
                        help='M2 concept selection sparsity reg weight')
    parser.add_argument('--lambda_graph', type=float, default=0.1,
                        help='graph Laplacian reg weight on residual (pr_graph mode)')
    parser.add_argument('--weight_mode', type=str, default='prior_residual',
                        choices=['none', 'fixed', 'residual', 'prior_residual', 'pr_graph', 'ca_fixed'],
                        help='none=Original DDO; fixed=Soft Reliability; residual=Residual Only; prior_residual=full method; pr_graph=+graph Laplacian; ca_fixed=类别感知固定权重(CA-Fixed)')
    parser.add_argument('--ca_prior_file', type=str, default='',
                        help='CA-Fixed: 类别交互矩阵文件 (含 "interaction" (204,C) 张量); 空=关闭')
    parser.add_argument('--ca_beta', type=float, default=1.0,
                        help='CA-Fixed: 交互项强度 β (尺度自动匹配到 r 的 std; β=0 退化回 fixed)')
    ## Chapter 4: Domain Subspace Guided Invariant Classification ##
    parser.add_argument('--ch4_mode', type=str, default='full',
                        choices=['ddo', 'hardproj', 'softproj', 'headonly', 'full', 'full_e', 'full_m', 'full_m7', 'full_mc', 'full_align'],
                        help='Ch4 ablation modes (only used with --CBM_type clip_cbm_subspace)')
    parser.add_argument('--cons_weight', type=float, default=0.0,
                        help='dual-head consistency loss weight: L += w * KL(p_inv || p_orig); full_mc 默认 0.1')
    parser.add_argument('--gate_type', type=str, default='scalar',
                        choices=['scalar', 'energy', 'mlp'],
                        help='C4 suppression gate: scalar=global learnable gamma; energy=energy-conditioned gamma(x); mlp=MLP-gated gamma(x)')
    parser.add_argument('--tau', type=float, default=0.8,
                        help='energy threshold for adaptive subspace dim m(tau)')
    parser.add_argument('--run_tag', type=str, default='',
                        help='覆盖结果文件名中的方法 tag (如 tau 扫描: full_tau06); 留空则按模式自动生成')
    parser.add_argument('--lambda_inv', type=float, default=1.0,
                        help='loss weight of invariant head (aux ori head has weight 1)')
    parser.add_argument('--eta_ddo_inv', type=float, default=1.0,
                        help='DDO regularizer weight on invariant head (both heads constrained when >0)')
    parser.add_argument('--use_c3_weights', action="store_true", default=False,
                        help='combine Ch3 importance weighting into subspace model (2x2 joint experiment: C3+C4)')
    parser.add_argument('--aug_subspace_file', type=str, default='',
                        help='full_align 的视觉增强子空间缓存路径; 空=默认 cache/aug_subspace_{dataset}.pt '
                             '(历史源目录遍历采样)。采用 train_core 划分协议时应指向 precompute_aug_subspace.py '
                             '--traincore 产出的 aug_subspace_{dataset}_traincore.pt (2026-11-30 P0)')
    parser.add_argument('--traincore', action='store_true', default=False,
                        help='precompute_aug_subspace.py 专用: 只从 cache/{ds}_train_aug.pt 的 split["train_core"] '
                             '内采样构建 B_aug (输出 aug_subspace_{ds}_traincore.pt, 不覆盖历史文件); '
                             '留空=历史源目录遍历协议 (行为不变)')
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--epochs", type=int, default=100, help="epochs")

    ## Setting ##
    parser.add_argument('--class_avg_concept', action="store_true", default=False)  # CUB, RIVAL10

    ## DATA/MODEL PATH ##
    parser.add_argument('--dataset', type=str, default='CUB')  # CUB, AWA2, LADA, LADV
    parser.add_argument('--data_dir', type=str, default='./data')  # CUB, AWA2, LADA, LADV
    parser.add_argument('--CLIP_type', type=str, default='ViT-L/14') # ViT-B/32, ViT-L/14
    parser.add_argument('--CBM_type', type=str, default='clip_cbm') # clip_cbm, cliplp
    parser.add_argument('--model_save_path', type=str, default=r'logs')
    parser.add_argument('--prompt_type', type=str, default=r'origin') # origin, others
    # ---- 描述符库 (2026-11-26, 外审第九轮 P4 准备; 说明见 doc/描述符库接口.md) ----
    parser.add_argument('--descriptor_bank', type=str, default='original',
                        help="描述符库: original = prompts/prompt200new.py 的 Original-204 (默认, 与原来的硬编码导入逐条相同, "
                             "保持不变); 或一个词库文件的路径 (.json 冻结格式 / 含 source_text_prompts 与 target_text_prompts "
                             "两个列表的 .py)。词库身份 (完整文本的 sha256) 进入可靠性缓存的键, 并写进结果 json")
    parser.add_argument("--save_model", action="store_true", default=True)
    # 2026-11-25: store_true + default=True 意味着命令行无法关闭保存 —— 11-20 的
    # 1-epoch smoke 正是这样覆盖了 best_CUB.pth。补一个显式关闭开关 (默认行为不变)。
    parser.add_argument("--no_save_model", dest="save_model", action="store_false",
                        help="不写 best_<dataset>*.pth (smoke/诊断 run 应始终使用)")
    parser.add_argument("--no_legacy_ckpt", action="store_true", default=False,
                        help="不写历史 best_<dataset>*.pth 共享命名兼容路径, 只写按 run 隔离的 "
                             "checkpoints/{run_name}_*.pth (P0 隔离改造后的新协议实验用; "
                             "避免覆盖保护拦截与历史产物互相覆盖)")
    parser.add_argument("--save_head", action="store_true", default=False,
                        help="训练完整结束时只保存分类头 (W, gamma, beta, b) 到 logs/heads/{run_name}.pt, "
                             "供 Stage 0 机制诊断使用; 不触碰任何检查点 (默认关闭)")
    # ---- 2026-11-25 实验可靠性修复 (外审建议) ----
    parser.add_argument("--overwrite_run", action="store_true", default=False,
                        help="覆盖保护: 同名结果 json / 权重日志 / 检查点已存在时默认拒绝启动; "
                             "加上本开关才覆盖 (会先删除该 run 的旧结果与权重日志)")
    parser.add_argument('--target_eval', type=str, default='per_epoch',
                        choices=['per_epoch', 'final_only', 'none'],
                        help='目标域评估时机: per_epoch=每个 epoch 都评估 (历史默认); '
                             'final_only=目标域不参与训练与选模, 仅在最后一个 epoch 评估一次 (严格 final 协议; '
                             'main_cached 入口在此模式下把目标域特征缓存延迟到最终评估时才读入); '
                             'none=训练期间完全不评估目标域、不读取目标域特征缓存 (2026-11-26, P1: 源域选择规则与'
                             '选择结果锁定之后, 再用 --save_head 保存的分类头做事后评估)')
    # ---- P1: Stage 0D 独立验证 (2026-11-26, 外审第九轮; 预注册见 RESULTS.md §3v; 仅 main_cached 入口生效) ----
    parser.add_argument('--train_subset_cache', type=str, default='',
                        help='只用训练集的一个子集训练: 从该缓存读取 split["train_core"] 的样本下标 '
                             '(cache/CUB_train_aug.pt 的 4790 个样本, seed 42 分层划分); 留空=完整训练集 (行为不变)')
    parser.add_argument('--source_val_cache', type=str, default='',
                        help='训练结束后在该缓存的 split["heldout_val"] (1200 个样本) 上评估: 干净特征 + 全部扰动特征, '
                             '逐项 Acc 与 CE 写入结果 json 的 source_val (与目标域评估走同一条 forward 路径)')
    parser.add_argument('--grad_diag', action="store_true", default=False,
                        help='在固定 epoch 与固定批次上测量 CE 与本模型正则项、等权 DDO 损失对分类头的梯度范数比'
                             ' (含乘以 alpha 之后的实际范数比) 与夹角 (只读梯度, 不影响训练)')
    # ---- DDO-Subspace (2026-11-25): 训练时约束的方向集; 统一评价指标始终用原始完整方向集 ----
    parser.add_argument('--ddo_dirs', type=str, default='full',
                        choices=['full', 'mean', 'pca', 'random', 'full_sym', 'projected', 'residual', 'split',
                                 'full_bf', 'split_bf'],
                        help='full=原始全部类别条件方向(默认); mean=204 个描述符类平均方向; '
                             'pca=主方向(±成对); random=零均值超平面内的同维随机正交标架(±成对); '
                             'full_sym=完整方向集+其相反数 (只改符号分布的对照臂); '
                             'projected/residual=原始方向(经 LN0)在主子空间内的投影/其余量 (不重新归一化); '
                             'split=两个分量分别计算损失后求和 (偏置各计一次); '
                             'full_bf=完整 LN0 方向、无偏置; split_bf=split 的无偏置版本 (与 full_bf 配对, '
                             '去掉"截距重复处理"的混杂)。均仅 weight_mode=none 下可用')
    parser.add_argument('--ddo_pca_src', type=str, default='ln0',
                        choices=['ln0', 'concept', 'mean'],
                        help='pca 的分解对象: ln0=LN0(D E^T) (分类头实际约束输入); concept=D E^T; '
                             'mean=归一化类平均方向 (与第四章同一子空间 B, 经 E 映射)')
    parser.add_argument('--ddo_k', type=int, default=32, help='DDO-Subspace: pca / random 的维数 k')
    parser.add_argument('--ddo_dirs_seed', type=int, default=0,
                        help='DDO-Subspace: 随机标架的种子 (与训练 seed 相互独立; 同一标架的不同剂量实验之间保持不变)')
    parser.add_argument('--ddo_norm', type=str, default='l1', choices=['l1', 'l2', 'l2c'],
                        help='DDO 正则的范数: l1 = mean|h| (默认, 与历史逐位一致); '
                             'l2 = mean(h^2) (第十三轮 Stage 1B 的 L1/L2 消融, 预注册见 RESULTS §3ao)')
    parser.add_argument('--ddo_l2_closed', action='store_true', default=False,
                        help='DDO-L2 的二阶矩闭式实现 (外审第十五轮 P1): 不逐方向计算分类响应, 用预计算的'
                             '语言方向二阶矩 G 与均值 μ 直接算 (1/C)[tr(AGAᵀ)+2cᵀAμ+‖c‖²] (含偏置) 或'
                             'tr(AGAᵀ)/C (Bias-Free, 精确等价)。数学等价性见 §3ar; 默认关闭=逐方向显式路径')
    parser.add_argument("--model_selection", type=str, default='final',
                        choices=['final', 'target'],
                        help='F1 选模协议: final=固定epoch/严格DG(默认); target=按target_acc选best(历史对照)')
    # ---- LD-DRO / ISDA / PGD 训练臂 (2026-11-26, 外审第十轮批准; 预注册 RESULTS §3z; 仅 clip_cbm + 等权下定义) ----
    parser.add_argument('--ld_mode', type=str, default='none', choices=['none', 'ld', 'isda', 'pgd'],
                        help='训练损失的鲁棒项: none=原始 DDO 正则 (默认, 行为不变); ld=LD-DRO 闭式上界 '
                             '(logits + eps*r_yk); isda=ISDA Jensen 上界 (logits + (lam/2)*r_yk^2); '
                             'pgd=两段式训练损失 (ld_dro.pgd_train_loss: detach 搜索 + 固定扰动重算)。LD 臂下训练'
                             '损失就是该鲁棒 CE (eps=0/lam=0 严格退化回 CE), 不叠加原始 DDO 正则 (入口要求 alpha=0/'
                             'weight_mode=none/ddo_dirs=full/beta=0); 评估始终用干净 logits')
    parser.add_argument('--ld_eps', type=float, default=0.0,
                        help='LD / PGD 臂的扰动半径 eps (椭球 {L q : ||q||_2 <= eps}, 生成元 L 由 --ld_ell 决定; '
                             '取值来自 stage1c_calibration_traincore.py 的统一批次标定, 冻结于 RESULTS §3z)')
    parser.add_argument('--ld_lam', type=float, default=0.0,
                        help='ISDA 臂的高斯扰动强度 lam (Jensen 上界的平方惩罚系数; 与 eps 不同量纲, 不取同值)')
    parser.add_argument('--ld_eta', type=float, default=0.5,
                        help='hybrid 椭球的语言分量权重 β (Σ = β·Σ_lang + (1−β)·Σ_vis, 两矩阵各自迹归一化后混合); '
                             '默认 0.5 与历史 hybrid 实验一致')
    parser.add_argument('--train_mixup', action='store_true',
                        help='概念特征 Mixup 基线 (Ch3-Supplement A 臂): 训练时在分类头输入的概念向量上'
                             '做批次内配对混合, 损失为对两个原标签的加权 CE; 仅训练时开启')
    parser.add_argument('--mixup_alpha', type=float, default=0.2,
                        help='Mixup 的 Beta 分布参数 α (t ~ Beta(α, α), 逐 batch 采样一个 t)')
    parser.add_argument('--aug_cache_path', type=str, default='',
                        help='配对视图训练的自定义增强缓存 (默认空 = cache/{ds}_train_aug.pt 的 7 光度视图); '
                             'Ch3-Supplement RandConv 臂指向 *_train_aug_randconv.pt')
    parser.add_argument('--ld_ell', type=str, default='lang_full',
                        choices=['lang_full', 'lang32', 'rand_full', 'rand32', 'identity', 'vis_full', 'hybrid',
                                 'hybrid_rand', 'lang_rank'],
                        help='椭球 (language_ellipsoid.build_ellipsoids, 迹归一化, 限制在零均值超平面): '
                             'lang_full=G 的前 K-1 个特征对; lang32=截断 r=32; rand_full/rand32=同谱随机正交基 '
                             '(种子候选 s/+10/+20/+30, 与 Stage 1C 半径诊断同一规则, 实际使用的种子与生成元 sha256 '
                             '写进结果 json); identity=H/(K-1); vis_full=训练子集缓存特征的类内协方差 '
                             '(VisCov-ISDA 对照, 只在 main_cached.py 下可用); hybrid=η·Σ_lang+(1−η)·Σ_vis '
                             '混合椭球 (η=0.5, 2026-12-03); hybrid_rand=η·Σ_rand+(1−η)·Σ_vis '
                             '(混合椭球的随机语言对照: 语言分量换成同谱随机正交基, 2026-12-03)')
    parser.add_argument('--pgd_steps', type=int, default=5, help='PGD 臂训练搜索的步数 (ld_dro.pgd_train_loss)')
    parser.add_argument('--pgd_restarts', type=int, default=1, help='PGD 臂训练搜索的额外随机重启次数')
    parser.add_argument('--pgd_seed', type=int, default=0, help='PGD 臂训练搜索的种子 (固定, 逐 batch 可复现)')
    parser.add_argument('--isda_warmup_epochs', type=int, default=0,
                        help='ISDA 的线性 warmup 时长 (epoch 数): 前 W 个 epoch 的有效 λ = λ × (epoch+1)/W, '
                             '之后恒为 λ。0=关闭 (默认, 行为不变; 外审第十一轮 P3 批准的独立消融用)')
    parser.add_argument('--ld_calib', type=str, default='',
                        help='标定 JSON 路径 (stage1c_calibration_traincore.py 的输出); 只做来源记录 (其 sha256 '
                             '写进结果 json 的 ld_config), 不参与任何计算')
    args = parser.parse_args()

    return args