"""§2v 知识利用臂正式训练入口 (外审 P0-F; 薄封装, 机制全部复用 main_cached)。

职责:
  1. 知识臂 preflight 硬校验 (CBM_type/ch4_mode/公共训练条件/target_eval), 错误配置启动即失败;
  2. 复用 CachedTrainingSession: 换型 clip_cbm_knowledge + knowledge_setup + train_core
     知识库构建 (model/knowledge_bank, 审计 json 入 cache/);
  3. 完整 checkpoint 经 _save_run_checkpoint state_dict 保存 (知识模块/知识库 buffer/
     Free Adapter/双头/概念字典全量); 目标域事后评估用 eval_srda_plus_targets.py
     (完整模型重建, save_head 仅存原始头, 对知识臂不可用 —— 外审明确警告)。

用法 (与 r2 协议一致, epochs/target_eval 由协议定):
  python main_knowledge.py --dataset CUB --batch_size 128 --epochs 100 --alpha 1 --beta 0 \
      --tau 0.8 --protect_k 0 --train_subset_cache cache/CUB_train_aug.pt \
      --source_val_cache cache/CUB_train_aug.pt --target_eval none --lambda_aug_ce 0.5 \
      --no_legacy_ckpt --save_head --CLIP_type ViT-L/14 \
      --CBM_type clip_cbm_subspace --ch4_mode headonly --knowledge_type cdg \
      --seed 1 --run_tag Kcdg_aug
"""
import sys

sys.path.insert(0, ".")
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import random  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402


def preflight(args):
    """知识臂启动前硬校验 (外审 P0-E/F: 公共训练条件 + 严格 DG 协议)。"""
    if getattr(args, "knowledge_type", "none") == "none":
        raise ValueError("main_knowledge.py 需 --knowledge_type (identity/cdg/mpg/vtj/capacity)")
    if args.CBM_type != "clip_cbm_subspace" or getattr(args, "ch4_mode", "") != "headonly":
        raise ValueError("知识臂需 CBM_type=clip_cbm_subspace + ch4_mode=headonly")
    if getattr(args, "weight_mode", "none") not in (None, "none") or \
            getattr(args, "use_c3_weights", False):
        raise ValueError("知识臂仅支持 weight_mode='none' (公共训练条件)")
    if getattr(args, "cal_rank", 0) > 0:
        raise ValueError("知识臂不支持 P4 概念校准 (--cal_rank 须为 0)")
    if getattr(args, "target_eval", "none") != "none":
        raise ValueError("知识臂协议 target_eval=none (目标域事后评估走 eval_srda_plus_targets.py)")
    if getattr(args, "lambda_aug_ce", 0.0) <= 0:
        raise ValueError("公共训练条件要求 CE^aug (lambda_aug_ce=0.5)")
    if not getattr(args, "train_subset_cache", ""):
        raise ValueError("r2 协议要求 --train_subset_cache (train_core 划分文件)")


def main():
    from args import get_args
    args = get_args()
    preflight(args)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[knowledge-entry] type={args.knowledge_type} K={getattr(args, 'knowledge_k', 4)} "
          f"r={getattr(args, 'knowledge_rank', 8)} bank_seed="
          f"{getattr(args, 'knowledge_bank_seed', 42)} target_eval={args.target_eval}", flush=True)
    if getattr(args, "save_head", False):
        print("[knowledge-entry] 警告: --save_head 产物仅含 ori 辅助头 (logs/heads/*.pt), "
              "与被评估的 inv 头不符; 目标域评价必须走 eval_srda_plus_targets.py 完整重建 "
              "(该头文件仅为与 r2 协议命令行对齐而保留)", flush=True)
    from main_cached import CachedTrainingSession
    session = CachedTrainingSession(args)
    session.run()


if __name__ == "__main__":
    main()
