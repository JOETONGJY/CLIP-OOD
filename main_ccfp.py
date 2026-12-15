"""§2x CCFP V1 正式训练入口 (外审公式冻结版; 薄封装, 机制复用 main_cached)。

preflight 硬校验: headonly 双头基座 / weight_mode=none / target_eval=none /
r2 协议 (train_subset_cache + lambda_aug_ce>0) / ccfp_type 必填 / 不与知识模块混用。
辅助损失 (0.5*L_suff + L_pur) 经 model 属性进训练循环 (main.py 已接线);
checkpoint 经 _save_run_checkpoint 全量保存 (theta + 先验 buffer + 双头 + Adapter);
目标域事后评估走 eval_srda_plus_targets.py (完整重建)。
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
    if getattr(args, "ccfp_type", "none") == "none":
        raise ValueError("main_ccfp.py 需 --ccfp_type (insure_soft/global/classcond)")
    if getattr(args, "knowledge_type", "none") != "none":
        raise ValueError("CCFP 臂不与知识模块混用")
    if args.CBM_type != "clip_cbm_subspace" or getattr(args, "ch4_mode", "") != "headonly":
        raise ValueError("CCFP 需 CBM_type=clip_cbm_subspace + ch4_mode=headonly")
    if getattr(args, "weight_mode", "none") not in (None, "none") or \
            getattr(args, "use_c3_weights", False):
        raise ValueError("CCFP 仅支持 weight_mode='none'")
    if getattr(args, "cal_rank", 0) > 0:
        raise ValueError("CCFP 不支持 P4 概念校准")
    if getattr(args, "target_eval", "none") != "none":
        raise ValueError("CCFP 协议 target_eval=none (事后评估走 eval_srda_plus_targets.py)")
    if getattr(args, "lambda_aug_ce", 0.0) <= 0:
        raise ValueError("r2 协议要求 --lambda_aug_ce > 0 (首轮固定 0.5)")
    if not getattr(args, "train_subset_cache", ""):
        raise ValueError("r2 协议要求 --train_subset_cache")


def main():
    from args import get_args
    args = get_args()
    preflight(args)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[ccfp-entry] type={args.ccfp_type} "
          f"lambda_suff={getattr(args, 'ccfp_lambda_suff', 0.5)} "
          f"lambda_pur={getattr(args, 'ccfp_lambda_pur', 1.0)} "
          f"alpha={getattr(args, 'ccfp_alpha', 0.01)} "
          f"shrink={getattr(args, 'ccfp_shrink', 64)} "
          f"target_eval={args.target_eval}", flush=True)
    from main_cached import CachedTrainingSession
    session = CachedTrainingSession(args)
    session.run()


if __name__ == "__main__":
    main()
