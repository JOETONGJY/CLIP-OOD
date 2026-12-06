"""§2r I7 保存/加载分歧定位 (debug 用, 可删): 在 checkpoint 落盘瞬间同时评估 live 与重载模型。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

sys.argv = [sys.argv[0], "--dataset", "CUB", "--CBM_type", "clip_cbm", "--weight_mode", "none",
            "--adapter", "free", "--seed", "1", "--batch_size", "128", "--epochs", "10",
            "--alpha", "1", "--beta", "0", "--train_subset_cache", "cache/CUB_train_aug.pt",
            "--source_val_cache", "cache/CUB_train_aug.pt", "--target_eval", "none",
            "--lambda_aug_ce", "0.5", "--no_legacy_ckpt", "--save_head", "--run_tag", "dbgSL",
            "--CLIP_type", "F:/CLIP-OOD/clip_weights/ViT-L-14.pt"]

import torch  # noqa: E402
from main_cached import CachedTrainingSession  # noqa: E402
from main import logger  # noqa: E402


class DbgSession(CachedTrainingSession):
    _dbg_batch = None

    def _save_run_checkpoint(self, tag):
        path = super()._save_run_checkpoint(tag)
        sd = torch.load(path, map_location="cpu", weights_only=False)
        m = self.model
        m.eval()
        fb, yb = self._dbg_batch
        fbn = fb / fb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        with torch.no_grad():
            live = m(fbn)
            live_acc = float((live[1].argmax(1) == yb).float().mean() * 100)
            # 重载到全新实例 (与 eval_srda_plus_targets.wire_model 同路径)
            from eval_srda_plus_targets import wire_model
            fake_meta = {"run_config": vars(self.args), "checkpoints": {"final": path},
                         "dataset": self.args.dataset}
            from eval_srda_plus_semantic import build_ds_assets
            assets = build_ds_assets(torch.device(self.args.device))
            m2, h2, d2 = wire_model(fake_meta, assets, torch.device(self.args.device))
            m2.eval()
            fbn2 = fbn.to(next(m2.parameters()).device)
            yb2 = yb.to(fbn2.device)
            with torch.no_grad():
                re = m2(fbn2)
            re_acc = float((re[1].argmax(1) == yb2).float().mean() * 100)
            sd2 = m2.state_dict()
            diffs = []
            for k in sd:
                if k in sd2 and sd[k].shape == sd2[k].shape:
                    dmax = float((sd[k].float().cpu() - sd2[k].float().cpu()).abs().max())
                    if dmax > 1e-6:
                        diffs.append((k, round(dmax, 5)))
                elif k not in sd2:
                    diffs.append((k, "MISSING-in-rewire"))
            # live vs 文件全量比对 (含不在 sd 中的张量, 如 concept_embeddings)
            live_sd = m.state_dict()
            live_diffs = []
            for k in live_sd:
                if k not in sd:
                    live_diffs.append((k, "not-in-file"))
                elif live_sd[k].shape == sd[k].shape:
                    dmax = float((live_sd[k].float().cpu() - sd[k].float().cpu()).abs().max())
                    if dmax > 1e-6:
                        live_diffs.append((k, round(dmax, 5)))
            # logits 分歧定位: 同一批 fbn, live 与 rewire 逐层输出对比
            with torch.no_grad():
                z1 = fbn2.float()
                la = m.adapter(z1)[0] if getattr(m, "adapter", None) is not None else z1
                lb = m2.adapter(z1)[0]
                ad_diff = float((la - lb).abs().max())
                ca = (la @ m.concept_embeddings.T)
                cb = (lb @ m2.concept_embeddings.T)
                e_diff = float((m.concept_embeddings - m2.concept_embeddings).abs().max())
                logits_diff = float((m.classifier(ca) - m2.classifier(cb)).abs().max())
        with torch.no_grad():
            re_full = m2(fbn2)
        logger.info(f"[DBG {tag}] live_acc={live_acc:.2f} rewire_acc={re_acc:.2f} "
                    f"cls_absmax={float(sd['classifier.2.weight'].abs().max()):.4f} "
                    f"up_absmax={float(sd['adapter.up.weight'].abs().max()):.4f} "
                    f"差异张量={diffs[:6]} live_vs_文件差异={live_diffs[:8]} "
                    f"adapter_out_diff={ad_diff:.5f} E_diff={e_diff:.5f} logits_diff={logits_diff:.5f}")
        with torch.no_grad():
            re_full = m2(fbn2)
            lo_live = live[1]
            lo_re = re_full[1]
            lg_diff = float((lo_live - lo_re).abs().max())
            acc_from_live_logits = float((lo_live.argmax(1) == yb).float().mean() * 100)
            acc_from_re_logits = float((lo_re.argmax(1) == yb2).float().mean() * 100)
            yb_diff = float((yb.to(lo_live.device) - yb2.to(lo_live.device)).abs().max())
            inp_diff = float((fbn.float().cpu() - fbn2.float().cpu()).abs().max())
        logger.info(f"[DBG2 {tag}] max|live_lo−re_lo|={lg_diff:.5f} "
                    f"acc(live_lo,yb)={acc_from_live_logits:.2f} "
                    f"acc(re_lo,yb2)={acc_from_re_logits:.2f} "
                    f"yb_diff={yb_diff:.3f} input_diff={inp_diff:.5f}")
        logger.info(f"[DBG {tag}] live_acc={live_acc:.2f} rewire_acc={re_acc:.2f} "
                    f"cls_absmax={float(sd['classifier.2.weight'].abs().max()):.4f} "
                    f"up_absmax={float(sd['adapter.up.weight'].abs().max()):.4f} "
                    f"差异张量={diffs[:6]}")
        m.train()
        return path


if __name__ == "__main__":
    args_ns = __import__("args").get_args()
    import random  # noqa: E402
    import numpy as np  # noqa: E402
    torch.manual_seed(args_ns.seed)
    random.seed(args_ns.seed)
    np.random.seed(args_ns.seed)
    session = DbgSession(args_ns)
    session._init_components()
    # 固定探针 batch (train_core 前两批)
    it = iter(session.train_loader)
    b = next(it)
    dev = session.args.device
    session._dbg_batch = (b[0].to(dev), b[1].to(dev))
    session.run()
