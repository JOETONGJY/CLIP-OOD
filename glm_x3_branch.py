# -*- coding: utf-8 -*-
"""GLM X3 Session C · 双路分支互补性机制验证 (只读; CUDA 禁用; 五种子 I7ddo 检查点)。

外审任务 (doc/GPT/第四章_X3双路概念判别头与GLM任务.md §5 Session C):
  - CUB/PACS/OfficeHome 源域留出集, 五种子 I7ddo 检查点;
  - 按 model/reference_head.py 拟合固定 X3 (ReferenceHead.fit, control='paired',
    只用 train_core);
  - 统计 原始角度路 / 适配判别路 各自单独答对、共同答对、同时答错的样本比例,
    以及融合对分歧样本的挽回率 (按融合采信哪一路细分);
  - 分别报告 clean 与 7 种增强; 记录 CPU 文本编码与历史 GPU 的精度差异。
不调权重; 不读目标标签做选参; 输出 GLM_X3_分支互补性.md + 独立 JSON。
运行: set CUDA_VISIBLE_DEVICES=-1 && D:/anaconda3/envs/trl4060/python.exe -I glm_x3_branch.py
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"          # 先于 torch/clip 导入

import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, os.getcwd())

import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

import clip  # noqa: E402

from model.adapter import ProtectedLowRankAdapter  # noqa: E402
from model.reference_head import ReferenceHead  # noqa: E402
from model.concept_metric import unit_scores  # noqa: E402
from probe_concept_metric import CONCEPTS  # noqa: E402

DEVICE = "cpu"
DATASETS = ["CUB", "PACS", "OfficeHome"]
SEEDS = [1, 2, 3, 4, 5]
OUT_MD = Path("doc/GPT/GLM_X3_分支互补性.md")
OUT_JSON = Path("experiment_results/glm_x3_branch.json")


def load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


def concept_names(ds):
    path = Path("data") / CONCEPTS[ds]
    encoding = "cp936" if ds == "AWA2" else "utf8"
    return list(dict.fromkeys(s.rstrip() for s in
                              path.read_text(encoding=encoding).splitlines() if s.strip()))


@torch.no_grad()
def main():
    model, _ = clip.load("ViT-L/14", device=DEVICE)
    out = {"device": "cpu (CUDA_VISIBLE_DEVICES=-1)",
           "note": "CLIP 文本编码 CPU 重算, 与历史 GPU 编码存在 float 舍入差异; "
                   "只读 train_core(拟合) + heldout_val(评估); 目标域未触碰; "
                   "不调权重; 分类器不重拟合; 检查点 = 五种子 I7ddo r2 final; "
                   "Adapter 恢复后固定; X3 拟合只用 train_core",
           "datasets": {}}

    for ds in DATASETS:
        names = concept_names(ds)
        with torch.no_grad():
            E = F.normalize(model.encode_text(
                clip.tokenize(names).to(DEVICE)).float())
        data = load(f"cache/{ds}_train_aug.pt")
        tc = torch.as_tensor(data["split"]["train_core"], dtype=torch.long)
        hv = torch.as_tensor(data["split"]["heldout_val"], dtype=torch.long)
        labels = data["labels"].long()
        y_hv = labels[hv]

        clean_all = F.normalize(data["clean_feats"].float(), dim=-1)
        aug_all = {k: F.normalize(v.float(), dim=-1)
                   for k, v in data["aug_feats"].items()}
        view_names = ["clean"] + sorted(aug_all.keys())

        def raw_concepts(f):
            return (E @ f.T).T                         # 原始路概念 (无 Adapter)

        def ada_concepts(f, ad):
            z = ad(f)[0].float()                       # forward 返回 (z~, r) 二元组
            return (E @ z.T).T                         # 适配路概念

        ds_seeds = {}
        for seed in SEEDS:
            sd = load(f"checkpoints/{ds}_I7ddo_r2_seed{seed}_final.pth")
            ad = ProtectedLowRankAdapter(E.size(1))
            ad.load_state_dict({k[len("adapter."):]: v for k, v in sd.items()
                                if k.startswith("adapter.")})
            ad = ad.eval().to(DEVICE)

            raw_tr = [raw_concepts(clean_all[tc])]
            ada_tr = [ada_concepts(clean_all[tc], ad)]
            for k in sorted(aug_all.keys()):
                raw_tr.append(raw_concepts(aug_all[k][tc]))
                ada_tr.append(ada_concepts(aug_all[k][tc], ad))
            y_tr = labels[tc]
            joint = ReferenceHead.fit(raw_tr, ada_tr, y_tr, control="paired")

            def eval_view(f):
                r = raw_concepts(f[hv])
                a = ada_concepts(f[hv], ad)
                ang = unit_scores(joint.angular(
                    F.normalize(r - joint.center, dim=-1)))
                disc = unit_scores(joint.discriminant(a))
                fuse = joint(r, a)
                ang_p = ang.argmax(1)
                disc_p = disc.argmax(1)
                fus_p = fuse.argmax(1)
                ang_c = ang_p == y_hv
                disc_c = disc_p == y_hv
                fus_c = fus_p == y_hv
                disagree = ang_p != disc_p
                n = len(y_hv)
                res = {
                    "ang_acc": 100 * ang_c.sum().item() / n,
                    "disc_acc": 100 * disc_c.sum().item() / n,
                    "fuse_acc": 100 * fus_c.sum().item() / n,
                    "frac_both_correct": float((ang_c & disc_c).float().mean()),
                    "frac_ang_only": float((ang_c & ~disc_c).float().mean()),
                    "frac_disc_only": float((~ang_c & disc_c).float().mean()),
                    "frac_both_wrong": float((~ang_c & ~disc_c).float().mean()),
                    "frac_disagree": float(disagree.float().mean()),
                }
                # 分歧样本的融合挽回细分 (外审要求"各类分歧样本的挽回率")
                nd = int(disagree.sum())
                if nd:
                    dis_fus_c = fus_c[disagree]
                    res["rescue_all"] = float(dis_fus_c.float().mean())  # 融合答对率
                    m_ang_right = disagree & ang_c & ~disc_c    # 只有角度路对
                    m_disc_right = disagree & ~ang_c & disc_c   # 只有判别路对
                    m_both_wrong = disagree & ~ang_c & ~disc_c  # 两路全错
                    for tag, msk in [("ang_right_only", m_ang_right),
                                     ("disc_right_only", m_disc_right),
                                     ("both_wrong", m_both_wrong)]:
                        k = int(msk.sum())
                        res[f"rescue_{tag}_n"] = k
                        res[f"rescue_{tag}_rate"] = (
                            float(fus_c[msk].float().mean()) if k else None)
                    res["fusion_follows_angular"] = float(
                        (fus_p[disagree] == ang_p[disagree]).float().mean())
                    res["fusion_follows_disc"] = float(
                        (fus_p[disagree] == disc_p[disagree]).float().mean())
                else:
                    res["rescue_all"] = None
                    for tag in ("ang_right_only", "disc_right_only", "both_wrong"):
                        res[f"rescue_{tag}_n"] = None
                        res[f"rescue_{tag}_rate"] = None
                    res["fusion_follows_angular"] = None
                    res["fusion_follows_disc"] = None
                if not bool(torch.isfinite(ang).all() and torch.isfinite(disc).all()
                            and torch.isfinite(fuse).all()):
                    raise ValueError("non-finite branch scores")
                return res

            seed_out = {"views": {}}
            for vn, f in [("clean", clean_all)] + sorted(aug_all.items()):
                seed_out["views"][vn] = eval_view(f)
            ds_seeds[seed] = seed_out
            c0 = seed_out["views"]["clean"]
            print(f"[branch] {ds} seed{seed}: ang={c0['ang_acc']:.2f} "
                  f"disc={c0['disc_acc']:.2f} fuse={c0['fuse_acc']:.2f} "
                  f"disagree={c0['frac_disagree']:.3f}", flush=True)

        # 跨 seed 聚合
        agg = {}
        for vn in view_names:
            agg[vn] = {}
            key_union = []
            for s in SEEDS:
                for key in ds_seeds[s]["views"][vn]:
                    if key not in key_union:
                        key_union.append(key)
            for key in key_union:
                vals = [ds_seeds[s]["views"][vn].get(key) for s in SEEDS
                        if ds_seeds[s]["views"][vn].get(key) is not None]
                if vals:
                    agg[vn][key] = {
                        "mean": float(statistics.mean(vals)),
                        "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
                        "n_seeds": len(vals)}
        out["datasets"][ds] = {"K": int(E.shape[0]), "n_heldout": int(len(hv)),
                               "agg": agg, "per_seed": ds_seeds}
        print(f"[branch] {ds} 聚合完成", flush=True)

    del model
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written {OUT_JSON}")


if __name__ == "__main__":
    main()
