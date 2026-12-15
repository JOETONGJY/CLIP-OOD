"""§2o 事后目标域评估 (target_eval=none 协议的配套; 外审 cfcf21a 要求 6/7)。

对 §2o 第一阶段 I0-I4 的结果 json + 完整 checkpoint 重建模型并评估目标域:
  - 学习态全部来自 checkpoint (gamma/delta_B/domain_basis/aug_basis/cls_basis/双头/adapter,
    load 后 assert 无意外键 —— 外审: 不能默认旧评估脚本能重建第四章完整模型);
  - 冻结张量文本侧同源重建: concept E (concept2id→encode_text 归一化)、
    diffs (get_dataset_classes 文本侧)、domain_concept_projection = diffs@Eᵀ (仅正则用);
  - 前向与训练完全一致 (clip_cbm / clip_cbm_srda_plus), I0 取单头 logits, I1-I4 取不变头;
  - 同脚本输出 R_joint (§2o 源域选参规则) 汇总, 供第二阶段 Adapter 结构锁定。

用法: python eval_srda_plus_targets.py [--pattern "{CUB,PACS}_I*_aug_seed*.json"]
输出: logs/results/srdaP_phase1_target_eval.json
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

CLIP = os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt"))
MISSING_OK = {"concept_embeddings", "diffs", "domain_concept_projection"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wire_model(meta, ds_assets, device):
    """由结果 json + checkpoint 重建完整模型 (学习态来自 sd, 冻结张量同源重算)。"""
    from main_spda import clip_cbm_srda_plus
    from model.cbm_models import clip_cbm
    rc = meta["run_config"]
    sd = torch.load(meta["checkpoints"]["final"].replace("\\", "/"),
                    map_location="cpu", weights_only=False)
    E, diffs = ds_assets["E"], ds_assets["diffs"]
    K, n_cls = E.size(0), sd["classifier.2.weight"].size(0)

    kt = rc.get("knowledge_type", "none")
    if kt not in (None, "", "none"):                           # §2v 知识利用臂 (headonly 双头)
        from model.knowledge_cbm import clip_cbm_knowledge
        from model.knowledge_modules import build_knowledge_module
        from model.knowledge_bank import build_knowledge_bank
        from model.adapter import ProtectedLowRankAdapter
        m = clip_cbm_knowledge.__new__(clip_cbm_knowledge)
        nn.Module.__init__(m)
        m.device = device
        m.ch4_mode = "headonly"
        m.weight_mode = "none"
        m.c3_weight_mode = "none"
        m.reliability_prior = None
        m.domain_residual = None
        m.fixed_weights = None
        m.p4_grad_mode = "shared"
        m.eta_ddo_inv = 1.0
        m.ddo_proj_suppressed = False
        m.cal_rank = 0
        m.gate_type = "scalar"
        m.fixed_gamma = torch.tensor(0.0)
        m.classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
        m.inv_classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
        # 知识库同源重建 (与训练同一 builder/种子); 与 checkpoint buffer 逐键对账
        name = meta["dataset"]
        subset = rc.get("train_subset_cache", "")
        kwd, _audit, _ = build_knowledge_bank(   # write_audit=False: 不重写训练期审计 json
            kt, train_cache=os.path.join("cache", f"{name}_train.pt"),
            subset_path=subset if subset and os.path.exists(subset) else "",
            dataset=name, knowledge_k=rc.get("knowledge_k", 4),
            knowledge_rank=rc.get("knowledge_rank", 8),
            bank_seed=rc.get("knowledge_bank_seed", 42),
            class_names=ds_assets.get("vtj_class_names") if kt == "vtj" else None,
            text_embeddings=ds_assets.get("t_class_text") if kt == "vtj" else None,
            text_class_ids=ds_assets.get("vtj_class_ids") if kt == "vtj" else None,
            write_audit=False)
        m.knowledge = build_knowledge_module(kt, dim=int(E.size(1)), **kwd)
        for bname, bv in m.knowledge.named_buffers():          # 同源性审计: 重建 vs checkpoint
            key = f"knowledge.{bname}"
            assert key in sd, f"[wire] 缺知识库 buffer: {key}"
            sd_v, bv_v = sd[key].detach().float().cpu(), bv.detach().float().cpu()
            if bname == "t_c":
                # vtj 文本嵌入: 训练侧 CUDA 编码 vs 重建 CPU 编码, fp32 跨设备核噪声
                # 实测 max ~5.3e-4; 对账目标是防 prompt 错序/错类 (~1.0 量级), 放宽至 1e-3
                diff = float((sd_v - bv_v).abs().max())
                print(f"[wire] {key} 跨设备对账: max_abs_diff={diff:.2e} (容差 atol=1e-3)")
                assert diff < 1e-3, \
                    f"[wire] {key} 跨设备差异超容差: {diff:.2e} (prompt/类别顺序或编码源不一致?)"
            else:
                assert torch.allclose(sd_v, bv_v, rtol=1e-4, atol=1e-6), \
                    f"[wire] 知识库 buffer 同源性破坏: {key} (缓存/种子与训练不一致?)"
        m.adapter = ProtectedLowRankAdapter(int(E.size(1)), rank=rc.get("adapter_rank", 32),
                                            variant="free", seed=0)
        head = "inv_classifier"
        dual = True
    elif rc.get("ccfp_type", "none") in ("insure_soft", "global", "classcond"):
        # §2x CCFP V1: headonly 双头 + 软 Mask 净化 + Free Adapter 完整重建
        from model.ccfp import clip_cbm_ccfp, CCFPModule
        from model.adapter import ProtectedLowRankAdapter
        m = clip_cbm_ccfp.__new__(clip_cbm_ccfp)
        nn.Module.__init__(m)
        m.device = device
        m.ch4_mode = "headonly"
        m.weight_mode = "none"
        m.c3_weight_mode = "none"
        m.reliability_prior = None
        m.domain_residual = None
        m.fixed_weights = None
        m.p4_grad_mode = "shared"
        m.eta_ddo_inv = 1.0
        m.ddo_proj_suppressed = False
        m.cal_rank = 0
        m.gate_type = "scalar"
        m.fixed_gamma = torch.tensor(0.0)
        m.gamma_logit = None
        m.domain_basis = None
        m.subspace_dim = 0
        m.ccfp_type = ct = rc.get("ccfp_type")
        m.classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
        m.inv_classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
        m.ccfp = CCFPModule(int(E.size(1)))
        # 先验 buffer 注册口径与训练侧一致 (insure_soft 也注册 b_global=eye)
        bg_sd = sd.get("ccfp_b_global")
        m.register_buffer("ccfp_b_global",
                          bg_sd.clone() if bg_sd is not None
                          else torch.zeros(int(E.size(1))))
        if "ccfp_b_class" in sd:
            m.register_buffer("ccfp_b_class", sd["ccfp_b_class"].clone())
        m.ccfp_lambda_suff = float(rc.get("ccfp_lambda_suff", 0.5))
        m.ccfp_lambda_pur = float(rc.get("ccfp_lambda_pur", 1.0))
        m.adapter = ProtectedLowRankAdapter(int(E.size(1)),
                                            rank=rc.get("adapter_rank", 32),
                                            variant="free", seed=0)
        head = "inv_classifier"
        dual = True
    elif rc.get("ch4_mode") == "headonly" and kt in (None, "", "none") \
            and rc.get("adapter", "none") == "none":
        # §2w HNF (headonly-no-Free): 纯 headonly 双头基座 —— 无知识无 Adapter,
        # 用原始 clip_cbm_subspace 双头结构重建, 不得借用 SRDA/SPDA 投影前向
        # (headonly 无 domain_basis/delta_B, spda forward 依赖这些状态)
        from model.cbm_models import clip_cbm_subspace
        m = clip_cbm_subspace.__new__(clip_cbm_subspace)
        nn.Module.__init__(m)
        m.device = device
        m.ch4_mode = "headonly"
        m.weight_mode = "none"
        m.c3_weight_mode = "none"
        m.reliability_prior = None
        m.domain_residual = None
        m.fixed_weights = None
        m.p4_grad_mode = "shared"
        m.eta_ddo_inv = 1.0
        m.ddo_proj_suppressed = False
        m.cal_rank = 0
        m.gate_type = "scalar"
        m.fixed_gamma = torch.tensor(0.0)
        m.gamma_logit = None
        m.domain_basis = None                       # suppress() 依赖: None ⇒ 恒等
        m.subspace_dim = 0
        m.classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
        m.inv_classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
        head = "inv_classifier"
        dual = True
    elif rc.get("CBM_type") == "clip_cbm":                     # I0: 单头 DDO
        m = clip_cbm.__new__(clip_cbm)
        nn.Module.__init__(m)
        m.device = device
        m.weight_mode = "none"
        m.reliability_prior = None
        m.classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
        head = "classifier"
        dual = False
        av = rc.get("adapter", "none")                         # §2r I7: clip_cbm + Free Adapter
        if av and av != "none":
            # 与训练同路径: __class__ 换型到带 Adapter 的 forward (基类 clip_cbm.forward 不调用 adapter,
            # 只挂 .adapter 会导致评估时 Adapter 被静默跳过 —— §2r 首评 10.45 假象的根因)
            from main_cached import clip_cbm_ddo_adapter
            m.__class__ = clip_cbm_ddo_adapter
            from model.adapter import ProtectedLowRankAdapter
            ad = ProtectedLowRankAdapter(768, rank=rc.get("adapter_rank", 32), variant=av,
                                         seed=0)
            m.adapter = ad
    else:                                                      # I1-I4: 双头 subspace/spda_plus
        m = clip_cbm_srda_plus.__new__(clip_cbm_srda_plus)
        nn.Module.__init__(m)
        m.device = device
        m.weight_mode = "none"
        m.c3_weight_mode = "none"                            # subspace.get_domain_weights 读取
        m.reliability_prior = None
        m.p4_grad_mode = "shared"
        m.eta_ddo_inv = 1.0
        m.ddo_proj_suppressed = False
        m.cal_rank = int(rc.get("cal_rank", 0))              # I5/I6: P4 校准 (cal_U/cal_V 来自 sd)
        if m.cal_rank > 0 and "cal_U" in sd:
            m.register_buffer("cal_U", sd["cal_U"].clone())
            m.register_buffer("cal_V", sd["cal_V"].clone())
        m.gate_type = "scalar"
        m.fixed_gamma = torch.tensor(0.0)
        m.classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
        m.inv_classifier = nn.Sequential(nn.Flatten(), nn.LayerNorm(K), nn.Linear(K, n_cls))
        head = "inv_classifier"
        dual = True
        av = rc.get("adapter", "none")
        if av and av != "none":
            from model.adapter import ProtectedLowRankAdapter
            ad = ProtectedLowRankAdapter(768, rank=rc.get("adapter_rank", 32), variant=av,
                                         seed=rc.get("adapter_seed", 0),
                                         detach_basis=not rc.get("adapter_no_detach_basis", False))
            if av in ("q_protected", "dual_protected"):
                ad.set_protected_bases(m.cls_basis if hasattr(m, "cls_basis") else
                                       sd["cls_basis"])      # 仅占位, 值以 sd 为准
            m.adapter = ad
        else:
            m.__class__ = __import__("main_spda").clip_cbm_spda   # 无 Adapter: 原始 SPDA 前向
    m.register_buffer("concept_embeddings", E)
    m.register_buffer("diffs", diffs)
    # 与训练侧逐位一致: domain_diffs 可为 3-D (prompts, classes, dim), 不做 reshape
    # (reshape 是无损视图, 历史 I0-I7 评估不消费正则值, 此前未暴露)
    m.register_buffer("domain_concept_projection", diffs @ E.T)
    if "gamma_logit" in sd:                                    # I0 (clip_cbm) 无子空间参数
        m.gamma_logit = nn.Parameter(sd["gamma_logit"].clone())
    if "delta_B" in sd:
        m.delta_B = nn.Parameter(sd["delta_B"].clone())
    if "domain_basis" in sd:
        m.register_buffer("domain_basis", sd["domain_basis"].clone())
    if "aug_basis" in sd:
        m.register_buffer("aug_basis", sd["aug_basis"].clone())
    if "cls_basis" in sd:
        m.register_buffer("cls_basis", sd["cls_basis"].clone())
    if "descriptor_redundancy" in sd:
        m.register_buffer("descriptor_redundancy", sd["descriptor_redundancy"].clone())
    m.clip_model = __import__("types").SimpleNamespace(encode_image=lambda x: x)
    m.to(device)
    m.eval()
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected, f"[wire] 意外键 {unexpected} (接线与 checkpoint 不匹配)"
    bad_missing = [k for k in missing if k not in MISSING_OK]
    assert not bad_missing, f"[wire] 学习态缺失 {bad_missing}"
    return m, head, dual


@torch.no_grad()
def eval_target(m, head, dual, t_feats, t_labels, bs=4096):
    correct = 0
    for s in range(0, t_feats.size(0), bs):
        out = m(t_feats[s:s + bs])
        logits = out[1][1] if dual else out[1]
        correct += int((logits.argmax(1) == t_labels[s:s + bs]).sum().item())
    return 100.0 * correct / t_feats.size(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="",
                    help="自定义 glob; 缺省 = I 矩阵 aug + r2 两套命名")
    ap.add_argument("--out", default=os.path.join("logs", "results", "srdaP_phase1_target_eval.json"))
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    patterns = [args.pattern] if args.pattern else \
        ["*_I?_aug_seed*.json", "*_I?_r2_seed*.json", "*_I7ddo_r2_seed*.json",
         "*_K*_aug_seed*.json",             # §2v 知识臂 (run_tag K*_aug)
         "*_G2K*_aug_seed*.json",           # §2w 解除静音消融 (g0=-2)
         "*_HNF_aug_seed*.json",            # §2w headonly-no-Free 对照
         "*_C[123]*_aug_seed*.json"]        # §2x CCFP V1 (C1/C2/C3)
    paths = sorted({p for pat in patterns
                    for p in glob.glob(os.path.join("logs", "results", pat))})
    paths = [p for p in paths if "smoke" not in p and "target_eval" not in p]
    runs = [json.load(open(p, encoding="utf-8")) for p in paths]
    for meta, p in zip(runs, paths):
        meta["_path"] = p
    datasets = sorted({m["dataset"] for m in runs})
    print(f"[eval] {len(runs)} runs, datasets={datasets}", flush=True)

    ds_assets = {}
    for ds in datasets:
        argv_backup = sys.argv
        sys.argv = [sys.argv[0], "--dataset", ds, "--CLIP_type", CLIP, "--epochs", "1"]
        from args import get_args as _get_args
        from data import get_dataset_classes
        ds_args = _get_args()
        ds_args.device = device
        ds_obj = get_dataset_classes(ds_args)[0]
        sys.argv = argv_backup
        if getattr(ds_obj, "clip_model", None) is not None:
            ds_obj.clip_model = None
            torch.cuda.empty_cache()
        import clip  # noqa: E402
        cm, _ = __import__("clip").load(CLIP, device=device)
        with torch.no_grad():
            E = cm.encode_text(clip.tokenize(list(ds_obj.concept2id.keys())).to(device)).float()
            # §2v: 该数据集存在 vtj 知识臂时, 类名文本必须在 del cm 之前编码 (CLIP 同源)
            kts = {m2.get("run_config", {}).get("knowledge_type", "none")
                   for m2 in runs if m2["dataset"] == ds}
            if "vtj" in kts:
                id2name = {v: k for k, v in ds_obj.classname2id.items()}
                ids = sorted(id2name.keys())
                names = [id2name[c] for c in ids]
                tc = cm.encode_text(clip.tokenize(names).to(device)).float()
        del cm
        torch.cuda.empty_cache()
        E = E / E.norm(dim=-1, keepdim=True)
        diffs = ds_obj.domain_diffs.detach().float()
        ds_assets[ds] = {"E": E, "diffs": diffs}
        if "vtj" in kts:
            tc = tc / tc.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            ds_assets[ds]["t_class_text"] = tc
            ds_assets[ds]["vtj_class_names"] = names
            ds_assets[ds]["vtj_class_ids"] = ids
        t = torch.load(os.path.join("cache", f"{ds}_target_test.pt"),
                       map_location="cpu", weights_only=False)
        tf = t["feats"].float()
        assert bool(torch.isfinite(tf).all()), f"[{ds}] 目标缓存含非有限值"
        assert int((tf.norm(dim=-1) == 0).sum()) == 0, f"[{ds}] 目标缓存存在零行"
        ds_assets[ds]["target_cache_sha256"] = sha256_file(
            os.path.join("cache", f"{ds}_target_test.pt"))
        ds_assets[ds]["t_feats"] = (tf / tf.norm(dim=-1, keepdim=True).clamp_min(1e-6)).to(device)
        ds_assets[ds]["t_labels"] = t["labels"].long().to(device)
        print(f"[{ds}] 文本侧重建完成 (K={E.size(0)}, diffs {tuple(diffs.shape)}) "
              f"({round(time.time()-t0,1)}s)", flush=True)

    rows = []
    for meta in runs:
        ds = meta["dataset"]
        m, head, dual = wire_model(meta, ds_assets[ds], device)
        acc = eval_target(m, head, dual, ds_assets[ds]["t_feats"], ds_assets[ds]["t_labels"])
        sv = meta.get("source_val", {})
        r_joint = (sv["clean"]["acc"] + sv["mean_aug_acc"]) / 2.0
        rc = meta["run_config"]
        # 外审 P0: adapter 字段是 CLI 原始参数 (知识臂为换型前默认 none), 会造成审计误读;
        # adapter_actual 记录 wire 重建后模型实际接入的 Adapter (知识臂固定 free)
        has_adapter = hasattr(m, "adapter") and m.adapter is not None
        md = meta.get("model_diag", {})
        rows.append({"run": os.path.basename(meta["_path"]).replace(".json", ""),
                     "dataset": ds, "arm": rc.get("run_tag"), "seed": meta.get("seed"),
                     "adapter": rc.get("adapter", "none"),
                     "adapter_actual": {"variant": ("free" if has_adapter else None),
                                        "rank": rc.get("adapter_rank", 32) if has_adapter else None,
                                        "res_norm_lastbatch": md.get("adapter_res_norm_lastbatch")},
                     "target_acc": round(acc, 2),
                     "R_joint": round(r_joint, 2),
                     "sv_clean": round(sv["clean"]["acc"], 2),
                     "sv_aug": round(sv["mean_aug_acc"], 2),
                     "ckpt_sha256": sha256_file(meta["checkpoints"]["final"].replace("\\", "/"))})
        print(f"  [{rows[-1]['run']}] target={acc:.2f} R_joint={r_joint:.2f}", flush=True)

    agg = {}
    for r in rows:
        key = (r["dataset"], r["arm"])
        agg.setdefault(key, []).append(r)
    table = {f"{d}/{a}": {"target_mean": round(sum(x["target_acc"] for x in v) / len(v), 2),
                          "target_seeds": [x["target_acc"] for x in v],
                          "R_joint_mean": round(sum(x["R_joint"] for x in v) / len(v), 2)}
             for (d, a), v in sorted(agg.items())}

    out = {"created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "protocol": "§2o: 完整模型重建 + 同一前向, 不变头 logits; R_joint=½(sv_clean+sv_aug)",
           "target_cache_sha256": {ds: ds_assets[ds]["target_cache_sha256"] for ds in datasets},
           "runs": rows, "table": table}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[saved] {args.out} ({round(time.time()-t0,1)}s)", flush=True)
    print("\n==== 汇总 (target_mean [seeds] | R_joint_mean) ====")
    for k, v in table.items():
        print(f"  {k}: {v['target_mean']} {v['target_seeds']} | R_joint {v['R_joint_mean']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
