"""T9.1: 五个真实 smoke checkpoint 的事后模型重建验证 (外审终审最后一道工程验收; CPU only)。

- 不读取目标域缓存, 不输出目标域 Accuracy (外审要求: 验证重建与前向, 不提前使用目标域结果);
- 复用 eval_srda_plus_targets.wire_model 同一重建路径 (含知识库 buffer 载入前对账);
- forward 用源域特征缓存 (cache/CUB_source_test.pt) 512 样本, 仅检查有限性与形状;
- 证据落盘 logs/results/T91_rebuild_evidence.json (含各 checkpoint SHA256 与 run_config 快照)。
"""
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402

CLIP = os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt"))
KTS = ["identity", "capacity", "mpg", "vtj", "cdg"]
DEV = torch.device("cpu")


def _protocol(meta):
    """结果 json 的选模协议字段 (兼容 str / dict / model_selection 包装)。"""
    p = meta.get("protocol")
    if isinstance(p, dict):
        p = p.get("protocol")
    if p is None:
        ms = meta.get("model_selection")
        p = ms.get("protocol") if isinstance(ms, dict) else ms
    return p


def main():
    # --- 工作区 clean 硬校验 (外审: 执行证据必须对应明确代码版本; 只查已跟踪文件,
    #     untracked 运行产物不影响代码版本) ---
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    assert not dirty, f"[T9.1] 工作区存在未提交修改, 拒绝执行 (证据须绑定干净版本):\n{dirty}"

    # --- 数据集文本侧 (concept2id/classname2id/domain_diffs 同源) ---
    sys.argv = [sys.argv[0], "--dataset", "CUB", "--CLIP_type", CLIP, "--epochs", "1"]
    from args import get_args as _ga
    from data import get_dataset_classes
    ds_args = _ga()
    ds_args.device = DEV
    ds_obj = get_dataset_classes(ds_args)[0]
    ds_obj.clip_model = None
    diffs = ds_obj.domain_diffs.detach().float()

    import clip  # noqa: E402
    cm, _ = __import__("clip").load(CLIP, device=DEV)     # CPU 文本编码 (不涉训练)
    id2name = {v: k for k, v in ds_obj.classname2id.items()}
    vtj_ids = sorted(id2name.keys())
    vtj_names = [id2name[c] for c in vtj_ids]
    with torch.no_grad():
        E = cm.encode_text(
            clip.tokenize(list(ds_obj.concept2id.keys())).to(DEV)).float()
        t_class = cm.encode_text(clip.tokenize(vtj_names).to(DEV)).float()
    del cm
    E = E / E.norm(dim=-1, keepdim=True)
    t_class = t_class / t_class.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # --- 源域特征 (forward 检查用; 不读目标域) ---
    src = torch.load(os.path.join("cache", "CUB_source_test.pt"),
                     map_location="cpu", weights_only=False)
    src_sha = hashlib.sha256(open(os.path.join("cache", "CUB_source_test.pt"), "rb").read()).hexdigest()
    feats = src["feats"].float()[:512]
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    from eval_srda_plus_targets import wire_model, sha256_file

    evidence = {"dataset": "CUB", "device": "cpu", "clip": CLIP,
                "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                           text=True).stdout.strip(),
                "source_test_cache_sha256": src_sha, "n_forward": int(feats.size(0)),
                "note": "不读目标域, 不输出目标域精度 (外审 T9.1 规格)",
                "runs": {}}
    ok_all = True
    for kt in KTS:
        jpath = os.path.join("logs", "results", f"CUB_SMOKE_k{kt}_seed901.json")
        cpath = os.path.join("checkpoints", f"CUB_SMOKE_k{kt}_seed901_final.pth")
        meta = json.load(open(jpath, encoding="utf-8"))
        rc = meta["run_config"]
        # --- 外审硬校验: 执行状态 / 协议完整性 / checkpoint 路径一致 ---
        assert meta.get("status") == "completed", f"[T9.1] {kt} status={meta.get('status')}"
        assert int(meta.get("completed_epochs", -1)) == int(rc.get("epochs", -1)), \
            f"[T9.1] {kt} completed_epochs={meta.get('completed_epochs')} != epochs={rc.get('epochs')}"
        assert rc.get("target_eval") == "none", f"[T9.1] {kt} target_eval={rc.get('target_eval')}"
        ck_json = meta["checkpoints"]["final"].replace("\\", "/")
        assert os.path.abspath(ck_json) == os.path.abspath(cpath), \
            f"[T9.1] {kt} json checkpoint 路径 {ck_json} != 实际校验文件 {cpath}"
        md = meta.get("model_diag", {})
        ds_assets = {"E": E, "diffs": diffs, "t_class_text": t_class,
                     "vtj_class_names": vtj_names, "vtj_class_ids": vtj_ids}
        m, head, dual = wire_model(meta, ds_assets, DEV)
        assert dual and head == "inv_classifier", (kt, head, dual)
        with torch.no_grad():
            concept, (lo, li), reg = m(feats)
        finite = bool(torch.isfinite(concept).all() and torch.isfinite(lo).all()
                      and torch.isfinite(li).all() and torch.isfinite(reg).all())
        pred_ok = bool(li.argmax(-1).min() >= 0 and li.argmax(-1).max() < li.size(1))
        # 重建知识库 buffer 数 (对账已在 wire_model 内完成 —— 载入前逐键 allclose)
        n_bank = sum(b.numel() for b in m.knowledge.buffers())
        rec = {
            "checkpoint": cpath, "checkpoint_sha256": sha256_file(cpath),
            "run_config": {k: rc.get(k) for k in
                           ("dataset", "seed", "epochs", "CBM_type", "ch4_mode",
                            "knowledge_type", "knowledge_k", "knowledge_rank",
                            "knowledge_bank_seed", "adapter", "adapter_rank",
                            "lambda_aug_ce", "target_eval", "weight_mode", "train_subset_cache")},
            "protocol": _protocol(meta),
            "result_json_sha256": sha256_file(jpath),
            "hard_checks": {"status": "completed", "completed_epochs": int(meta["completed_epochs"]),
                            "target_eval": "none", "checkpoint_path_consistent": True},
            "adapter_actual": {"variant": md.get("adapter_variant"),
                               "rank": md.get("adapter_rank"),
                               "res_norm_lastbatch": md.get("adapter_res_norm_lastbatch")},
            "rebuild": "OK", "head": head, "dual": dual,
            "knowledge_bank_buffers": int(n_bank),
            "forward_finite": finite, "pred_range_ok": pred_ok,
            "shapes": {"concept": list(concept.shape), "ori": list(lo.shape),
                       "inv": list(li.shape)},
        }
        ok = finite and pred_ok and rec["protocol"] == "final"
        ok_all &= ok
        rec["verdict"] = "PASS" if ok else "FAIL"
        evidence["runs"][kt] = rec
        print(f"[T9.1] {kt}: rebuild=OK bank={n_bank:,} finite={finite} "
              f"pred={pred_ok} protocol={rec['protocol']} -> {rec['verdict']}", flush=True)

    out = os.path.join("logs", "results", "T91_rebuild_evidence.json")
    evidence["overall"] = "PASS" if ok_all else "FAIL"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(evidence, f, ensure_ascii=False, indent=2)
    print(f"[T9.1] overall={evidence['overall']} evidence={out}", flush=True)
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
