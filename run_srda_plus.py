"""SRDA+ 七臂筛选 (§2m 预注册, 外审 0d8b572 批准): CUB/PACS/AWA2 × 7 臂 × 1 seed。

缓存特征自包含训练 (不依赖 main.py 的 TrainingSession):
  - 冻结 CLIP 概念字典 (conceptNet 文本编码, cal_rank=0) + LayerNorm+Linear 头
  - 真实语言域方向: data.get_dataset_classes 文本侧 domain_diffs (与 clip_cbm 同源)
  - DDO 正交: reg = ‖W_cls · (domain_diffs @ Eᵀ)ᵀ‖_F —— 与 cbm_models 同构
  - SRDA 域抑制: z_inv = z − γ·B_t·B_tᵀ·z (γ=σ 可学习; B_t = 类平均域方向 SVD, τ=0.8)
  - 受保护低秩适配器 r=32 (W_up 零初始化 ⇒ 初始=SRDA): Free / Q-Protected / Dual-Protected
    (Q = SPDA 类原型 SVD, τ_c=0.9; Dual 投影基施密特正交 Q⊥B_s, 隔离梯度)
  - 配对视图: cache/{ds}_train_aug.pt 的 clean + 7 光度视图 (全训练集, 标签已逐位核对)
  - 损失 (§2m): L = CE + β·CE_aug + α·DDO + λ_v·L_view + λ_r·‖f_θ(z_inv)‖²
    臂结构解释 (待外审确认): B–G 共享配对增强 CE (§2m "B–G 同源域增强配对");
    D–G 在 C (SRDA+Aug) 基座上叠加 Adapter; G = F + L_view。
  - 严格 DG: 主指标 = 最终轮 (final_epoch) 目标域 Acc; best 仅作参考记录。

用法: python run_srda_plus.py --dataset CUB --arms A,B,C,D,E,F,G [--epochs 100 --seed 1]
产物: logs/results/{ds}_srdaP_screen{tag}_seed{n}.json
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

TAU = 0.8        # B_text 能量截断 (与 B6/模型模块一致)
TAU_C = 0.9      # Q 类原型能量截断 (SPDA)
RANK = 32        # 适配器秩 (§2m 首选)

# §2m 筛选矩阵: A DDO / B DDO+Aug / C SRDA+Aug(无Adapter) / D Free / E Q-Prot /
#               F Dual / G Dual+View。B–G 共享增强 CE; G 在 F 上加 L_view。
ARMS = {
    "A": dict(suppress=False, adapter="",       aug=False, view=False),
    "B": dict(suppress=False, adapter="",       aug=True,  view=False),
    "C": dict(suppress=True,  adapter="",       aug=True,  view=False),
    "D": dict(suppress=True,  adapter="free",   aug=True,  view=False),
    "E": dict(suppress=True,  adapter="q_prot", aug=True,  view=False),
    "F": dict(suppress=True,  adapter="dual",   aug=True,  view=False),
    "G": dict(suppress=True,  adapter="dual",   aug=True,  view=True),
}


def orth_cols(M):
    """列正交基 (SVD, 相对奇异值阈值, 与 B6 诊断同式)。"""
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    tol = float(S.max()) * 1e-6 if S.numel() else 0.0
    return U[:, S > tol]


def norm_rows(x):
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


class SRDANet(nn.Module):
    """SRDA+ 筛选网络: [SRDA 抑制] + [受保护适配器] + 冻结概念瓶颈头 + DDO。"""

    def __init__(self, E, dcp_flat, B_text, n_cls, use_suppress, adapter_kind,
                 rank=RANK, seed=0, fair_init=False):
        super().__init__()
        K, D = E.shape
        self.use_suppress = use_suppress
        self.adapter_kind = adapter_kind
        self.register_buffer("E", E)                      # (K, 768) 行归一化
        self.register_buffer("dcp_flat", dcp_flat)        # (N*C, K) DDO 域概念投影
        if use_suppress:
            self.register_buffer("b_text", B_text)        # (768, m)
            self.gamma_logit = nn.Parameter(torch.zeros(1))
        if adapter_kind:
            g = torch.Generator().manual_seed(seed)
            self.adapter_down = nn.Linear(D, rank, bias=False)
            self.adapter_up = nn.Linear(rank, D, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.adapter_down.weight, std=0.01, generator=g)
                self.adapter_up.weight.zero_()
            self.adapter_act = nn.GELU()
            self.register_buffer("_res_proj", None)       # q/dual 由 set_protected_bases 注入
        self.cls_head = nn.Sequential(nn.LayerNorm(K), nn.Linear(K, n_cls))
        if fair_init:
            # 外审 d1a67d7 P0: 分类头初始化与 Adapter 的随机数消耗解耦 —— 独立 generator,
            # U(−1/√K, 1/√K) 与 nn.Linear 默认 (kaiming_uniform a=√5) 同分布, 各臂逐位一致
            g_head = torch.Generator().manual_seed(seed)
            bound = 1.0 / math.sqrt(K)
            with torch.no_grad():
                self.cls_head[1].weight.uniform_(-bound, bound, generator=g_head)
                self.cls_head[1].bias.uniform_(-bound, bound, generator=g_head)

    @torch.no_grad()
    def set_protected_bases(self, Q, B_text):
        """q_prot/dual: 注入 Q (768,k) 并构造残差投影 (投影基隔离梯度):
        q_prot  P = I − QQᵀ
        dual    P = I − QQᵀ − B_s·B_sᵀ  (B_s = B_t 施密特剔除 Q 分量后的正交基, Q⊥B_s)"""
        Q_ = orth_cols(Q.detach().double())
        if self.adapter_kind == "q_prot":
            P = torch.eye(B_text.size(0), dtype=Q_.dtype, device=Q_.device) - Q_ @ Q_.T
        else:
            B_ = B_text.detach().double()
            B_f = B_ - Q_ @ (Q_.T @ B_)
            B_s = orth_cols(B_f)
            P = (torch.eye(B_.size(0), dtype=Q_.dtype, device=Q_.device)
                 - Q_ @ Q_.T - B_s @ B_s.T)
            self.register_buffer("b_safe", B_s.float())
            self.b_safe_dims = int(B_s.size(1))
        self._res_proj = P.float()
        self.q_dims = int(Q_.size(1))

    def suppress(self, z):
        if not self.use_suppress:
            return z
        return z - torch.sigmoid(self.gamma_logit) * (z @ self.b_text) @ self.b_text.T

    def residual(self, z_inv):
        """返回 (z̃, f)。free: z̃=z_inv+f; q/dual: z̃=z_inv+f@Pᵀ (f 在补空间全保留)。"""
        if not self.adapter_kind:
            return z_inv, None
        f = self.adapter_up(self.adapter_act(self.adapter_down(z_inv)))
        if self.adapter_kind == "free":
            return z_inv + f, f
        if self._res_proj is None:
            raise RuntimeError(f"adapter={self.adapter_kind} 但未调用 set_protected_bases")
        return z_inv + f @ self._res_proj.T, f

    def forward(self, z):
        z_inv = self.suppress(z)
        z_tilde, f = self.residual(z_inv)
        concept = z_tilde @ self.E.T
        return self.cls_head(concept), f

    def concept_of(self, z):
        z_tilde, _ = self.residual(self.suppress(z))
        return z_tilde @ self.E.T

    def ddo_loss(self):
        """DDO 正交损失 —— 与 cbm_models.clip_cbm 逐行同构:
        响应 = 分类头 LayerNorm+Linear 作用于域概念投影 (方向先过 LN0),
        损失 = |响应|.mean() (主管线 ddo_norm='l1' 默认)。"""
        reg = self.cls_head[1:](self.dcp_flat)
        return torch.abs(reg).mean()

    def fnorm_reg(self, z_inv, f):
        if not self.adapter_kind:
            return z_inv.new_zeros(())
        return f.pow(2).sum(-1).mean()


def build_text_side(ds, device):
    """文本侧构建: domain_diffs (真实语言域方向) + 冻结概念字典 E (与 clip_cbm 同源)。"""
    print(f"[{ds}] 构建数据集 (文本侧 domain_diffs + 概念字典)...", flush=True)
    argv_backup = sys.argv
    sys.argv = [sys.argv[0], "--dataset", ds,
                "--CLIP_type", os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")),
                "--epochs", "1"]
    from args import get_args as _get_args
    from data import get_dataset_classes
    ds_args = _get_args()
    ds_args.device = device
    ds_obj = get_dataset_classes(ds_args)[0]
    sys.argv = argv_backup
    if getattr(ds_obj, "clip_model", None) is not None:
        ds_obj.clip_model = None
        torch.cuda.empty_cache()
    diffs = ds_obj.domain_diffs.detach().float()          # (N, C, 768)
    concept_names = list(ds_obj.concept2id.keys())
    import clip  # noqa: E402
    clip_model, _ = clip.load(os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt")),
                              device=device)
    with torch.no_grad():
        E = clip_model.encode_text(clip.tokenize(concept_names).to(device)).float()
    del clip_model
    torch.cuda.empty_cache()
    E = E / E.norm(dim=-1, keepdim=True)
    return diffs, E


def build_bases(diffs, E, clean, labels):
    """B_text (τ=0.8) / DDO 域概念投影 / Q 类原型 (τ_c=0.9) —— 全部 float64 计算。"""
    with torch.no_grad():
        dirs = diffs.double().mean(1)
        dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)
        _, S, Vh = torch.linalg.svd(dirs, full_matrices=False)
        cum = torch.cumsum(S ** 2, 0) / (S ** 2).sum()
        m = min(int(torch.searchsorted(cum, torch.tensor(float(TAU), device=cum.device)).item()) + 1,
                Vh.size(0))
        B_text = Vh[:m].T.contiguous().float()            # (768, m)
        dcp_flat = (diffs.reshape(-1, diffs.size(-1)) @ E.T).float()   # (N*C, K)
        f = clean.double()
        C = int(labels.max().item()) + 1
        P = torch.stack([f[labels == c].mean(0) for c in range(C)])
        P = P / P.norm(dim=-1, keepdim=True)
        P = P - P.mean(0, keepdim=True)
        Uq, Sq, Vhq = torch.linalg.svd(P, full_matrices=False)
        cumq = torch.cumsum(Sq ** 2, 0) / (Sq ** 2).sum()
        k = min(int(torch.searchsorted(cumq, torch.tensor(float(TAU_C), device=cumq.device)).item()) + 1,
                Vhq.size(0))
        Q = Vhq[:k].T.contiguous().float()                # (768, k) 特征空间基 (类原型行空间的右奇异向量)
    return {"B_text": B_text, "m_text": m, "dcp_flat": dcp_flat, "Q": Q, "q_dims": k}


def load_data(ds, device):
    """缓存特征 + 配对视图 (aug 缓存 clean+7 光度, 全训练集; 标签逐位核对)。"""
    a = torch.load(f"cache/{ds}_train_aug.pt", map_location="cpu", weights_only=False)
    tr = torch.load(f"cache/{ds}_train.pt", map_location="cpu", weights_only=False)
    labels = tr["labels"].long()
    assert torch.equal(a["labels"].long(), labels), "aug 缓存与训练缓存标签不一致 (样本顺序不同)"
    clean = norm_rows(a["clean_feats"])
    views = {k: norm_rows(v) for k, v in a["aug_feats"].items()}
    t = torch.load(f"cache/{ds}_target_test.pt", map_location="cpu", weights_only=False)
    t_feats, t_labels = norm_rows(t["feats"]), t["labels"].long()
    return (clean.to(device), labels.to(device),
            {k: v.to(device) for k, v in views.items()},
            t_feats.to(device), t_labels.to(device))


@torch.no_grad()
def eval_ood(model, t_feats, t_labels, bs=4096):
    model.eval()
    correct = 0
    for s in range(0, t_feats.size(0), bs):
        logits, _ = model(t_feats[s:s + bs])
        correct += int((logits.argmax(1) == t_labels[s:s + bs]).sum().item())
    return 100.0 * correct / t_feats.size(0)


def run_arm(name, cfg, data, bases, args, device):
    clean, labels, views, t_feats, t_labels = data
    torch.manual_seed(args.seed)
    model = SRDANet(bases["E_holder"], bases["dcp_flat"], bases["B_text"],
                    int(labels.max().item()) + 1,
                    use_suppress=cfg["suppress"], adapter_kind=cfg["adapter"],
                    rank=args.rank, seed=args.seed,
                    fair_init=getattr(args, "fair_init", False)).to(device)
    if cfg["adapter"] in ("q_prot", "dual"):
        model.set_protected_bases(bases["Q"], bases["B_text"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    view_names = list(views.keys())
    n = clean.size(0)
    best, final = 0.0, 0.0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        if getattr(args, "fair_init", False):
            g_perm = torch.Generator().manual_seed(args.seed * 100000 + ep)   # 独立排列 RNG (外审 P0)
            perm = torch.randperm(n, generator=g_perm).to(device)
        else:
            perm = torch.randperm(n, device=device)
        tot, nb = 0.0, 0
        for s in range(0, n, args.batch):
            idx = perm[s:s + args.batch]
            z, y = clean[idx], labels[idx]
            vname = view_names[(s // args.batch) % len(view_names)]
            zv = views[vname][idx]
            opt.zero_grad()
            logits, f = model(z)
            loss = F.cross_entropy(logits, y)
            if cfg["aug"]:
                logits_a, _ = model(zv)
                loss = loss + args.beta * F.cross_entropy(logits_a, y)
            loss = loss + args.alpha * model.ddo_loss()
            if cfg["adapter"]:
                loss = loss + args.lambda_r * model.fnorm_reg(z, f)
            if cfg["view"]:
                c1, c2 = model.concept_of(z), model.concept_of(zv)
                loss = loss + args.lambda_v * (c1 - c2).pow(2).sum(-1).mean()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        final = eval_ood(model, t_feats, t_labels)
        best = max(best, final)
        if (ep + 1) % 20 == 0 or ep == 0:
            g = (float(torch.sigmoid(model.gamma_logit).detach())
                 if cfg["suppress"] else None)
            print(f"  [{name}] ep {ep+1}/{args.epochs} loss={tot/max(nb,1):.4f} "
                  f"OOD(final)={final:.2f} best={best:.2f}"
                  + (f" gamma={g:.3f}" if g is not None else ""), flush=True)
    out = {"final_ood": round(final, 2), "best_ood": round(best, 2),
           "train_s": round(time.time() - t0, 1),
           "gamma_final": (round(float(torch.sigmoid(model.gamma_logit).detach()), 4)
                           if cfg["suppress"] else None)}
    if cfg["adapter"] in ("q_prot", "dual"):
        out["q_dims"] = model.q_dims
        if cfg["adapter"] == "dual":
            out["b_safe_dims"] = model.b_safe_dims
    if getattr(args, "save_ckpt", False) and cfg["adapter"]:
        ckpt_dir = os.path.join("logs", "ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f"{args.dataset}_srdaP_{name}_seed{args.seed}{args.tag}.pth")
        torch.save({"state_dict": model.state_dict(), "cfg": dict(cfg)}, ckpt_path)
        out["ckpt"] = ckpt_path
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="CUB")
    ap.add_argument("--arms", default="A,B,C,D,E,F,G")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--lambda_v", type=float, default=0.1)
    ap.add_argument("--lambda_r", type=float, default=0.01)
    ap.add_argument("--rank", type=int, default=RANK)
    ap.add_argument("--out_dir", default=os.path.join("logs", "results"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--save_ckpt", action="store_true", default=False,
                    help="Adapter 臂训练后保存 checkpoint (logs/ckpt/, 供判据2概念漂移分析)")
    ap.add_argument("--fair_init", action="store_true", default=False,
                    help="公平初始化 (外审 d1a67d7 P0): 分类头/数据排列独立 generator, 各臂初始分类头逐位一致")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"[SRDA+ screen] {args.dataset} arms={args.arms} seed={args.seed} "
          f"epochs={args.epochs} device={device}", flush=True)

    diffs, E = build_text_side(args.dataset, device)
    clean, labels, views, t_feats, t_labels = load_data(args.dataset, device)
    bases = build_bases(diffs, E, clean, labels)
    bases["E_holder"] = E
    print(f"[setup] K={E.size(0)} n_train={clean.size(0)} views={list(views.keys())} "
          f"m_text={bases['m_text']} q_dims={bases['q_dims']} "
          f"({round(time.time()-t0,1)}s)", flush=True)

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.dataset}_srdaP_screen{args.tag}_seed{args.seed}.json")
    meta = {
        "dataset": args.dataset, "seed": args.seed, "epochs": args.epochs,
        "batch": args.batch, "lr": args.lr, "wd": args.wd,
        "alpha": args.alpha, "beta": args.beta,
        "lambda_v": args.lambda_v, "lambda_r": args.lambda_r, "rank": args.rank,
        "tau_B": TAU, "tau_c_Q": TAU_C, "K": int(E.size(0)),
        "n_train": int(clean.size(0)), "n_target": int(t_feats.size(0)),
        "views_cache": f"cache/{args.dataset}_train_aug.pt",
        "views": list(views.keys()),
        "B_text_dims": bases["m_text"], "Q_dims": bases["q_dims"],
        "ddo": "响应=cls_head[1:](domain_diffs@Eᵀ), 损失=|响应|.mean() (主管线 ddo_norm=l1 同构)",
        "arm_interpretation": "B–G 共享配对增强 CE (§2m 同源域增强配对); "
                              "D–G 在 C(SRDA+Aug) 基座上叠加 Adapter; G=F+L_view (待外审确认)",
        "loss_weights_note": "α/β/λ_v/λ_r 为本项目默认取值, 预注册未指定, 待外审确认",
        "protocol": "严格 DG: 主判据 = final_ood (最终轮), best_ood 仅参考",
        "fair_init": bool(getattr(args, "fair_init", False)),
        "prereg": "RESULTS.md §2m (2026-12-05, 外审 0d8b572 批准)",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    results = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, encoding="utf-8") as f:
                prev = json.load(f)
            prev_meta = prev.get("meta", {}) or {}
            # 外审 cfcf21a: resume 硬校验 —— 只看 final_ood 就跳过会误读旧配置结果 (如同名文件 + --fair_init)
            mismatch = {k: (prev_meta.get(k), meta[k]) for k in
                        ("dataset", "seed", "epochs", "batch", "lr", "wd", "alpha", "beta",
                         "lambda_v", "lambda_r", "rank", "fair_init", "views_cache")
                        if prev_meta.get(k) != meta[k]}
            if mismatch:
                raise SystemExit(f"[resume] 配置不一致, 拒绝续跑: {mismatch} —— 请改 --tag 或删除旧结果文件")
            results = prev.get("arms", {}) or {}
            meta = prev_meta
        except SystemExit:
            raise
        except Exception:                                      # noqa: BLE001
            results = {}
        done = [k for k, v in results.items()
                if isinstance(v, dict) and "final_ood" in v]
        if done:
            print(f"[resume] {out_path} 已完成臂 {done} (跳过)", flush=True)

    def _save():
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "arms": results}, f, ensure_ascii=False, indent=1)

    for name in selected:
        if name not in ARMS:
            raise SystemExit(f"未知臂 {name} (可选: {','.join(ARMS)})")
        if isinstance(results.get(name), dict) and "final_ood" in results[name]:
            print(f"[skip] {name} 已完成 (final={results[name]['final_ood']})", flush=True)
            continue
        cfg = ARMS[name]
        print(f"[arm {name}] suppress={cfg['suppress']} adapter={cfg['adapter'] or '-'} "
              f"aug={cfg['aug']} view={cfg['view']}", flush=True)
        try:
            results[name] = run_arm(name, cfg, (clean, labels, views, t_feats, t_labels),
                                    bases, args, device)
            print(f"  [{name}] final={results[name]['final_ood']:.2f} "
                  f"best={results[name]['best_ood']:.2f} "
                  f"({results[name]['train_s']}s)", flush=True)
        except Exception as e:                                 # noqa: BLE001
            results[name] = {"error": repr(e)}
            print(f"  [{name}] FAILED: {e!r}", flush=True)
        _save()                                                # 每臂落盘 (§2k 断点教训)

    _save()
    print(f"[saved] {out_path}  ({round(time.time()-t0,1)}s)", flush=True)

    print("\n==== 汇总 (final_ood 主判据 / best 参考) ====")
    for name in selected:
        r = results[name]
        print(f"  {name}: final={r['final_ood']:.2f}  best={r['best_ood']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
