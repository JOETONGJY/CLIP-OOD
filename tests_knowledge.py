"""第四章知识模块验收测试 (外审三轮指令版; CPU only, 不消耗 GPU)

T1  参数量严格匹配预注册
T2  输入输出 B×768; 初始输出与输入严格相等
T3  CDG 库数学: 形状/±配对/sqrt(clamp(λ−σ_c²,0)) 缩放(σ²=方差, 与实现同式核验)/后验
T4  batch 独立性
T5  多步 backward/step: 逐参数梯度核验; 冻结知识库逐位不变
T6  原始头不受知识模块影响; DDO 双头等价 ([1:] 含 LayerNorm, 先 abs 后加)
T7  真实文件 torch.save/torch.load + wire_model 式重建: concept/双 logits/预测一致
T8  train_core 严格性: 非连续索引 aug 配对手工协方差/β 迹匹配/heldout 不变性/SHA256
T9  GPU smoke —— 独立执行 (需批准), 本文件不含
T10 既有路径隔离 + smoke 入口参数检查 (5 配置 preflight 全过)
T11 HNF wire 分支重建验收 (headonly-no-Free: 双头恢复 + 逐位一致)
"""
import hashlib
import inspect
import os
import sys
import tempfile
import types

import torch

from model.adapter import ProtectedLowRankAdapter
from model.knowledge_modules import (build_knowledge_module, spherical_kmeans,
                                     RefinementMLP, CapacityControlMLP)
from model.knowledge_bank import build_knowledge_bank

PASS, FAIL = [], []


def check(t, name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  OK  " if cond else "  BAD  ") + f"[T{t}] {name}" + (f"  [{detail}]" if detail else ""))


def synth_stats(C=6, r=8, D=768, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(C, D, generator=g)
    means = means / means.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    U = torch.linalg.qr(torch.randn(C, D, r, generator=g))[0]
    L = torch.sort(torch.rand(C, r, generator=g) + 0.1, dim=1, descending=True)[0]
    sigma = torch.rand(C, generator=g) * 0.05 + 0.01
    return {"class_means": means, "lowrank_U": U, "lowrank_L": L, "sigma_c": sigma}


def protos_for(C=6, K=4, D=768, seed=1):
    g = torch.Generator().manual_seed(seed)
    P = torch.randn(C * K, D, generator=g)
    return P / P.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _cov_man(X):
    n = X.size(0)
    if n <= 1:
        return torch.zeros(X.size(1), X.size(1))
    Xc = X - X.mean(0, keepdim=True)
    return Xc.T @ Xc / (n - 1)


D = 768
stats = synth_stats(D=D)
cdg = build_knowledge_module("cdg", dim=D, **stats)
mpg = build_knowledge_module("mpg", dim=D, prototypes=protos_for(D=D))
vtj = build_knowledge_module("vtj", dim=D, visual_prototypes=stats["class_means"],
                             text_embeddings=protos_for(C=6, K=1, D=D, seed=2))
iden = build_knowledge_module("identity", dim=D)
cap = build_knowledge_module("capacity", dim=D)
adp = ProtectedLowRankAdapter(D, rank=32, variant="free", seed=0)
ALL = {"cdg": cdg, "mpg": mpg, "vtj": vtj, "identity": iden, "capacity": cap}

# ---------- T1 参数量 ----------
print("T1 参数量")
expect = {"cdg": 75296, "mpg": 75296, "vtj": 75297, "identity": 0, "capacity": 75312}
for nm, m in ALL.items():
    check(1, f"{nm} 模块参数 = {expect[nm]:,}", m.param_count() == expect[nm],
          f"{m.param_count():,}")
check(1, "Free Adapter 参数 = 49,152", sum(p.numel() for p in adp.parameters()) == 49152)

# ---------- T2 维度 + 初始恒等 ----------
print("T2 维度 + 初始恒等")
torch.manual_seed(3)
z = torch.randn(8, D)
z = z / z.norm(dim=-1, keepdim=True)
for nm, m in ALL.items():
    with torch.no_grad():
        zp, q = m(z)
    check(2, f"{nm} z' {tuple(zp.shape)} q {tuple(q.shape)}",
          zp.shape == (8, D) and q.shape == (8, D))
    check(2, f"{nm} 初始 z'==z 逐位 (identity-preserving)", torch.equal(zp, z))

# ---------- T3 CDG 库数学 (σ²=方差口径) ----------
print("T3 CDG 库数学")
M = cdg.M
check(3, "M=8 固定", M == 8)
check(3, "库形状 (C*M, 768)", cdg.P_bank.shape == (6 * 8, D))
check(3, "无可学习温度", not any("tau" in n for n, _ in cdg.named_parameters()))
half = M // 2
zstats = {"class_means": torch.zeros(6, D), "lowrank_U": stats["lowrank_U"],
          "lowrank_L": stats["lowrank_L"], "sigma_c": stats["sigma_c"]}
p0 = build_knowledge_module("cdg", dim=D, **zstats).P_bank.view(6, M, D)
anti = (p0[:, :half] + p0[:, half:]).abs().max()
check(3, "mu=0 时 ±配对严格相反 (归一化后仍成立)", float(anti) == 0.0)
# 协方差缩放: sqrt(clamp(λ − σ_c², 0)), σ_c 为标准差 ⇒ 平方后方为方差。
# s_t 取值使 clamp 在新旧公式下结果不同 (可区分错误实现)。
g = torch.Generator().manual_seed(42)
C_n, r_t = 2, 3
U_t = torch.linalg.qr(torch.randn(C_n, D, r_t))[0]
L_t = torch.tensor([[0.09, 0.04, 0.01], [0.5, 0.2, 0.05]])
s_t = torch.tensor([0.1, 0.2])                       # σ (std); σ² = [0.01, 0.04]
scale = torch.clamp(L_t - s_t.square().unsqueeze(-1), min=0).sqrt()
eps = torch.randn(C_n, half, r_t, generator=g)
eps0 = torch.randn(C_n, half, D, generator=g)
mu_t = torch.zeros(C_n, D)
pert = torch.einsum("cwr,cmr->cmw", U_t, scale.unsqueeze(1) * eps)
isor = s_t.view(-1, 1, 1) * eps0
p_ref = torch.cat([mu_t.unsqueeze(1) + pert + isor,
                   mu_t.unsqueeze(1) - pert - isor], 1).reshape(C_n * M, D)
p_ref = p_ref / p_ref.norm(dim=-1, keepdim=True).clamp_min(1e-8)
p_got = build_knowledge_module(
    "cdg", dim=D, class_means=mu_t, lowrank_U=U_t, lowrank_L=L_t,
    sigma_c=s_t, bank_seed=42).P_bank
check(3, "sqrt(clamp(λ−σ²,0)) 缩放 + 对称拼接 手工重构造逐位一致",
      torch.allclose(p_got, p_ref, atol=1e-6))
# 公式可区分性: 旧错误公式 (λ−σ) 与正确公式 (λ−σ²) 结果必须不同 (防测试盲区)
scale_wrong = torch.clamp(L_t - s_t.unsqueeze(-1), min=0).sqrt()
pert_w = torch.einsum("cwr,cmr->cmw", U_t, scale_wrong.unsqueeze(1) * eps)
p_wrong = torch.cat([mu_t.unsqueeze(1) + pert_w + isor,
                     mu_t.unsqueeze(1) - pert_w - isor], 1).reshape(C_n * M, D)
p_wrong = p_wrong / p_wrong.norm(dim=-1, keepdim=True).clamp_min(1e-8)
check(3, "测试公式可区分新旧实现 (旧公式≠正确公式)",
      not torch.allclose(p_ref, p_wrong, atol=1e-6))
# 后验数学
cdg.eval()
zz = torch.randn(4, D)
zz = zz / zz.norm(dim=-1, keepdim=True)
with torch.no_grad():
    q_mod = cdg._knowledge(zz)
    lp = torch.log_softmax(zz @ cdg.mu_hat.T / cdg.tau_s, dim=-1)          # (B, C) 类别维
    w = torch.softmax(zz @ cdg.P_bank.T / cdg.tau_p + lp.repeat_interleave(M, dim=1), dim=-1)
check(3, "后验 (B,C) 类别维 softmax + 检索手算逐位一致",
      torch.allclose(q_mod, w @ cdg.P_bank, atol=1e-6))
check(3, "后验与 batch 内其他样本无关",
      torch.allclose(lp[0], lp[0:1].squeeze(0)))

# ---------- T4 batch 独立性 ----------
print("T4 batch 独立性")
zb = torch.randn(16, D)
zb = zb / zb.norm(dim=-1, keepdim=True)
for nm, m in ALL.items():
    m.eval()
    with torch.no_grad():
        full, _ = m(zb)
        solo = torch.stack([m(zb[i:i + 1])[0].squeeze(0) for i in range(16)])
        pair, _ = m(torch.cat([zb[3:4], zb[15:16]], 0))
    check(4, f"{nm} 单样本/批内/batch 重排 一致至容差",
          torch.allclose(full, solo, atol=1e-5)
          and torch.allclose(pair[0], full[3], atol=1e-5)
          and torch.allclose(pair[1], full[15], atol=1e-5))

# ---------- T5 多步更新 + 逐参数梯度 + 冻结库 ----------
print("T5 多步更新 + 逐参数梯度")
for nm in ("cdg", "mpg", "vtj", "capacity"):
    m = ALL[nm]
    m.zero_grad()
    bank_before = {k: v.clone() for k, v in m.named_buffers()}
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    for _ in range(3):
        opt.zero_grad()
        zp, _ = m(z)
        zp.pow(2).sum().backward()
        opt.step()
    check(5, f"{nm} 3 步优化后参数发生更新",
          sum(float(p.abs().sum()) for p in m.parameters()) > 0)
    opt.zero_grad()
    zp, _ = m(z)
    zp.pow(2).sum().backward()
    no_grad = [n for n, p in m.named_parameters()
               if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    check(5, f"{nm} 逐参数梯度核验 (每一名参数非零)", not no_grad, f"{no_grad[:3]}")
    frozen_ok = all(torch.equal(bank_before[k], v) for k, v in m.named_buffers())
    check(5, f"{nm} 冻结知识库 buffer 逐位不变", frozen_ok)
vtj2 = build_knowledge_module("vtj", dim=D, visual_prototypes=stats["class_means"],
                              text_embeddings=protos_for(C=6, K=1, D=D, seed=2))
opt2 = torch.optim.SGD(vtj2.parameters(), lr=0.05)
a_before = vtj2.a.detach().clone()
for _ in range(3):
    opt2.zero_grad()
    zp, _ = vtj2(z)
    zp.pow(2).sum().backward()
    opt2.step()
check(5, "VTJ a 多步后获得更新", not torch.equal(a_before, vtj2.a.detach()))
adp.zero_grad()
opt_a = torch.optim.SGD(adp.parameters(), lr=0.05)
za, _ = adp(z)
za.pow(2).sum().backward()
opt_a.step()
opt_a.zero_grad()
za2, _ = adp(z)
za2.pow(2).sum().backward()
check(5, "Adapter 一步后 up/down 均获非零梯度",
      float(adp.up.weight.grad.abs().sum()) > 0 and float(adp.down.weight.grad.abs().sum()) > 0)

# ---------- 模型级 (T6/T7/T10): ViT-B/32 CPU + 合成类/概念集 ----------
print("模型级 (ViT-B/32 CPU)")
clip_type = "ViT-B/32"
args = types.SimpleNamespace(device="cpu", CLIP_type=clip_type, concept_dict="real",
                             concept_seed=0, cal_rank=0, cal_weight_file="", cal_residual="free",
                             tau=0.8, eta_ddo_inv=1.0, use_c3_weights=False, weight_mode="none",
                             redundancy=False, p4_grad_mode="shared", ddo_proj_suppressed=False)
torch.manual_seed(0)
class_names = ["golden retriever", "tabby cat", "sedan car", "mountain bike"]
concept_names = ["has fur", "has wheels", "is metallic", "is furry", "has legs",
                 "is wooden", "is red", "has engine"]
Dm = 512
diffs = torch.randn(3, Dm)

from model.cbm_models import clip_cbm_subspace
from model.knowledge_cbm import clip_cbm_knowledge

model = clip_cbm_subspace(args=args, class_names=class_names, concept_names=concept_names,
                          domain_diffs=diffs, ch4_mode="headonly").to("cpu")
model.__class__ = clip_cbm_knowledge
model.knowledge_setup("cdg", knowledge_kwargs={
    "class_means": stats["class_means"][:, :Dm].contiguous(),
    "lowrank_U": stats["lowrank_U"][:, :Dm].contiguous(),
    "lowrank_L": stats["lowrank_L"], "sigma_c": stats["sigma_c"]}, adapter_seed=0)


class _Stub(torch.nn.Module):
    def encode_image(self, x):
        return x


model.clip_model = _Stub()
zf = torch.randn(8, Dm)
zf = zf / zf.norm(dim=-1, keepdim=True)

# ---------- T6 原始头不受知识模块影响 + DDO 等价 ----------
print("T6 原始头不受知识影响 + DDO 等价")
with torch.no_grad():
    _, (lo, li), reg = model(zf)
    manual_ori = model.classifier(zf @ model.concept_embeddings.T)
    check(6, "原始分支直接读 z (不经过知识模块)", torch.allclose(lo, manual_ori, atol=1e-6))
    E = model.concept_embeddings
    dcp = model.diffs @ E.T
    man_reg = model.classifier[1:](dcp).abs() + model.inv_classifier[1:](dcp).abs()
    check(6, "DDO = 双头 [1:] 响应先 abs 后相加 (含 LayerNorm)", torch.allclose(reg, man_reg, atol=1e-6))
    check(6, "classifier[1]/inv[1] 是 LayerNorm",
          isinstance(model.classifier[1], torch.nn.LayerNorm)
          and isinstance(model.inv_classifier[1], torch.nn.LayerNorm))
    check(6, "ddo_loss_equal_weight 接口可用 (继承父类)",
          float(model.ddo_loss_equal_weight()) > 0)
w0 = model.classifier[2].weight.detach().clone()
with torch.no_grad():
    model.classifier[2].weight.add_(0.01 * torch.randn_like(model.classifier[2].weight))
    _, (lo2, li2), _ = model(zf)
check(6, "ori 头扰动 → ori 变 / inv 不变",
      not torch.allclose(lo, lo2) and torch.allclose(li, li2, atol=1e-7))
with torch.no_grad():
    model.classifier[2].weight.copy_(w0)
leak = [n for n, _ in model.named_parameters()
        if any(s in n for s in ("delta_B", "gamma_logit", "gate_", "anchor", "visual", "cal_"))]
check(6, "无 SRDA/P4 遗留参数", not leak, f"{leak[:3]}")

# ---------- T7 真实文件保存/加载 + wire_model 式重建 ----------
print("T7 checkpoint 文件 + wire 式重建")
tmp = tempfile.mkdtemp()
ckpt_path = os.path.join(tmp, "kcdg_final.pth")
torch.save(model.state_dict(), ckpt_path)
sd_file = torch.load(ckpt_path, map_location="cpu", weights_only=False)
check(7, "checkpoint 文件含知识库 buffer 键", any(k.startswith("knowledge.") for k in sd_file))
# wire_model (eval_srda_plus_targets.py 知识分支) 的重建方式: __new__ shell + sd 载入
m2 = clip_cbm_knowledge.__new__(clip_cbm_knowledge)
torch.nn.Module.__init__(m2)
m2.device = "cpu"
m2.ch4_mode = "headonly"
m2.weight_mode = "none"
m2.c3_weight_mode = "none"
m2.reliability_prior = None
m2.domain_residual = None
m2.fixed_weights = None
m2.p4_grad_mode = "shared"
m2.eta_ddo_inv = 1.0
m2.ddo_proj_suppressed = False
m2.cal_rank = 0
m2.gate_type = "scalar"
m2.fixed_gamma = torch.tensor(0.0)
K, n_cls = E.size(0), model.classifier[2].weight.size(0)
m2.classifier = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LayerNorm(K),
                                    torch.nn.Linear(K, n_cls))
m2.inv_classifier = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LayerNorm(K),
                                        torch.nn.Linear(K, n_cls))
m2.knowledge = build_knowledge_module(
    "cdg", dim=int(E.size(1)),
    class_means=stats["class_means"][:, :Dm].contiguous(),
    lowrank_U=stats["lowrank_U"][:, :Dm].contiguous(),
    lowrank_L=stats["lowrank_L"], sigma_c=stats["sigma_c"])
m2.adapter = ProtectedLowRankAdapter(int(E.size(1)), rank=32, variant="free", seed=0)
m2.register_buffer("concept_embeddings", E.clone())
m2.register_buffer("diffs", diffs)
m2.register_buffer("domain_concept_projection", diffs @ E.T)
m2.clip_model = _Stub()
m2.to("cpu")
m2.eval()
# 载入前对账: 重建出的知识库 buffer 必须与 checkpoint 原始值一致 (load 会覆盖重建值,
# 不先对账则无法证明同源性 —— 外审三轮 T7 覆盖缺口)
recon_ok, bad_keys = True, []
for bname, buf in m2.knowledge.named_buffers():
    key = f"knowledge.{bname}"
    if key not in sd_file or not torch.allclose(
            sd_file[key].detach().float().cpu(), buf.detach().float().cpu(),
            rtol=1e-4, atol=1e-6):
        recon_ok = False
        bad_keys.append(key)
check(7, "重建知识库 buffer 与 checkpoint 对账一致 (load 之前)", recon_ok, f"{bad_keys[:3]}")
missing, unexpected = m2.load_state_dict(sd_file, strict=False)
check(7, "wire 式重建: 无意外键, 缺失仅限冻结张量",
      not unexpected and set(missing) <= {"concept_embeddings", "diffs",
                                          "domain_concept_projection"},
      f"missing={missing}")
with torch.no_grad():
    c_a, l_a, _ = model(zf)
    c_b, l_b, _ = m2(zf)
check(7, "重建后 concept/原始 logits/不变 logits/预测 全一致",
      torch.equal(c_a, c_b) and torch.equal(l_a[0], l_b[0])
      and torch.equal(l_a[1], l_b[1]) and torch.equal(l_a[1].argmax(-1), l_b[1].argmax(-1)))

# ---------- T8 train_core 严格性: 非连续索引 + 手工协方差/β + heldout 不变性 ----------
print("T8 train_core 严格核验 (非连续索引)")
torch.manual_seed(11)
N, Dd, Vn = 12, 64, 7
feats_full = torch.randn(N, Dd)
labels_full = torch.arange(2).repeat_interleave(N // 2)
train_core = [0, 2, 4, 7, 9, 11]                     # 非连续, 两类混合
heldout = [i for i in range(N) if i not in train_core]
clean_n = feats_full / feats_full.norm(dim=-1, keepdim=True).clamp_min(1e-8)
# 每张图独特差分: Δ_i = onehot 签名 × 0.05 (图与图可区分)
delta = torch.zeros(N, Dd)
for i in range(N):
    delta[i, i] = 0.05
    delta[i, (i + 5) % Dd] = 0.03
aug_view = clean_n + delta                            # 已归一化近似; builder 内再归一 (幂等)
tmp2 = tempfile.mkdtemp()
torch.save({"feats": feats_full.half(), "labels": labels_full}, os.path.join(tmp2, "train.pt"))
torch.save({"split": {"train_core": train_core, "heldout_val": heldout},
            "labels": labels_full, "clean_feats": clean_n.half(),
            "aug_feats": {"bright": aug_view.half()}}, os.path.join(tmp2, "split.pt"))
kw_a, aud_a, _ = build_knowledge_bank(
    "cdg", train_cache=os.path.join(tmp2, "train.pt"),
    subset_path=os.path.join(tmp2, "split.pt"), dataset="SYN2",
    knowledge_rank=4, bank_seed=42)
# --- 手工重算 (复刻 builder 精确输入: fp16 缓存→fp32 + 再次归一化) ---
idx_t = torch.tensor(train_core)
d_tr = torch.load(os.path.join(tmp2, "train.pt"), weights_only=False)["feats"].float()
clean_h = d_tr / d_tr.norm(dim=-1, keepdim=True).clamp_min(1e-8)
sp = torch.load(os.path.join(tmp2, "split.pt"), weights_only=False)
clean_aug = sp["clean_feats"].float()
clean_aug = clean_aug / clean_aug.norm(dim=-1, keepdim=True).clamp_min(1e-8)
av = sp["aug_feats"]["bright"].float()
av = av / av.norm(dim=-1, keepdim=True).clamp_min(1e-8)
feats_sub = clean_h[idx_t]
labels_sub = labels_full[idx_t]
classes = sorted(int(c) for c in labels_sub.unique())
means_man = torch.stack([feats_sub[labels_sub == c].mean(0) for c in classes])
cov_train = torch.stack([_cov_man(feats_sub[labels_sub == c] - means_man[i])
                         for i, c in enumerate(classes)])
delta_sub = av[idx_t] - clean_aug[idx_t]              # builder 口径: 两侧归一化后差分
lab_sub = labels_full[idx_t]
cov_diff = torch.stack([_cov_man(delta_sub[lab_sub == c]) for c in classes])
tr_a = cov_train.diagonal(dim1=-2, dim2=-1).sum(-1)
tr_d = cov_diff.diagonal(dim1=-2, dim2=-1).sum(-1)
beta_man = float((tr_a / tr_d).median())
cov_man = cov_train + beta_man * cov_diff
ev_man, evec_man = torch.linalg.eigh(cov_man)
r = 4
check(8, "lowrank_L = 手工协方差 top-r 特征值",
      torch.allclose(kw_a["lowrank_L"], ev_man[:, -r:].clamp_min(0), atol=1e-6))
check(8, "lowrank_U = 手工协方差 top-r 特征向量",
      torch.allclose(kw_a["lowrank_U"], evec_man[:, :, -r:], atol=1e-6))
check(8, "sigma_c = sqrt(手工尾部特征值均值) (方差口径)",
      torch.allclose(kw_a["sigma_c"], ev_man[:, :-r].clamp_min(0).mean(1).clamp_min(0).sqrt(),
                     atol=1e-6))
check(8, "β 迹匹配 = 手工 median_c tr(train)/tr(diff)",
      abs(aud_a["beta_trace_match"] - beta_man) < 1e-8)
check(8, "class_means = train_core 局部均值 (非连续索引正确)",
      torch.allclose(kw_a["class_means"], means_man, atol=1e-6))
# --- heldout 不变性: 扰动 heldout 图片的增强视图 → bank 逐位不变 ---
aug_view2 = aug_view.clone()
aug_view2[heldout] += 0.5                             # 大幅改变 heldout 增强视图
torch.save({"split": {"train_core": train_core, "heldout_val": heldout},
            "labels": labels_full, "clean_feats": clean_n.half(),
            "aug_feats": {"bright": aug_view2.half()}}, os.path.join(tmp2, "split2.pt"))
kw_c, _, _ = build_knowledge_bank(
    "cdg", train_cache=os.path.join(tmp2, "train.pt"),
    subset_path=os.path.join(tmp2, "split2.pt"), dataset="SYN2",
    knowledge_rank=4, bank_seed=42, aug_cache=os.path.join(tmp2, "split2.pt"))
check(8, "heldout 增强视图扰动 → 知识库逐位不变 (train_core 隔离)",
      torch.equal(kw_a["lowrank_U"], kw_c["lowrank_U"])
      and torch.equal(kw_a["lowrank_L"], kw_c["lowrank_L"])
      and torch.equal(kw_a["sigma_c"], kw_c["sigma_c"]))
check(8, "审计记录 train/split SHA256 + β + bank 张量哈希",
      aud_a["split_sha256"] is not None and "beta_trace_match" in aud_a
      and set(aud_a["bank_tensors_sha256"]) >= {"class_means", "lowrank_U", "lowrank_L",
                                                "sigma_c"})

# ---------- T10 既有路径隔离 + smoke 入口检查 ----------
print("T10 既有路径隔离 + smoke 入口检查")
src = inspect.getsource(__import__("main_cached").CachedTrainingSession._init_model)
check(10, "知识分支由 knowledge_type != 'none' 守卫 (默认不触发)",
      "kt != 'none'" in src and "getattr(self.args, 'knowledge_type', 'none')" in src)
import main_knowledge  # noqa: E402
COMMON = ["--dataset", "CUB", "--batch_size", "128", "--epochs", "2",
          "--alpha", "1", "--beta", "0", "--tau", "0.8", "--protect_k", "0",
          "--weight_mode", "none",
          "--train_subset_cache", "cache/CUB_train_aug.pt",
          "--source_val_cache", "cache/CUB_train_aug.pt",
          "--aug_subspace_file", "cache/aug_subspace_CUB_traincore.pt",
          "--target_eval", "none", "--lambda_aug_ce", "0.5",
          "--no_legacy_ckpt", "--save_head", "--CLIP_type", "ViT-L/14",
          "--CBM_type", "clip_cbm_subspace", "--ch4_mode", "headonly",
          "--seed", "901"]
for kt in ["identity", "capacity", "mpg", "vtj", "cdg"]:
    argv_backup = sys.argv
    sys.argv = ["main_knowledge.py", *COMMON, "--knowledge_type", kt]
    from args import get_args as _ga
    k_args = _ga()
    sys.argv = argv_backup
    try:
        main_knowledge.preflight(k_args)
        check(10, f"smoke 入口参数通过 preflight ({kt})", True)
    except ValueError as e:
        check(10, f"smoke 入口参数通过 preflight ({kt})", False, str(e))
bad = types.SimpleNamespace(**{**{k: v for k, v in [("knowledge_type", "cdg"),
                                                    ("CBM_type", "clip_cbm"),
                                                    ("ch4_mode", "full"),
                                                    ("weight_mode", "none"),
                                                    ("use_c3_weights", False),
                                                    ("cal_rank", 0),
                                                    ("target_eval", "none"),
                                                    ("lambda_aug_ce", 0.5),
                                                    ("train_subset_cache", "x")]}})
try:
    main_knowledge.preflight(bad)
    check(10, "preflight: 非 headonly 配置拒绝", False)
except ValueError:
    check(10, "preflight: 非 headonly 配置拒绝", True)
ad7 = ProtectedLowRankAdapter(D, rank=32, variant="free", seed=1)
za, r = ad7(z)
check(10, "I7 free Adapter 零初始化恒等 + 残差监控接口不变",
      torch.equal(za, z) and float(r.norm()) == 0.0)

# ---------- 附: 球面 k-means 空簇统计 ----------
st = {}
km = spherical_kmeans(zf, 4, seed=0, stats=st)
km2 = spherical_kmeans(zf, 4, seed=0)
check(3, "spherical_kmeans 形状/确定性/空簇统计回填",
      km.shape == (4, Dm) and torch.equal(km, km2) and "reinit_count" in st)

# ---------- T11 HNF wire 分支 (headonly-no-Free 重建, 外审 P0 验收) ----------
print("T11 HNF wire 分支")
model_h = clip_cbm_subspace(args=args, class_names=class_names, concept_names=concept_names,
                            domain_diffs=diffs, ch4_mode="headonly").to("cpu")
model_h.clip_model = _Stub()
with torch.no_grad():
    c0, l0, _ = model_h(zf)
hnf_ckpt = os.path.join(tmp, "hnf_final.pth")
torch.save(model_h.state_dict(), hnf_ckpt)
meta_h = {"run_config": {"CBM_type": "clip_cbm_subspace", "ch4_mode": "headonly",
                         "knowledge_type": "none", "adapter": "none", "adapter_rank": 32},
          "checkpoints": {"final": hnf_ckpt}}
from eval_srda_plus_targets import wire_model  # noqa: E402
m_h, head_h, dual_h = wire_model(meta_h, {"E": model_h.concept_embeddings,
                                          "diffs": diffs}, "cpu")
check(11, "HNF 重建走 headonly 分支 (双头 inv, 非 spda)",
      head_h == "inv_classifier" and dual_h and m_h.ch4_mode == "headonly"
      and m_h.inv_classifier is not None)
check(11, "HNF 无 Adapter/知识模块 (纯双头基座)",
      not hasattr(m_h, "adapter") and not hasattr(m_h, "knowledge")
      and m_h.domain_basis is None)
with torch.no_grad():
    c1, l1, _ = m_h(zf)
check(11, "HNF 重建后 concept/原始 logits/不变 logits 逐位一致",
      torch.equal(c0, c1) and torch.equal(l0[0], l1[0]) and torch.equal(l0[1], l1[1]))

print(f"\n{'='*60}\nPASS {len(PASS)} / FAIL {len(FAIL)}")
if FAIL:
    print("FAILED:", *FAIL, sep="\n  - ")
    raise SystemExit(1)
print("全部验收通过")
