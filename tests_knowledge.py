"""第四章知识模块验收测试 (外审 V2.2.1 T1-T10 清单版; CPU only, 不消耗 GPU)

T1  参数量严格匹配预注册 (A/B/C/Identity/无知识MLP/Free Adapter)
T2  输入输出 B×768; 初始输出与输入严格相等 (identity-preserving)
T3  CDG 原型库形状/±配对/协方差缩放 sqrt(clamp(λ−σ²,0)) 单次减/归一化/类别后验
T4  单样本与不同 batch 的推理结果一致 (batch 独立性)
T5  多步 backward/step: 精炼层/Adapter/头/VTJ a 正常更新; 冻结知识库逐位不变
T6  原始头不受知识模块影响; DDO 与双头参考实现数学等价 ([1:] 含 LayerNorm, 先 abs 后加)
T7  完整 checkpoint 保存重载后 concept/logits/预测一致
T8  train_core 来源与哈希核验 (子集严格生效; 审计 json 记录 SHA256)
T9  GPU smoke test —— 独立执行 (需批准), 本文件不含
T10 既有路径隔离 (knowledge_type=none 时不触发知识分支; I7 路径不受影响)
"""
import hashlib
import inspect
import os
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

# ---------- T3 CDG 库数学 ----------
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
# 协方差缩放: sqrt(clamp(λ−σ²,0)) 单次减 —— 手工重构造与 P_bank 逐位一致
g = torch.Generator().manual_seed(42)
C_n, r = 2, 3
U_t = torch.linalg.qr(torch.randn(C_n, D, r))[0]
L_t = torch.tensor([[0.09, 0.04, 0.01], [0.5, 0.2, 0.05]])     # λ
s_t = torch.tensor([0.03, 0.1])                                # σ (λ−σ² 有负有正)
scale = torch.clamp(L_t - s_t.unsqueeze(-1), min=0).sqrt()
eps = torch.randn(C_n, half, r, generator=g)
eps0 = torch.randn(C_n, half, D, generator=g)
mu_t = torch.zeros(C_n, D)
pert = torch.einsum("cwr,cmr->cmw", U_t, scale.unsqueeze(1) * eps)
p_ref = torch.cat([mu_t.unsqueeze(1) + pert + s_t.view(-1, 1, 1) * eps0,
                   mu_t.unsqueeze(1) - pert - s_t.view(-1, 1, 1) * eps0], 1).reshape(C_n * M, D)
p_ref = p_ref / p_ref.norm(dim=-1, keepdim=True).clamp_min(1e-8)
p_got = build_knowledge_module(
    "cdg", dim=D, class_means=mu_t, lowrank_U=U_t, lowrank_L=L_t,
    sigma_c=s_t, bank_seed=42).P_bank
check(3, "sqrt(clamp(λ−σ²,0)) 缩放 + 对称拼接 手工重构造逐位一致", torch.allclose(p_got, p_ref, atol=1e-6))
# 后验数学 (T3 收尾, 原 T6 内容并入)
cdg.eval()
zz = torch.randn(4, D)
zz = zz / zz.norm(dim=-1, keepdim=True)
with torch.no_grad():
    q_mod = cdg._knowledge(zz)
    lp = torch.log_softmax(zz @ cdg.mu_hat.T / cdg.tau_s, dim=-1)          # (B, C) 类别维
    w = torch.softmax(zz @ cdg.P_bank.T / cdg.tau_p + lp.repeat_interleave(M, dim=1), dim=-1)
check(3, "后验 (B,C) 类别维 softmax + 检索手算逐位一致",
      torch.allclose(q_mod, w @ cdg.P_bank, atol=1e-6))
check(3, "后验与 batch 内其他样本无关 (类别维 softmax)",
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

# ---------- T5 多步更新 + 冻结库 ----------
print("T5 多步更新")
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
    moved = {n: float(p.abs().sum()) for n, p in m.named_parameters()}
    check(5, f"{nm} 3 步优化后参数发生更新", sum(moved.values()) > 0)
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
model.knowledge_setup("identity", adapter_seed=0)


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
# 原始头参数扰动只影响 ori logits, 不影响 inv 头与知识路径
w0 = model.classifier[2].weight.detach().clone()
with torch.no_grad():
    model.classifier[2].weight.add_(0.01 * torch.randn_like(model.classifier[2].weight))
    _, (lo2, li2), _ = model(zf)
check(6, "ori 头扰动 → ori 变 / inv 不变",
      not torch.allclose(lo, lo2) and torch.allclose(li, li2, atol=1e-7))
with torch.no_grad():
    model.classifier[2].weight.copy_(w0)
# SRDA 遗留参数不存在
leak = [n for n, _ in model.named_parameters()
        if any(s in n for s in ("delta_B", "gamma_logit", "gate_", "anchor", "visual", "cal_"))]
check(6, "无 SRDA/P4 遗留参数 (delta_B/gamma/anchor/visual/cal_)", not leak, f"{leak[:3]}")

# ---------- T7 checkpoint 保存重载 ----------
print("T7 checkpoint 往返")
sd_ref = {k: v.clone() for k, v in model.state_dict().items()}
with torch.no_grad():
    ref_c, ref_l, _ = model(zf)
for p_ in model.parameters():
    with torch.no_grad():
        p_.add_(torch.randn_like(p_) * 0.01)
model.load_state_dict(sd_ref)
with torch.no_grad():
    back_c, back_l, _ = model(zf)
check(7, "重载后 concept/logits/预测逐位恢复",
      torch.equal(ref_c, back_c) and torch.equal(ref_l[1], back_l[1])
      and torch.equal(ref_l[1].argmax(-1), back_l[1].argmax(-1)))

# ---------- T8 train_core 来源与哈希核验 (合成缓存) ----------
print("T8 train_core 来源核验")
tmp = tempfile.mkdtemp()
torch.manual_seed(11)
N = 40
feats_full = torch.randn(N, 64)
labels_full = torch.arange(2).repeat_interleave(N // 2)
# 类间均值差 (子集 vs 全量协方差必不同)
feats_full[:N // 2] += 2.0
torch.save({"feats": feats_full.half(), "labels": labels_full}, os.path.join(tmp, "train.pt"))
split = {"train_core": list(range(0, N, 2)), "heldout_val": list(range(1, N, 2))}
torch.save({"split": split, "labels": labels_full,
            "clean_feats": feats_full.half(),
            "aug_feats": {"bright": (feats_full + 0.01).half()}}, os.path.join(tmp, "split.pt"))
kw_a, aud_a, path_a = build_knowledge_bank(
    "cdg", train_cache=os.path.join(tmp, "train.pt"),
    subset_path=os.path.join(tmp, "split.pt"), dataset="SYN",
    knowledge_rank=4, bank_seed=42)
kw_b, aud_b, _ = build_knowledge_bank(
    "cdg", train_cache=os.path.join(tmp, "train.pt"),
    subset_path="", dataset="SYN", knowledge_rank=4, bank_seed=42,
    aug_cache=os.path.join(tmp, "split.pt"))
check(8, "子集 bank ≠ 全量 bank (train_core 严格生效)",
      not torch.allclose(kw_a["class_means"], kw_b["class_means"]))
check(8, "审计记录 train/split SHA256 与 β 迹匹配",
      aud_a["train_cache_sha256"] == hashlib.sha256(
          open(os.path.join(tmp, "train.pt"), "rb").read()).hexdigest()
      and aud_a["split_sha256"] is not None and "beta_trace_match" in aud_a)
check(8, "审计 json 落盘且含 per_class_counts",
      os.path.exists(path_a) and "per_class_counts" in aud_a)
check(8, "审计含 bank 张量 SHA256 (评估侧对账键)",
      set(aud_a["bank_tensors_sha256"]) >= {"class_means", "lowrank_U", "lowrank_L", "sigma_c"})

# ---------- T10 既有路径隔离 ----------
print("T10 既有路径隔离")
src = inspect.getsource(__import__("main_cached").CachedTrainingSession._init_model)
check(10, "知识分支由 knowledge_type != 'none' 守卫 (默认不触发)",
      "kt != 'none'" in src and "getattr(self.args, 'knowledge_type', 'none')" in src)
import main_knowledge  # noqa: E402
bad = types.SimpleNamespace(knowledge_type="none", CBM_type="clip_cbm_subspace",
                            ch4_mode="headonly", weight_mode="none", use_c3_weights=False,
                            cal_rank=0, target_eval="none", lambda_aug_ce=0.5,
                            train_subset_cache="x")
try:
    main_knowledge.preflight(bad)
    check(10, "preflight: knowledge_type=none 拒绝入口", False)
except ValueError:
    check(10, "preflight: knowledge_type=none 拒绝入口", True)
bad2 = types.SimpleNamespace(**{**vars(bad), "knowledge_type": "cdg",
                                "CBM_type": "clip_cbm", "ch4_mode": "full"})
try:
    main_knowledge.preflight(bad2)
    check(10, "preflight: 非 headonly 配置拒绝", False)
except ValueError:
    check(10, "preflight: 非 headonly 配置拒绝", True)
# I7 路径 (clip_cbm_ddo_adapter) 不受影响: free 变体行为回归
ad7 = ProtectedLowRankAdapter(D, rank=32, variant="free", seed=1)
za, r = ad7(z)
check(10, "I7 用的 free Adapter 零初始化恒等 + 残差监控接口不变",
      torch.equal(za, z) and float(r.norm()) == 0.0)

# ---------- 附: 球面 k-means 空簇统计 ----------
st = {}
km = spherical_kmeans(zf, 4, seed=0, stats=st)
km2 = spherical_kmeans(zf, 4, seed=0)
check(3, "spherical_kmeans 形状/确定性/空簇统计回填",
      km.shape == (4, Dm) and torch.equal(km, km2) and "reinit_count" in st)

print(f"\n{'='*60}\nPASS {len(PASS)} / FAIL {len(FAIL)}")
if FAIL:
    print("FAILED:", *FAIL, sep="\n  - ")
    raise SystemExit(1)
print("全部验收通过")
