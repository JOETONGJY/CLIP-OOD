"""第四章知识模块验收测试 T1-T10 (外审 V2.2.1 实现验收; CPU only, 不消耗 GPU)

T1  参数量精确匹配 (模块级 + Adapter)
T2  前向维度 (B,768) → (B,768)
T3  identity-preserving 初始 (refine W2 零初始化 / Adapter up 零初始化 ⇒ z'=z)
T4  梯度流 (refine / adapter 可训; VTJ a 在一次参数更新后获得非零梯度)
T5  CDG 确定性 (同 seed 同库 / ±对称配对 / 前向确定性)
T6  CDG 后验+检索数学逐位复核
T7  headonly DDO 结构 ([1:] 含 LayerNorm; 正则逐头等权)
T8  checkpoint 往返一致 (含知识库 buffer)
T9  换型接入一致性 (identity 臂初始 z_a=z ⇒ inv/ori 概念激活逐位相等)
T10 state_dict 覆盖知识库 (buffer 键存在 + SHA256 稳定)
"""
import hashlib
import types

import torch

from model.adapter import ProtectedLowRankAdapter
from model.knowledge_modules import (build_knowledge_module, spherical_kmeans,
                                     RefinementMLP, CapacityControlMLP)

PASS, FAIL = [], []


def check(t, name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  OK  " if cond else "  BAD  ") + f"[T{t}] {name}" + (f"  [{detail}]" if detail else ""))


def synth_stats(C=6, r=8, D=768, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(C, D, generator=g)
    means = means / means.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    U = torch.linalg.qr(torch.randn(C, D, r, generator=g))[0]          # 列正交
    L = torch.sort(torch.rand(C, r, generator=g) + 0.1, dim=1, descending=True)[0]
    sigma = torch.rand(C, generator=g) * 0.05 + 0.01
    return {"class_means": means, "lowrank_U": U, "lowrank_L": L, "sigma_c": sigma}


def protos_for(C=6, K=4, D=768, seed=1):
    g = torch.Generator().manual_seed(seed)
    P = torch.randn(C * K, D, generator=g)
    return P / P.norm(dim=-1, keepdim=True).clamp_min(1e-8)


# ---------- T1 参数量 ----------
print("T1 参数量")
D = 768
stats = synth_stats(D=D)
cdg = build_knowledge_module("cdg", dim=D, **stats)
mpg = build_knowledge_module("mpg", dim=D, prototypes=protos_for(D=D))
vtj = build_knowledge_module("vtj", dim=D, visual_prototypes=stats["class_means"],
                             text_embeddings=protos_for(C=6, K=1, D=D, seed=2))
iden = build_knowledge_module("identity", dim=D)
cap = build_knowledge_module("capacity", dim=D)
adp = ProtectedLowRankAdapter(D, rank=32, variant="free", seed=0)
check(1, "CDG 模块参数 = 75,296", cdg.param_count() == 75296, f"{cdg.param_count():,}")
check(1, "MPG 模块参数 = 75,296", mpg.param_count() == 75296, f"{mpg.param_count():,}")
check(1, "VTJ 模块参数 = 75,297", vtj.param_count() == 75297, f"{vtj.param_count():,}")
check(1, "Identity 模块参数 = 0", iden.param_count() == 0, f"{iden.param_count():,}")
check(1, "容量对照参数 = 75,312", cap.param_count() == 75312, f"{cap.param_count():,}")
check(1, "Free Adapter 参数 = 49,152", sum(p.numel() for p in adp.parameters()) == 49152)

# ---------- T2 维度 ----------
print("T2 前向维度")
z = torch.randn(8, D)
z = z / z.norm(dim=-1, keepdim=True)
for nm, m in [("cdg", cdg), ("mpg", mpg), ("vtj", vtj), ("identity", iden), ("capacity", cap)]:
    with torch.no_grad():
        zp, q = m(z)
    check(2, f"{nm} z' {tuple(zp.shape)} q {tuple(q.shape)}",
          zp.shape == (8, D) and q.shape == (8, D))

# ---------- T3 identity-preserving 初始 ----------
print("T3 identity-preserving 初始")
with torch.no_grad():
    q_r = torch.randn(8, D)
    ref = RefinementMLP(D)
    out = ref(z, q_r)
    check(3, "refine W2 零初始化 ⇒ z'=z 逐位", torch.equal(out, z))
    za, r = adp(z)
    check(3, "Adapter up 零初始化 ⇒ z_a=z 逐位", torch.equal(za, z))
    check(3, "Adapter 返回残差范数为 0", float(r.norm()) == 0.0)

# ---------- T4 梯度流 ----------
print("T4 梯度流")
for nm, m in [("cdg", cdg), ("mpg", mpg), ("vtj", vtj), ("capacity", cap)]:
    m.zero_grad()
    zp, _ = m(z)
    zp.pow(2).sum().backward()
    gn = sum(float(p.grad.abs().sum()) for p in m.parameters())
    check(4, f"{nm} 全部参数获得非零梯度", gn > 0, f"|grad|sum={gn:.3e}")
vtj.zero_grad()
opt = torch.optim.SGD(vtj.parameters(), lr=0.1)
zp, _ = vtj(z)
zp.pow(2).sum().backward()
opt.step()
opt.zero_grad()
zp2, _ = vtj(z)
zp2.pow(2).sum().backward()
check(4, "VTJ a 更新一步后获得非零梯度", vtj.a.grad is not None
      and float(vtj.a.grad.abs()) > 0, f"|da|={float(vtj.a.grad.abs()):.3e}")
adp.zero_grad()
za, _ = adp(z)
za.pow(2).sum().backward()
check(4, "Adapter up 初始即获非零梯度 (down 经零 up 链式为零, LoRA 标准性质)",
      float(adp.up.weight.grad.abs().sum()) > 0 and float(adp.down.weight.grad.abs().sum()) == 0)
opt_a = torch.optim.SGD(adp.parameters(), lr=0.1)
opt_a.step()
opt_a.zero_grad()
za2, _ = adp(z)
za2.pow(2).sum().backward()
check(4, "Adapter 一步更新后 up/down 均获非零梯度",
      float(adp.up.weight.grad.abs().sum()) > 0 and float(adp.down.weight.grad.abs().sum()) > 0)

# ---------- T5 CDG 确定性 ----------
print("T5 CDG 确定性")
stats2 = synth_stats(seed=0)
cdg_b = build_knowledge_module("cdg", dim=D, **stats2)
check(5, "同 seed 知识库逐位一致", torch.equal(cdg.P_bank, cdg_b.P_bank))
zstats = {"class_means": torch.zeros(6, D), "lowrank_U": stats["lowrank_U"],
          "lowrank_L": stats["lowrank_L"], "sigma_c": stats["sigma_c"]}
cdg0 = build_knowledge_module("cdg", dim=D, **zstats)
half = cdg0.M // 2
p = cdg0.P_bank.view(6, cdg0.M, D)
anti = (p[:, :half] + p[:, half:]).abs().max()
check(5, "mu=0 时 ±对称配对严格相反 (归一化后仍成立)", float(anti) < 1e-6, f"max|p+ + p-|={float(anti):.2e}")
cdg.eval()
with torch.no_grad():
    z1, _ = cdg(z)
    z2, _ = cdg(z)
check(5, "CDG 前向确定性 (两次逐位一致)", torch.equal(z1, z2))

# ---------- T6 CDG 后验+检索数学复核 ----------
print("T6 CDG 数学复核")
with torch.no_grad():
    zz = torch.randn(4, D)
    zz = zz / zz.norm(dim=-1, keepdim=True)
    q_mod = cdg._knowledge(zz)
    lp = torch.log_softmax(zz @ cdg.mu_hat.T / cdg.tau_s, dim=-1)
    sims = zz @ cdg.P_bank.T / cdg.tau_p
    w = torch.softmax(sims + lp.repeat_interleave(cdg.M, dim=1), dim=-1)
    q_man = w @ cdg.P_bank
    check(6, "后验 (B,C) + 检索 softmax 与手算逐位一致", torch.allclose(q_mod, q_man, atol=1e-6))
    check(6, "无可学习温度参数 (tau_s/tau_p 固定)",
          not any("tau" in n for n, _ in cdg.named_parameters()))

# ---------- 模型级测试 (T7-T10): ViT-B/32 CPU + 合成类/概念集 ----------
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

# ---------- T7 headonly DDO 结构 ----------
print("T7 headonly DDO 结构")
check(7, "classifier[1] 是 LayerNorm (Flatten 后)", isinstance(model.classifier[1], torch.nn.LayerNorm))
check(7, "inv_classifier[1] 是 LayerNorm", isinstance(model.inv_classifier[1], torch.nn.LayerNorm))
check(7, "headonly 双头存在", model.inv_classifier is not None and model.domain_basis is None)

model.__class__ = clip_cbm_knowledge
model.knowledge_setup("identity", adapter_seed=0)


class _Stub(torch.nn.Module):
    def encode_image(self, x):
        return x


model.clip_model = _Stub()
Bz = 8
zf = torch.randn(Bz, Dm)
zf = zf / zf.norm(dim=-1, keepdim=True)
concept, (lo, li), reg = model(zf)
E = model.concept_embeddings
dcp = model.diffs @ E.T
with torch.no_grad():
    man = model.classifier[1:](dcp).abs() + model.inv_classifier[1:](dcp).abs()
check(7, "DDO 正则 = 双头 [1:] 响应逐头等权 (含 LayerNorm)", torch.allclose(reg, man, atol=1e-6))
check(7, "前向返回 concept (B,K) + 双 logits (B,n_cls)",
      concept.shape == (Bz, len(concept_names)) and lo.shape == (Bz, 4) and li.shape == (Bz, 4))

# ---------- T9 换型接入一致性 (identity 初始恒等) ----------
print("T9 换型接入一致性")
with torch.no_grad():
    check(9, "identity + 初始 Adapter ⇒ z_a=z (概念激活一致)",
          torch.allclose(concept, zf @ E.T, atol=1e-6))

# ---------- T8 checkpoint 往返 ----------
print("T8 checkpoint 往返")
sd_ref = {k: v.clone() for k, v in model.state_dict().items()}
with torch.no_grad():
    ref_out = model(zf)[1][1]
for p_ in model.parameters():
    with torch.no_grad():
        p_.add_(torch.randn_like(p_) * 0.01)
with torch.no_grad():
    pert_out = model(zf)[1][1]
model.load_state_dict(sd_ref)
with torch.no_grad():
    back_out = model(zf)[1][1]
check(8, "扰动后输出改变", not torch.allclose(ref_out, pert_out))
check(8, "load_state_dict 后输出逐位恢复", torch.equal(ref_out, back_out))

# ---------- T10 state_dict 覆盖知识库 ----------
print("T10 state_dict 覆盖知识库")
model2 = clip_cbm_subspace(args=args, class_names=class_names, concept_names=concept_names,
                           domain_diffs=diffs, ch4_mode="headonly").to("cpu")
model2.__class__ = clip_cbm_knowledge
model2.knowledge_setup("cdg", knowledge_kwargs={
    "class_means": stats["class_means"][:, :Dm].contiguous(),
    "lowrank_U": stats["lowrank_U"][:, :Dm].contiguous(),
    "lowrank_L": stats["lowrank_L"], "sigma_c": stats["sigma_c"]}, adapter_seed=0)
sd2_keys = list(model2.state_dict().keys())
check(10, "state_dict 含知识库 buffer 键 (cdg 臂)",
      any("knowledge.P_bank" in k for k in sd2_keys))
sha_a = hashlib.sha256(model2.knowledge.P_bank.numpy().tobytes()).hexdigest()
# 独立实例同 bank_seed ⇒ 库逐位一致 (确定性); 换库 seed ⇒ 不同
model3 = clip_cbm_subspace(args=args, class_names=class_names, concept_names=concept_names,
                           domain_diffs=diffs, ch4_mode="headonly").to("cpu")
model3.__class__ = clip_cbm_knowledge
model3.knowledge_setup("cdg", knowledge_kwargs={
    "class_means": stats["class_means"][:, :Dm].contiguous(),
    "lowrank_U": stats["lowrank_U"][:, :Dm].contiguous(),
    "lowrank_L": stats["lowrank_L"], "sigma_c": stats["sigma_c"]}, adapter_seed=0)
sha_b = hashlib.sha256(model3.knowledge.P_bank.numpy().tobytes()).hexdigest()
check(10, "知识库 SHA256 跨实例稳定 (同 seed)", sha_a == sha_b)

# ---------- 附: 球面 k-means 形状与确定性 ----------
km = spherical_kmeans(zf, 4, seed=0)
km2 = spherical_kmeans(zf, 4, seed=0)
check(2, "spherical_kmeans 形状/确定性", km.shape == (4, Dm) and torch.equal(km, km2))

print(f"\n{'='*60}\nPASS {len(PASS)} / FAIL {len(FAIL)}")
if FAIL:
    print("FAILED:", *FAIL, sep="\n  - ")
    raise SystemExit(1)
print("全部验收通过")
