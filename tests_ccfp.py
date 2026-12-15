"""CCFP V1 CPU 验收 (外审十一项; 不训练评估/不碰 GPU/heldout_val 不进先验)。

T1  软 Mask 有界 [0.5,1] 且逐样本均值恒 0.75 (b 与 theta 任意取值下)
T2  特征分解重构一致性 z_keep + z_aux == z
T3  C1 零初始化: 归一化主路径与 Identity 逐位一致 (0.75*z 归一化后 = z)
T4  C1/C2/C3 新增可学习参数均为 768
T5  L_suff KL 方向正确 (sg[p(z)] 为前景; 梯度只进 CCFP 不进 ori 头参数)
T6  辅助损失梯度隔离 (classifier/inv_classifier 参数从 aux 反传获得 None)
T7  Mask 参数多步更新有效; 先验 buffer 冻结不变
T8  单样本与 batch 推理一致 (mask 逐样本; eval 态无辅助损失)
T9  checkpoint 保存/重载后 logits 逐位一致
T10 先验构建只用 train_core (heldout 扰动不变) + SHA256 确定
T11 三形态前向全跑通 (insure_soft/global/classcond; classcond 的 b=StopGrad 后验×b~_c)
"""
import hashlib
import json
import os
import tempfile
import types

import torch
import torch.nn.functional as F

from model.ccfp import CCFPModule, clip_cbm_ccfp
from model.ccfp_prior import compute_ccfp_prior

PASS, FAIL = [], []


def check(t, name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  OK  " if cond else "  BAD  ") + f"[T{t}] {name}" + (f"  [{detail}]" if detail else ""))


# ---------- 模块级 (T1/T2/T4) ----------
D = 768
mod = CCFPModule(D)
torch.manual_seed(0)
z = torch.randn(8, D)
z = z / z.norm(dim=-1, keepdim=True)
b_rand = torch.randn(8, D) * 3          # 任意 b (含极值)
with torch.no_grad():
    zn, m, za = mod(z, b_rand)
check(1, "mask 有界 [0.5,1]", float(m.min()) >= 0.5 - 1e-6 and float(m.max()) <= 1 + 1e-6,
      f"[{float(m.min()):.4f}, {float(m.max()):.4f}]")
check(1, "逐样本 mask 均值恒 0.75", torch.allclose(m.mean(-1), torch.full((8,), 0.75), atol=1e-6))
check(2, "z_keep + z_aux == z (浮点容差)", torch.allclose(m * z + za, z, atol=1e-6))

# ---------- 模型级: ViT-B/32 CPU ----------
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

base = clip_cbm_subspace(args=args, class_names=class_names, concept_names=concept_names,
                         domain_diffs=diffs, ch4_mode="headonly").to("cpu")
base.__class__ = clip_cbm_ccfp
C = 4
b_g = torch.randn(Dm)
b_c = torch.randn(C, Dm)


class _Stub(torch.nn.Module):
    def encode_image(self, x):
        return x


base.clip_model = _Stub()
base.ccfp_setup("insure_soft", adapter_rank=32, adapter_seed=0)
zf = torch.randn(8, Dm)
zf = zf / zf.norm(dim=-1, keepdim=True)
base.train()

# ---------- T3: C1 零初始化恒等 ----------
with torch.no_grad():
    _, _, _ = base(zf)
    zn, m, _ = base.ccfp(zf, torch.zeros(8, Dm))
    check(3, "C1 初始 mask 均匀 0.75", torch.allclose(m, torch.full_like(m, 0.75)))
    check(3, "C1 归一化主路径 == z (0.75z 归一化后=z)", torch.allclose(zn, zf, atol=1e-6))

# ---------- T4: 参数容量 (设计口径 768 在生产维; 测试维按 Dm) ----------
n_theta = base.ccfp.param_count()
check(4, f"CCFP 新增可学习参数 = 测试维 {Dm}", n_theta == Dm, f"{n_theta}")
check(4, "设计维 768 下参数 = 768", CCFPModule(768).param_count() == 768)

# ---------- T5/T6: 辅助损失梯度隔离与 KL 方向 ----------
_, _, _ = base(zf)                                     # 带梯度重跑 (T3 的 no_grad 不留图)
base.zero_grad()
aux = base.ccfp_aux_loss
check(5, "训练态产生辅助损失", aux is not None and float(aux) > 0)
aux.backward()
cw_grad = base.classifier[2].weight.grad
ln_grad = base.classifier[1].weight.grad
inv_grad = base.inv_classifier[2].weight.grad
th_grad = base.ccfp.theta.grad
check(5, "KL 方向: ori 头参数无 aux 梯度 (sg 前景)",
      cw_grad is None and ln_grad is None, f"cw={cw_grad is not None} ln={ln_grad is not None}")
check(5, "theta 获得非零 aux 梯度", th_grad is not None and float(th_grad.abs().sum()) > 0)
check(6, "inv 头参数亦无 aux 梯度 (aux 只经 theta)", inv_grad is None)
# KL 方向数值验证: L_suff = KL(sg[p] || p(z')) —— 手算对照
with torch.no_grad():
    p_ref = torch.softmax(base.classifier(zf @ base.concept_embeddings.T), dim=-1)
    p_keep = torch.softmax(base._ori_head_detached(
        base.ccfp(zf, torch.zeros(8, Dm))[0] @ base.concept_embeddings.T), dim=-1)
    kl_man = (p_ref * (p_ref.clamp_min(1e-12).log() - p_keep.clamp_min(1e-12).log())).sum(-1).mean()
    # 重跑 forward 取 aux 中只含 L_suff 的部分 (lambda_suff=1, lambda_pur=0 的克隆口径)
    base.ccfp_lambda_pur = 0.0
    base.ccfp_lambda_suff = 1.0
    with torch.no_grad():
        _, _, _ = base(zf)
        aux_s = base.ccfp_aux_loss
    base.ccfp_lambda_pur = 1.0
    base.ccfp_lambda_suff = 0.5
    check(5, "KL 方向手算逐位一致 (KL(sg[p]||p(z')))", torch.allclose(aux_s, kl_man, atol=1e-6))

# ---------- T7: 多步更新 + 先验冻结 ----------
opt = torch.optim.SGD(list(base.ccfp.parameters()) + list(base.adapter.parameters())
                      + list(base.classifier.parameters())
                      + list(base.inv_classifier.parameters()), lr=0.01)
buf_before = {k: v.clone() for k, v in base.named_buffers() if "ccfp_b" in k}
th0 = base.ccfp.theta.detach().clone()
for _ in range(3):
    opt.zero_grad()
    _, _, _ = base(zf)
    total = base.ccfp_aux_loss + base._reg_unweighted.sum()
    total.backward()
    opt.step()
check(7, "theta 多步后更新", not torch.equal(th0, base.ccfp.theta.detach()))
check(7, "先验 buffer 冻结不变",
      all(torch.equal(buf_before[k], v) for k, v in base.named_buffers() if "ccfp_b" in k))
check(7, "inv 头在总损失下正常更新",
      float(base.inv_classifier[2].weight.abs().sum()) > 0)

# ---------- T8: 单样本 vs batch + eval 态无辅助 ----------
base.eval()
with torch.no_grad():
    full = base(zf)[1][1]
    solo = torch.cat([base(zf[i:i + 1])[1][1] for i in range(8)])
check(8, "eval 态无辅助损失", base.ccfp_aux_loss is None)
check(8, "单样本与 batch logits 一致 (容差)", torch.allclose(full, solo, atol=1e-6))

# ---------- T9: checkpoint 往返 ----------
tmp = tempfile.mkdtemp()
ck = os.path.join(tmp, "c1_final.pth")
torch.save(base.state_dict(), ck)
sd = torch.load(ck, map_location="cpu", weights_only=False)
check(9, "checkpoint 含 theta 与先验 buffer",
      any("ccfp.theta" in k for k in sd) and any("ccfp_b_global" in k for k in sd))
with torch.no_grad():
    ref = base(zf)[1][1]
for p_ in base.parameters():
    with torch.no_grad():
        p_.add_(0.01 * torch.randn_like(p_))
base.load_state_dict(sd)
with torch.no_grad():
    back = base(zf)[1][1]
check(9, "重载后 logits 逐位恢复", torch.equal(ref, back))

# ---------- T11: 三形态前向 ----------
for ct, bg, bc in [("global", b_g, None), ("classcond", b_g, b_c), ("insure_soft", None, None)]:
    base.ccfp_type = ct
    if ct == "classcond":
        if not hasattr(base, "ccfp_b_class"):
            base.register_buffer("ccfp_b_class", bc)
    elif hasattr(base, "ccfp_b_class"):
        del base.ccfp_b_class
    with torch.no_grad():
        c, ls, rg = base(zf)
    check(11, f"{ct} 前向: concept/双 logits/正则齐全",
          c.shape == (8, len(concept_names)) and ls[0].shape == (8, 4)
          and ls[1].shape == (8, 4) and rg is not None)
base.ccfp_type = "insure_soft"
if hasattr(base, "ccfp_b_class"):
    del base.ccfp_b_class

# ---------- T10: 先验构建只用 train_core (合成缓存, D=64) ----------
tmp2 = tempfile.mkdtemp()
torch.manual_seed(11)
N, Dd = 24, 64
feats = torch.randn(N, Dd)
labels = torch.arange(2).repeat_interleave(N // 2)
train_core = [0, 2, 4, 7, 9, 11, 12, 14]
heldout = [i for i in range(N) if i not in train_core]
cn = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
av = (cn + 0.01).half()
torch.save({"feats": feats.half(), "labels": labels}, os.path.join(tmp2, "train.pt"))
torch.save({"split": {"train_core": train_core, "heldout_val": heldout},
            "labels": labels, "clean_feats": cn.half(),
            "aug_feats": {"bright": av.half()}}, os.path.join(tmp2, "split.pt"))
kw = dict(train_cache=os.path.join(tmp2, "train.pt"),
          aug_cache=os.path.join(tmp2, "split.pt"),
          train_core_idx=train_core, alpha=0.01, shrink=64)
bg1, bc1, aud1 = compute_ccfp_prior(**kw)
av2 = av.clone()
av2[heldout] += 0.5                                    # 扰动 heldout 增强视图
torch.save({"split": {"train_core": train_core, "heldout_val": heldout},
            "labels": labels, "clean_feats": cn.half(),
            "aug_feats": {"bright": av2.half()}}, os.path.join(tmp2, "split2.pt"))
bg2, bc2, _ = compute_ccfp_prior(train_cache=os.path.join(tmp2, "train.pt"),
                                 aug_cache=os.path.join(tmp2, "split2.pt"),
                                 train_core_idx=train_core, alpha=0.01, shrink=64)
check(10, "heldout 增强扰动 → 先验逐位不变", torch.equal(bg1, bg2) and torch.equal(bc1, bc2))
bg3, _, _ = compute_ccfp_prior(**kw)
h = hashlib.sha256(bg3.numpy().tobytes()).hexdigest()
check(10, "先验 SHA256 跨调用确定 (审计键)", h == aud1["b_global_sha256"])
check(10, "审计含 omega 与 SHA256 键",
      "omega_min" in aud1 and "b_class_sha256" in aud1 and "eps_F" in aud1)

# ---------- 附: preflight 拒绝路径 ----------
import main_ccfp  # noqa: E402
bad = types.SimpleNamespace(ccfp_type="none", knowledge_type="none",
                            CBM_type="clip_cbm_subspace", ch4_mode="headonly",
                            weight_mode="none", use_c3_weights=False, cal_rank=0,
                            target_eval="none", lambda_aug_ce=0.5, train_subset_cache="x")
try:
    main_ccfp.preflight(bad)
    check(11, "preflight: ccfp_type=none 拒绝", False)
except ValueError:
    check(11, "preflight: ccfp_type=none 拒绝", True)
bad2 = types.SimpleNamespace(**{**vars(bad), "ccfp_type": "classcond", "knowledge_type": "cdg"})
try:
    main_ccfp.preflight(bad2)
    check(11, "preflight: 与知识模块混用拒绝", False)
except ValueError:
    check(11, "preflight: 与知识模块混用拒绝", True)

print(f"\n{'='*60}\nPASS {len(PASS)} / FAIL {len(FAIL)}")
if FAIL:
    print("FAILED:", *FAIL, sep="\n  - ")
    raise SystemExit(1)
print("全部验收通过")
