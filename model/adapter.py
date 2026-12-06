"""SRDA+ 受保护低秩适配器 —— 统一实现 (外审 cfcf21a: 主管线与测试共用, 不再两套分叉)。

数学 (§2o 正式集成, 批准结构):
  f_θ(z) = W_up·GELU(W_down·z)    (r=32 首选; W_up 零初始化 ⇒ 初始恒等残差, 行为=原始 SRDA)
  残差三变体 (--adapter):
    free            z̃ = z_inv + f_θ(z_inv)
    q_protected     z̃ = z_inv + (I−QQᵀ)·f_θ(z_inv)
    dual_protected  z̃ = z_inv + (I−QQᵀ−B_s·B_sᵀ)·f_θ(z_inv)
      B_s = 当前前向的实际安全域基 (main_spda 每步 qr(B_adapt−Q过滤)), 第一版 detach (隔离梯度);
      SRDA 本身 (B_adapt/B_safe/γ) 的梯度路径保持不变。
性质 (外审 d1a67d7 修正): 残差保护 ⇒ Qᵀ(z̃−z_inv)=0 且 B_sᵀ(z̃−z_inv)=0 无条件成立;
前置抑制基为 B_safe (训练后) 时 B_sᵀz̃ = B_sᵀz_inv = (1−γ)B_sᵀz 自动成立。
自测: python model/adapter.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


def orth_cols(M):
    """列正交基 (SVD, 相对奇异值阈值; 与 B6/SPDA 诊断同式)。"""
    U, S, _ = torch.linalg.svd(M, full_matrices=False)
    tol = float(S.max()) * 1e-6 if S.numel() else 0.0
    return U[:, S > tol]


class ProtectedLowRankAdapter(nn.Module):
    """受保护低秩 Adapter: free / q_protected / dual_protected (投影基隔离梯度)。

    set_protected_bases(Q) 注入类别保护子空间 (buffer, 隔离梯度);
    forward(z_inv, B_safe=...) 的 B_safe 为当前前向安全域基 (dual 必需; detach 由开关控制)。
    """

    def __init__(self, dim, rank=32, variant="free", seed=0, detach_basis=True):
        super().__init__()
        if variant not in ("free", "q_protected", "dual_protected"):
            raise ValueError(f"未知 adapter variant '{variant}'")
        if rank <= 0:
            raise ValueError("adapter rank 必须 > 0")
        self.variant = variant
        self.rank = int(rank)
        self.detach_basis = bool(detach_basis)
        # 初始化完全隔离于全局随机数 (外审 aab0086 P0: nn.Linear 构造的默认初始化会消耗全局 RNG,
        # 使 Adapter 臂与无 Adapter 臂的数据排列/视图序列错位 —— fork_rng 快照恢复 ⇒ 零净消耗;
        # 专用 generator 保证同 seed 下 Free/Q/Dual 初始化逐位一致)
        with torch.random.fork_rng(devices=[]):
            g = torch.Generator().manual_seed(int(seed))
            self.down = nn.Linear(dim, rank, bias=False)
            self.up = nn.Linear(rank, dim, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.down.weight, std=0.01, generator=g)
                self.up.weight.zero_()
        self.act = nn.GELU()
        self.register_buffer("q_basis", None)        # q/dual 由 set_protected_bases 注入
        self.dims = {"q": 0, "b_safe_dynamic": 0}

    @torch.no_grad()
    def set_protected_bases(self, Q):
        """注入 Q (dim, k), 正交化后作 buffer (隔离梯度)。"""
        Q_ = orth_cols(Q.detach().double())
        self.q_basis = Q_.float()
        self.dims["q"] = int(Q_.size(1))
        return self

    def residual(self, z_inv):
        return self.up(self.act(self.down(z_inv)))

    def project(self, r, B_safe=None):
        """批量残差投影 (r: (B, dim))。q/dual 需 set_protected_bases; dual 需当前前向 B_safe。"""
        if self.variant == "free":
            return r
        if self.q_basis is None:
            raise RuntimeError(f"variant={self.variant} 但未调用 set_protected_bases")
        Q = self.q_basis.to(dtype=r.dtype, device=r.device)
        r = r - (r @ Q) @ Q.T
        if self.variant == "dual_protected":
            if B_safe is None:
                raise RuntimeError("dual_protected 需要当前前向的 B_safe")
            Bs = B_safe.detach() if self.detach_basis else B_safe
            r = r - (r @ Bs) @ Bs.T
        return r

    def forward(self, z_inv, B_safe=None):
        """返回 (z̃, 已投影残差)。第二返回值 = 实际加到 z_inv 上的量 (供残差范数监控,
        dual 下已含 Q/B_s 投影); 未投影的原始 f_θ 输出用 residual() 获取。"""
        r = self.project(self.residual(z_inv), B_safe)
        return z_inv + r, r


def self_test():
    """CPU 自测: 数学性质 + 零初始化恒等 + 实际 backward/step 后参数更新 (外审验收 3/4/5)。"""
    ok = True
    torch.manual_seed(0)

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK  " if cond else "  BAD  ") + name + (f"  [{detail}]" if detail else ""))

    D, k_q, m_b, B_, n = 64, 6, 8, 4, 8
    torch.manual_seed(0)
    Q0 = torch.linalg.qr(torch.randn(D, k_q, dtype=torch.float64), mode='reduced')[0]
    Ba0 = torch.linalg.qr(torch.randn(D, m_b, dtype=torch.float64), mode='reduced')[0]
    Bs0 = torch.linalg.qr(Ba0 - Q0 @ (Q0.T @ Ba0), mode='reduced')[0]     # ⊥ Q 的安全域基
    Qg, Bsg = Q0.float(), Bs0.float()

    for variant in ("free", "q_protected", "dual_protected"):
        ad = ProtectedLowRankAdapter(D, rank=8, variant=variant, seed=0,
                                     detach_basis=True).set_protected_bases(Qg)
        z = torch.randn(B_, D)
        # 零初始化恒等 (验收 2: 初始行为 = 原始 SRDA)
        zt, r = ad(z, B_safe=Bsg)
        check(f"[{variant}] 零初始化恒等", float((zt - z).abs().max().detach()) == 0.0
              and float(r.abs().max().detach()) == 0.0)
        # 非零残差 + 投影正交性 (验收 5)
        with torch.no_grad():
            ad.up.weight.copy_(torch.randn(ad.up.weight.shape) * 0.1)
        zt, r = ad(z, B_safe=Bsg)
        res = zt - z
        q_err = float((Qg.T @ res.T).abs().max())
        if variant == "dual_protected":
            bs_err = float((Bsg.T @ res.T).abs().max())
            check(f"[{variant}] 残差 Q/B_s 分量 = 0", q_err < 1e-5 and bs_err < 1e-5,
                  f"q={q_err:.1e} bs={bs_err:.1e}")
        elif variant == "q_protected":
            check(f"[{variant}] 残差 Q 分量 = 0", q_err < 1e-5, f"q={q_err:.1e}")
        else:
            check(f"[{variant}] free 不投影 (残差=原样)", float((res - r).abs().max()) < 1e-6)

    # 实际 backward/step 后参数更新 (验收 4)
    ad = ProtectedLowRankAdapter(D, rank=8, variant="dual_protected", seed=0,
                                 detach_basis=True).set_protected_bases(Qg)
    opt = torch.optim.AdamW(ad.parameters(), lr=1e-2)
    z = torch.randn(B_, D)
    before = ad.up.weight.detach().clone()
    zt, _ = ad(z, B_safe=Bsg)
    zt.sum().backward()
    opt.step()
    moved = float((ad.up.weight - before).abs().max())
    check("backward+step 后 up.weight 更新", moved > 0, f"|Δ|={moved:.2e}")
    # detach_basis: B_safe 不接收来自投影路径的梯度
    Bsg_grad = Bs0.float().requires_grad_(True)
    zt, _ = ad(z, B_safe=Bsg_grad)
    zt.sum().backward()
    check("detach_basis=True 时 B_safe 无投影路径梯度",
          Bsg_grad.grad is None or float(Bsg_grad.grad.abs().max()) == 0.0)

    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(self_test())
