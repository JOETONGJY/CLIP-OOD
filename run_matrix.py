"""实验矩阵驱动 (2026-11-25): 顺序跑一组配置。

  - 以结果 json 的完成状态判定跳过 (status / 完整 epoch / 命令行里出现的每一个配置项), 不只看文件是否存在
  - 成功 = 子进程退出码为 0 且结果完整且配置匹配, 三者缺一即失败
  - 只在显式 --overwrite_run 时才把覆盖开关传给训练入口; 否则同名的不完整 / 不匹配结果会让训练入口
    拒绝启动, 驱动把它记为失败 (不静默覆盖)
  - 矩阵级运行锁 logs/locks/matrix_<name>.lock: 同一个矩阵不允许两个驱动同时跑 (训练入口另有逐 run 的锁)
  - 每个训练的 stdout 写到 experiment_results/<目录>/driver_logs/ (已加入 .gitignore, 不入库)
  - 公共配置与 2026-11-25 之后的全部新实验保持一致: 严格 final 协议 (目标域不参与训练与选模, 仅最终评估一次;
    main_cached 入口在该模式下把目标域特征缓存延迟到最终评估时读入), 固定 epoch 梯度诊断, 不保存模型

用法 (只想看进度时必须加 --dry_run; 2026-11-25 漏加过一次, 同一组 run 被两个进程同时跑):
  python run_matrix.py dose      [--seeds 1 2 3] [--dry_run] [--overwrite_run]
  python run_matrix.py subspace  ...
  python run_matrix.py p1        ...          (P1 以 --target_eval none 训练, 见 RESULTS §3v)
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
sys.path.insert(0, ROOT)
from run_status import RunLock, result_is_complete  # noqa: E402

CLIP = os.path.join(ROOT, "clip_weights", "ViT-L-14.pt")
CA_PRIOR = os.path.join(ROOT, "experiment_results", "CA-Diagnostic", "ca_prior_cub.pt")

# 公共配置: CUB 缓存特征管线, 100 epochs, batch 256, AdamW lr/wd 与历史一致
COMMON = ["--epochs", "100", "--batch_size", "256", "--beta", "0",
          "--lr", "0.0001", "--weight_decay", "0.0001", "--model_selection", "final",
          "--target_eval", "final_only", "--grad_diag", "--no_save_model", "--CLIP_type", CLIP]

DOSE = [(0.0, "dose_a0"), (0.125, "dose_a0p125"), (0.25, "dose_a0p25"), (0.5, "dose_a0p5"),
        (1.0, "dose_a1"), (2.0, "dose_a2"), (4.0, "dose_a4")]
EQUAL = ["--CBM_type", "clip_cbm", "--weight_mode", "none", "--lambda_kl", "0", "--lambda_graph", "0"]
# 第三章入口的公共段 (不含 alpha, 由各配置给出, 避免同一参数出现两次)
CH3 = ["--CBM_type", "clip_cbm", "--lambda_kl", "0.01", "--lambda_graph", "0"]
A1 = ["--alpha", "1.0"]

# ---- DDO-Subspace 正式矩阵 (2026-11-25, 外审确认后的版本) ----
# 各臂的剂量: k=32 的臂初始化正则强度约为完整方向集的 0.44 倍, 需要更高的 alpha 才能覆盖同样的强度范围
SUB_DOSES = {"mean": (0.5, 1.0, 2.0, 4.0), "pca8": (0.5, 1.0, 2.0, 4.0), "pca32": (1.0, 2.0, 4.0, 8.0),
             "rand8": (0.5, 1.0, 2.0, 4.0), "rand32": (1.0, 2.0, 4.0, 8.0), "fullsym": (1.0, 2.0)}
# 外审第三轮 (2026-11-25) 后追加的低剂量 (描述性, 不参与 §3n 的判定配对, 见 RESULTS §3p):
# pca 两臂都在各自最低非零剂量处最好, 不能在剂量覆盖不足时断言任何非零剂量都有害
SUB_POST_HOC = {"pca8": (0.125, 0.25), "pca32": (0.125, 0.25)}
SUB_DIRS = {"mean": ["--ddo_dirs", "mean"],
            "pca8": ["--ddo_dirs", "pca", "--ddo_pca_src", "ln0", "--ddo_k", "8"],
            "pca32": ["--ddo_dirs", "pca", "--ddo_pca_src", "ln0", "--ddo_k", "32"],
            # full_sym: 完整方向集 + 相反数。pca / random 臂相对完整方向集同时改了方向空间、方向分布、
            # 符号分布三个因素, 这一臂只改符号分布
            "fullsym": ["--ddo_dirs", "full_sym"]}
ATAG = {0.125: "0p125", 0.25: "0p25", 0.5: "0p5", 1.0: "1", 2.0: "2", 4.0: "4", 8.0: "8"}

# P1: 划分 (train_core / heldout_val, seed 42) 与验证用的增强特征都在这个缓存里 (cache/ 被 gitignore, 不入库)
AUG_CACHE = os.path.join("cache", "CUB_train_aug.pt")

# ---- Stage 1C 八臂 (2026-11-26, 外审第十轮批准; 预注册 RESULTS §3z, 写于任何 stage1c run 之前) ----
# ε / λ 从统一批次标定 (stage1c_calibration_traincore.py 的输出, 已提交) 里取完整精度值 —— 不手抄数字。
# 方程 (§3z): LD 四个几何臂 = eps_pen (同初始最大类别对惩罚, Identity-H 主口径); ISDA = lam_pen;
# 对照: Identity-H 的梯度配平 eps_grad、ISDA 的梯度配平 lam_grad、Random-Full 与 Language-Full 完全同半径;
# PGD 锚点与 LD-Language-Full ×1 完全同半径 (梯度配平口径与它一致到 4 位小数, 取同半径比较)。
CALIB_JSON = os.path.join(ROOT, "experiment_results", "Stage1C-Radius", "stage1c_calibration_traincore.json")
with open(CALIB_JSON, encoding="utf-8") as _f:
    _CAL = json.load(_f)
LD_ARMS, LD_CTRL = _CAL["arms"], _CAL["controls"]
# 冻结值的钉子 (导入时核对, 防止标定文件被改动后矩阵悄悄变化; 4 位小数来自 §3z 的表)
for _e, _want in (("lang_full", 5.3459), ("rand_full", 5.3395), ("lang32", 5.2849), ("identity", 8.9724)):
    assert abs(LD_ARMS[_e]["anchor"] - _want) < 5e-4, f"标定值漂移: {_e} = {LD_ARMS[_e]['anchor']}, §3z 冻结 {_want}"
assert abs(LD_ARMS["isda"]["anchor"] - 123.4769) < 5e-4 and abs(LD_CTRL["identity_grad"] - 37.3652) < 5e-4 \
    and abs(LD_CTRL["isda_grad"] - 97.3800) < 5e-4 and abs(LD_CTRL["randfull_same"] - LD_ARMS["lang_full"]["anchor"]) == 0.0 \
    and abs(LD_CTRL["pgd"] - LD_ARMS["lang_full"]["anchor"]) == 0.0, "第八臂对照标定值与 §3z 不一致"
MTAG = {"0.5": "x0p5", "1": "x1", "2": "x2"}
MTAG8 = dict(MTAG)
MTAG8.update({"4": "x4", "8": "x8"})
# 八臂共用 P1 的独立划分管线 (与 p1 矩阵完全相同的四个开关), 另加标定来源记录
LD_P1 = ["--target_eval", "none", "--save_head", "--train_subset_cache", AUG_CACHE,
         "--source_val_cache", AUG_CACHE, "--ld_calib", CALIB_JSON]

# ---- 第十一轮 (外审指令; 预注册 RESULTS §3ad, 写于任何扩展/SDB run 之前) ----
# P1 扩展: LD-Language-Full 与 Language-ISDA 各加 4×/8× (锚点 ×4/×8, 2 的幂 → 浮点精确); 其余配置固定。
# P2 的 2×2: Original+DDO 复用 p1 矩阵的七剂量 (21 run, 已完成); SDB+DDO 七剂量; ISDA 沿用统一倍数网格
# {0.5,1,2,4,8}×, SDB 侧用重新标定的锚点 (stage1c_calibration_sdb.json); Original+ISDA 复用 stage1c 的
# x0p5/x1/x2 + 本矩阵的 x4/x8。SDB runs 带 --descriptor_bank (词库身份进可靠性缓存键与结果 json)。
SDB_BANK = "prompts/banks/sdb-204-v1.json"
SDB_CALIB = os.path.join(ROOT, "experiment_results", "Stage1C-Radius", "stage1c_calibration_sdb.json")
with open(SDB_CALIB, encoding="utf-8") as _f:
    _SCAL = json.load(_f)
assert _SCAL["bank"]["bank_sha256"] == "5d98ecba21d015ad04b2a6a2e1b94dd8dcb59dcf02ca2cf8e9ef6e050f59cbb6", \
    "SDB 标定引用的词库身份不对"
assert abs(_SCAL["isda"]["anchor"] - 117.9194) < 5e-4, f"SDB λ_pen 锚点漂移: {_SCAL['isda']['anchor']}"
assert abs(_SCAL["rho_bar_sdb"] - 0.148491) < 5e-6, f"SDB ρ̄_DDO 漂移: {_SCAL['rho_bar_sdb']}"
SDB_P1 = ["--target_eval", "none", "--save_head", "--train_subset_cache", AUG_CACHE,
          "--source_val_cache", AUG_CACHE, "--descriptor_bank", SDB_BANK]


# ---- 第十二轮 P1 (预注册 §3ag): ISDA 的几何对照 + warmup 消融 ----
# 随机帧与 λ 由 s12_freeze_geometry.py 在任何 run 之前冻结 (manifest 已提交); 导入时断言 manifest 与标定一致,
# 防止标定文件被改动后矩阵悄悄变化。随机帧的 sha256 在报告脚本里逐 run 断言 (禁止事后筛选)。
S12_MANIFEST = os.path.join(ROOT, "experiment_results", "Stage1C-Training", "s12_geometry_manifest.json")
with open(S12_MANIFEST, encoding="utf-8") as _f:
    _S12 = json.load(_f)
for _e in ("lang_full", "rand_full", "identity"):
    assert abs(_S12["lambda_pen"][_e] - float(_CAL["calibration"][_e]["lam_pen"])) < 1e-12, \
        f"s12 冻结的 λ_pen 与统一批次标定漂移: {_e}"
assert _S12["all_checks_passed"] is True and len(_S12["cross_check"]) == 6, "s12 几何冻结清单不完整"
S12_MULT = ["0.5", "1", "2", "4", "8"]


def _s12_entries():
    """随机谱 / 各向同性两臂 × 五倍数 + 同 λ 对照 + 三个 warmup 消融 = 15 配置 × 3 seeds。"""
    out = []
    for ell, pfx in (("rand_full", "s12_isda_rand"), ("identity", "s12_isda_ident")):
        for m in S12_MULT:
            out.append(("CUB", f"{pfx}_{MTAG8[m]}",
                        EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", ell,
                                 "--ld_lam", repr(float(_S12["lambda_grid"][ell][m]))] + LD_P1))
        out.append(("CUB", f"{pfx}_samelam4",
                    EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", ell,
                             "--ld_lam", repr(float(_S12["same_lambda"]["value"]))] + LD_P1))
    for tag, ell, key in (("lang_x4_warm20", "lang_full", "lang_full_x4"),
                          ("rand_x8_warm20", "rand_full", "rand_full_x8"),
                          ("ident_x8_warm20", "identity", "identity_x8")):
        out.append(("CUB", f"s12_isda_{tag}",
                    EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", ell,
                             "--ld_lam", repr(float(_S12["warmup"][key])), "--isda_warmup_epochs", "20"] + LD_P1))
    return out


# ---- 第十二轮 P4 (预注册 §3ai): 跨数据集验证 ----
# 每个数据集一个矩阵 (p4_awa2 / p4_ladv / p4_pacs), 便于分批执行; λ 从各自的重标定 JSON 取,
# 不照搬 CUB 数值。每个数据集 24 配置 × 3 seeds = 72 run (DDO 七剂量 + 三几何 × 五倍数 + lang warmup 4×/8×)。
P4_DS = ("AWA2", "LADV", "PACS", "LADA")
P4_MULT = ["0.5", "1", "2", "4", "8"]
P4_ARMS = (("lang", "lang_full", "isda"), ("rand", "rand_full", "isda_rand"), ("ident", "identity", "isda_identity"))


def _p4_calib(ds):
    p = os.path.join(ROOT, "experiment_results", "Stage1C-Radius", f"stage1c_calibration_{ds}.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f), p


def _p4_entries(ds):
    cal, path = _p4_calib(ds)
    assert cal["dataset"] == ds and cal["all_checks_passed"] is True, f"{ds}: 标定文件与数据集不符或未通过自检"
    cache = os.path.join("cache", f"{ds}_train_aug.pt")
    p1 = ["--target_eval", "none", "--save_head", "--train_subset_cache", cache, "--source_val_cache", cache]
    if ds == "PACS":                       # 小数据集沿用 §2c-2b 的协议 (batch 128); 其余数据集 batch 256
        p1 = ["--batch_size", "128"] + p1
    out = [(ds, f"p4_{t}", EQUAL + ["--alpha", str(a)] + p1) for a, t in DOSE]
    for arm, ell, key in P4_ARMS:
        for m in P4_MULT:
            out.append((ds, f"p4_isda_{arm}_{MTAG8[m]}",
                        EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", ell,
                                 "--ld_lam", repr(float(cal["arms"][key]["scan"][m])), "--ld_calib", path] + p1))
    for m in ("4", "8"):
        out.append((ds, f"p4_isda_lang_{MTAG8[m]}_warm20",
                    EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "lang_full",
                             "--ld_lam", repr(float(cal["arms"]["isda"]["scan"][m])),
                             "--isda_warmup_epochs", "20", "--ld_calib", path] + p1))
    return out


def _p4_lada_entries(ds):
    """GLM LADA 精简矩阵 (2026-12-16 任务调整): DDO 七剂量 + Language-ISDA 五强度。
    2026-12-21 补跑 DuPo-Rand 对照: rand 臂五强度 (λ 从 cal.arms.isda_rand.scan, 与 _p4_entries 的 rand 臂同源)
    —— 17 配置 × 3 seeds = 51 run。ident/warmup 臂仍取消。
    其余协议与 _p4_entries 完全一致 (同 EQUAL/DOSE/P1/λ 来源)。"""
    cal, path = _p4_calib(ds)
    assert cal["dataset"] == ds and cal["all_checks_passed"] is True, f"{ds}: 标定文件与数据集不符或未通过自检"
    cache = os.path.join("cache", f"{ds}_train_aug.pt")
    p1 = ["--target_eval", "none", "--save_head", "--train_subset_cache", cache, "--source_val_cache", cache]
    if ds == "PACS":                       # 小数据集沿用 §2c-2b 的协议 (batch 128); 其余数据集 batch 256
        p1 = ["--batch_size", "128"] + p1
    out = [(ds, f"p4_{t}", EQUAL + ["--alpha", str(a)] + p1) for a, t in DOSE]
    for arm, ell, key in (("lang", "lang_full", "isda"), ("rand", "rand_full", "isda_rand")):
        for m in P4_MULT:
            out.append((ds, f"p4_isda_{arm}_{MTAG8[m]}",
                        EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", ell,
                                 "--ld_lam", repr(float(cal["arms"][key]["scan"][m])), "--ld_calib", path] + p1))
    return out


# ---- 第十三轮 Stage 1B (预注册 §3ao): L1/L2 × 偏置 ----
# 新跑两格 × 四强度 × 3 seeds = 24 run; α 从 stage1b_calibration_l2.json 现算 (与 ρ̄_DDO 同初始梯度比)。
S1B_CALIB = os.path.join(ROOT, "experiment_results", "Stage1B-L2", "stage1b_calibration_l2.json")
with open(S1B_CALIB, encoding="utf-8") as _f:
    _S1B = json.load(_f)
assert abs(_S1B["rho_bar_target"] - 0.10492240885893504) < 1e-12 and _S1B["all_checks_passed"] is True, \
    "Stage 1B 的 L2 标定文件与 §3ao 的 ρ̄ 不一致或未通过自检"
S1B_CELLS = {"orig_l2": ("full", "original_l2"), "bf_l2": ("full_bf", "biasfree_l2")}
S1B_MTAG = {"0.5": "0p5", "1": "1", "2": "2", "4": "4"}


def _s1b_entries():
    out = []
    p1 = ["--target_eval", "none", "--save_head", "--train_subset_cache", AUG_CACHE, "--source_val_cache", AUG_CACHE]
    for short, (dirs, key) in S1B_CELLS.items():
        for m, tag in S1B_MTAG.items():
            a = float(_S1B["cells"][key]["scan"][m])
            out.append(("CUB", f"s1b_{short}_a{tag}",
                        EQUAL + ["--alpha", repr(a), "--ddo_dirs", dirs, "--ddo_norm", "l2"] + p1))
    return out


# ---- 第十五轮 P2 (预注册 §3as): 补齐 2×2 的 Bias-Free × L1 格 (12 run) ----
# 等压标定 (stage1b_calibration_bfl1.json): full_bf 等权 L1 在 alpha=1 的初始梯度比恰为 rho_bar
# (0.104922, 逐 seed 0.103993/0.104861/0.105914), 故 1× 的 alpha = 1.0, 网格 = 字面 alpha {0.5,1,2,4},
# 与 DDO-L1 的四剂量逐项同 alpha —— 直接可比。
BFL1_CALIB = os.path.join(ROOT, "experiment_results", "Stage1B-L2", "stage1b_calibration_bfl1.json")
with open(BFL1_CALIB, encoding="utf-8") as _f:
    _BFL1 = json.load(_f)
assert abs(_BFL1["cells"]["biasfree_l1"]["anchor_alpha_1x"] - 1.0) < 1e-12     and abs(_BFL1["rho_bar_target"] - 0.10492240885893504) < 1e-12, "BF-L1 标定与 §3ao 的 rho_bar 不一致"


# ---- 第十六轮 P2 (预注册 §3aw): Centered-L2 (ddo_norm=l2c, 闭式), 4 强度 × 3 seeds = 12 run ----
# 等压标定 (stage1b_calibration_l2c.json): Centered-L2 在 alpha=1 的初始梯度比 0.145274 → 1× 的 alpha = 0.722237。
L2C_CALIB = os.path.join(ROOT, "experiment_results", "Stage1B-L2", "stage1b_calibration_l2c.json")
with open(L2C_CALIB, encoding="utf-8") as _f:
    _L2C = json.load(_f)
assert abs(_L2C["rho_bar_target"] - 0.10492240885893504) < 1e-12     and abs(_L2C["anchor_alpha_1x"] - 0.7222368616165578) < 1e-9 and _L2C["all_checks_passed"],     "Centered-L2 标定与 §3aw 不一致或未通过自检"


# ---- 第十七轮 P1 (预注册 §3ay): DDO-L2 的跨数据集验证, 3 数据集 × 4 强度 × 3 seeds = 36 run ----
# Original-L2 (full 方向集, 含原始偏置处理) + 闭式实现 (--ddo_l2_closed); α 从逐数据集等压标定取;
# 协议复用第十二轮 p4 (划分/缓存/初始化; PACS batch 128)。
P4_L2_MULT = {"0.5": "0p5", "1": "1", "2": "2", "4": "4"}


def _p4_l2_entries(ds):
    p = os.path.join(ROOT, "experiment_results", "Stage1B-L2", f"stage1b_l2_calibration_{ds}.json")
    with open(p, encoding="utf-8") as f:
        cal = json.load(f)
    assert cal["dataset"] == ds and cal["all_checks_passed"] is True, f"{ds}: L2 标定不符或未过自检"
    cache = os.path.join("cache", f"{ds}_train_aug.pt")
    p1 = ["--target_eval", "none", "--save_head", "--train_subset_cache", cache, "--source_val_cache", cache]
    if ds == "PACS":
        p1 = ["--batch_size", "128"] + p1
    out = []
    for m, tag in P4_L2_MULT.items():
        a = float(cal["scan"][m])
        out.append((ds, f"p4_l2_a{tag}",
                    EQUAL + ["--alpha", repr(a), "--ddo_dirs", "full", "--ddo_norm", "l2",
                             "--ddo_l2_closed"] + p1))
    return out


def _s1b_c3_entries():
    out = []
    p1 = ["--target_eval", "none", "--save_head", "--train_subset_cache", AUG_CACHE, "--source_val_cache", AUG_CACHE]
    for m, tag in S1B_MTAG.items():
        a = float(_L2C["scan"][m])
        out.append(("CUB", f"s1b_cen_a{tag}",
                    EQUAL + ["--alpha", repr(a), "--ddo_dirs", "full", "--ddo_norm", "l2c"] + p1))
    return out


def _s1b_c2_entries():
    out = []
    p1 = ["--target_eval", "none", "--save_head", "--train_subset_cache", AUG_CACHE, "--source_val_cache", AUG_CACHE]
    for m, tag in S1B_MTAG.items():
        a = float(_BFL1["cells"]["biasfree_l1"]["scan"][m])
        out.append(("CUB", f"s1b_bf_l1_a{tag}",
                    EQUAL + ["--alpha", repr(a), "--ddo_dirs", "full_bf", "--ddo_norm", "l1"] + p1))
    return out


def _ld_ext_entries():
    out = []
    for m in ("4", "8"):
        out.append(("CUB", f"s1c_langfull_{MTAG8[m]}",
                    EQUAL + ["--alpha", "0", "--ld_mode", "ld", "--ld_ell", "lang_full",
                             "--ld_eps", repr(float(LD_ARMS["lang_full"]["anchor"]) * int(m))] + LD_P1))
        out.append(("CUB", f"s1c_isda_{MTAG8[m]}",
                    EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "lang_full",
                             "--ld_lam", repr(float(LD_ARMS["isda"]["anchor"]) * int(m))] + LD_P1))
    return out


def _sdb22_entries():
    out = []
    for a, tag in DOSE:                                   # tag 已是 dose_a0 形式
        out.append(("CUB", f"sdb_{tag}", EQUAL + ["--alpha", str(a)] + SDB_P1))
    for m in ("0.5", "1", "2", "4", "8"):
        out.append(("CUB", f"sdb_isda_{MTAG8[m]}",
                    EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "lang_full",
                             "--ld_lam", repr(float(_SCAL["isda"]["anchor"]) * float(m)),
                             "--ld_calib", SDB_CALIB] + SDB_P1))
    return out


def _ld_entries():
    out = []
    for ell, tag in (("lang_full", "langfull"), ("rand_full", "randfull"), ("lang32", "lang32"), ("identity", "identity")):
        for m, mt in MTAG.items():
            out.append(("CUB", f"s1c_{tag}_{mt}",
                        EQUAL + ["--alpha", "0", "--ld_mode", "ld", "--ld_ell", ell,
                                 "--ld_eps", repr(float(LD_ARMS[ell]["scan"][m]))] + LD_P1))
    for m, mt in MTAG.items():
        out.append(("CUB", f"s1c_isda_{mt}",
                    EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "lang_full",
                             "--ld_lam", repr(float(LD_ARMS["isda"]["scan"][m]))] + LD_P1))
    out.append(("CUB", "s1c_identity_grad",
                EQUAL + ["--alpha", "0", "--ld_mode", "ld", "--ld_ell", "identity",
                         "--ld_eps", repr(float(LD_CTRL["identity_grad"]))] + LD_P1))
    out.append(("CUB", "s1c_isda_grad",
                EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "lang_full",
                         "--ld_lam", repr(float(LD_CTRL["isda_grad"]))] + LD_P1))
    out.append(("CUB", "s1c_randfull_same",
                EQUAL + ["--alpha", "0", "--ld_mode", "ld", "--ld_ell", "rand_full",
                         "--ld_eps", repr(float(LD_CTRL["randfull_same"]))] + LD_P1))
    # PGD 训练成本高: 首轮只跑标定锚点 (与 LD-Language-Full ×1 完全同半径), PGD-5×1 的两段式训练损失
    out.append(("CUB", "s1c_pgd_x1",
                EQUAL + ["--alpha", "0", "--ld_mode", "pgd", "--ld_ell", "lang_full",
                         "--ld_eps", repr(float(LD_CTRL["pgd"])), "--pgd_steps", "5", "--pgd_restarts", "1"] + LD_P1))
    return out


def _random_dirs(k):
    # 随机标架的种子与训练 seed 配对 (seed 1/2/3 各用一个标架), 同一标架在不同剂量之间保持不变:
    # 这样每个训练 seed 都有配对的随机对照, 同时覆盖三个不同的随机子空间, 而不是只验证一个
    return lambda seed: ["--ddo_dirs", "random", "--ddo_k", str(k), "--ddo_dirs_seed", str(seed)]


def _subspace_entries():
    out = []
    for arm in ("mean", "pca8", "pca32", "rand8", "rand32", "fullsym"):
        dirs = _random_dirs(8 if arm == "rand8" else 32) if arm.startswith("rand") else SUB_DIRS[arm]
        for a in SUB_DOSES[arm]:
            base = EQUAL + ["--alpha", str(a)]
            out.append(("CUB", f"sub_{arm}_a{ATAG[a]}", (lambda s, b=base, d=dirs: b + d(s)) if callable(dirs) else base + dirs))
    for arm, doses in SUB_POST_HOC.items():
        for a in doses:
            out.append(("CUB", f"sub_{arm}_a{ATAG[a]}", EQUAL + ["--alpha", str(a)] + SUB_DIRS[arm]))
    return out


# ---- 机制对照矩阵 (2026-11-25, 外审第三轮; 设计与判定规则预注册于 RESULTS §3p) ----
# projected / residual / split: 分离子空间截断与方向分布重构 (GPT 的分析: PCA 臂的失败可能不是保留了
# 错误的子空间, 而是用等权正交标架替换了原始经验方向分布)。分解在 LN0 后、affine 前, 不重新逐行归一化
MECH_DIRS = {"proj8": ["--ddo_dirs", "projected", "--ddo_k", "8"],
             "proj32": ["--ddo_dirs", "projected", "--ddo_k", "32"],
             "res8": ["--ddo_dirs", "residual", "--ddo_k", "8"],
             "res32": ["--ddo_dirs", "residual", "--ddo_k", "32"],
             "split8": ["--ddo_dirs", "split", "--ddo_k", "8"],
             "split32": ["--ddo_dirs", "split", "--ddo_k", "32"]}
MECH_DOSES = {arm: ((0.5, 1.0, 2.0, 4.0) if arm.endswith("8") else (1.0, 2.0, 4.0, 8.0)) for arm in MECH_DIRS}


# 目录 -> [(dataset, run_tag, 额外参数 或 由 seed 生成额外参数的函数)]
MATRICES = {
    # DDO-Dose: 第三章入口 + 等权 DDO, CUB x 3 seeds x 7 个 alpha
    "dose": ("DDO-Dose", [("CUB", tag, EQUAL + ["--alpha", str(a)]) for a, tag in DOSE]),
    # 与剂量曲线对照的加权变体 (统一评价口径由 final_diag / grad_diag 提供)
    "weights": ("DDO-Dose", [
        ("CUB", "w_rwddo_a1", CH3 + A1 + ["--weight_mode", "prior_residual"]),
        ("CUB", "w_rwfixed_a1", CH3 + A1 + ["--weight_mode", "fixed"]),
        ("CUB", "w_grouped_a1", CH3 + A1 + ["--weight_mode", "prior_residual", "--grouped_weights"]),
        ("CUB", "w_cafixed_a1", CH3 + A1 + ["--weight_mode", "ca_fixed", "--ca_prior_file", CA_PRIOR,
                                             "--ca_beta", "10"]),
    ]),
    # 剂量 x 加权交互: RW-DDO (prior_residual) 在其余三个剂量下 (alpha=1 已在 weights 矩阵里),
    # 与等权 DDO 的同剂量 run 逐 seed 配对
    "weights_dose": ("DDO-Dose", [
        ("CUB", f"w_rwddo_a{t}", CH3 + ["--weight_mode", "prior_residual", "--alpha", str(a)])
        for a, t in [(0.5, "0p5"), (2.0, "2"), (4.0, "4")]]),
    # DDO-Subspace: 5 个子空间臂 x 4 个剂量 + 完整方向集对称化对照 x 2 个剂量 + 外审后追加的低剂量
    # (CUB x 3 seeds = 78 个 run; 其中 66 个为 §3n 预注册集合, 12 个低剂量为 §3p 的描述性补充)。
    # full 的剂量曲线已在 dose 矩阵里。判定口径见 RESULTS.md §3n / §3p
    "subspace": ("DDO-Subspace", _subspace_entries()),
    # 机制对照: projected / residual / split x k in {8,32} x 4 个剂量, CUB x 3 seeds = 72 个 run
    "mechanism": ("DDO-Subspace", [
        ("CUB", f"mech_{arm}_a{ATAG[a]}", EQUAL + ["--alpha", str(a)] + MECH_DIRS[arm])
        for arm in ("proj8", "res8", "split8", "proj32", "res32", "split32") for a in MECH_DOSES[arm]]),
    # Stage 0 机制诊断用的收敛分类头 (主线 B): 只产出模型, 不做任何判定。CE-Only、Full DDO、Mean、Full-Sym、
    # Bias-Free 各在预先确定的剂量下重训并 --save_head (正式矩阵都是 --no_save_model, 没有保存分类头)。
    # 配置与正式矩阵一致 (同 batch / epochs / 协议), 所以精度应与已有的正式结果逐位相同 —— 这本身就是一项核对。
    "stage0": ("DDO-Subspace", [
        ("CUB", "s0_ce_a0", EQUAL + ["--alpha", "0.0", "--save_head"]),
        ("CUB", "s0_full_a1", EQUAL + ["--alpha", "1.0", "--save_head"]),
        ("CUB", "s0_full_a2", EQUAL + ["--alpha", "2.0", "--save_head"]),
        ("CUB", "s0_mean_a1", EQUAL + ["--alpha", "1.0", "--ddo_dirs", "mean", "--save_head"]),
        ("CUB", "s0_mean_a2", EQUAL + ["--alpha", "2.0", "--ddo_dirs", "mean", "--save_head"]),
        ("CUB", "s0_sym_a1", EQUAL + ["--alpha", "1.0", "--ddo_dirs", "full_sym", "--save_head"]),
        ("CUB", "s0_sym_a2", EQUAL + ["--alpha", "2.0", "--ddo_dirs", "full_sym", "--save_head"]),
        ("CUB", "s0_bf_a1", EQUAL + ["--alpha", "1.0", "--ddo_dirs", "full_bf", "--save_head"]),
        ("CUB", "s0_bf_a2", EQUAL + ["--alpha", "2.0", "--ddo_dirs", "full_bf", "--save_head"]),
    ]),
    # Split 的偏置对照 (§3q): bias-free 的 split 对 bias-free 的 full, k in {8,32} x 4 个剂量 x 3 seeds = 48 个 run
    "biasfree": ("DDO-Subspace", [
        ("CUB", f"bf_{arm}_a{ATAG[a]}", EQUAL + ["--alpha", str(a), "--ddo_dirs", dirs, "--ddo_k", str(k)])
        for arm, dirs, k in (("full8", "full_bf", 8), ("split8", "split_bf", 8),
                             ("full32", "full_bf", 32), ("split32", "split_bf", 32))
        for a in ((0.5, 1.0, 2.0, 4.0) if k == 8 else (1.0, 2.0, 4.0, 8.0))]),
    # ---- P1: Stage 0D 独立验证 (2026-11-26, 外审第九轮; 预注册 RESULTS §3v) ----
    # 与 dose 矩阵同样的 7 个剂量 x 3 seeds, 配置相同, 另加: 只用 train_core (4790) 训练; 训练结束后在
    # heldout_val (1200) 上评估干净 + 7 种扰动; --target_eval none (训练期间完全不评估目标域 —— 源域选择
    # 结果提交锁定之后, 才用 --save_head 保存的分类头做事后评估, 见 eval_heads_targets.py)
    "p1": ("Stage0D-Independent", [
        ("CUB", f"p1_{tag}", EQUAL + ["--alpha", str(a), "--target_eval", "none", "--save_head",
                                     "--train_subset_cache", AUG_CACHE, "--source_val_cache", AUG_CACHE])
        for a, tag in DOSE]),
    # Stage 1C 八臂 (预注册 §3z): LD 四个几何臂 × {0.5,1,2}×锚点 + ISDA 扫描 + 4 个固定强度对照 (identity_grad /
    # isda_grad / randfull_same / pgd 锚点)。19 个配置 × 3 seeds = 57 个 run; CE-Only / DDO α=1 / α=2 复用 P1 基线
    # (配置一致性由分析脚本核对)。先跑锚点 (x1) 再跑扫描 (§3z 的顺序), 驱动按完成状态跳过
    "stage1c": ("Stage1C-Training", _ld_entries()),
    # 第十一轮 P1 扩展 (预注册 §3ad): Language-Full 与 ISDA 各加 4×/8× (Original 词库, 锚点不变), 4 配置 × 3 seeds
    "s1c_ext": ("Stage1C-Training", _ld_ext_entries()),
    # 第十一轮 P2 (预注册 §3ad): SDB-204 × {DDO 七剂量, ISDA 五强度}, 12 配置 × 3 seeds = 36 run。
    # Original+DDO 复用 p1 的七剂量; Original+ISDA 复用 stage1c 的 x0p5/x1/x2 + s1c_ext 的 x4/x8
    "sdb22": ("SDB-2x2", _sdb22_entries()),
    # 第十一轮 P3 (预注册 §3ad): ISDA 线性 warmup 消融 —— 在源域选中的 λ (8×) 上加前 20 epoch 线性 warmup,
    # 3 seeds, 与固定 λ 的选中 run 严格配对 (同 seed 同 λ 值)。矩阵在选择锁定 (35d9985) 之后注册, λ 由此冻结
    "s11_warmup": ("Stage1C-Training", [
        ("CUB", "isda_warm_x8",
         EQUAL + ["--alpha", "0", "--ld_mode", "isda", "--ld_ell", "lang_full",
                  "--ld_lam", repr(float(LD_ARMS["isda"]["anchor"]) * 8), "--isda_warmup_epochs", "20"] + LD_P1),
    ]),
    # 第十二轮 P1 (预注册 §3ag): Language-ISDA 的几何对照 —— Random-SpecMatched / Identity-H 各五倍数
    # + 同 λ 对照, 以及三个 warmup 消融。15 配置 × 3 seeds = 45 run; Language 的五倍数复用第十一轮 (不重跑)
    "s12_geom": ("Stage1C-Training", _s12_entries()),
    # 第十二轮 P4 (预注册 §3ai): 三个数据集各自一个矩阵, 每个 24 配置 × 3 seeds = 72 run
    "p4_awa2": ("P4-CrossDataset", _p4_entries("AWA2")),
    "p4_ladv": ("P4-CrossDataset", _p4_entries("LADV")),
    "p4_pacs": ("P4-CrossDataset", _p4_entries("PACS")),
    # 第十三轮 Stage 1B (预注册 §3ao): Original/Bias-Free × L2, 各四强度, 8 配置 × 3 seeds = 24 run
    "stage1b": ("Stage1B-L2", _s1b_entries()),
    # 第十五轮 P2: Bias-Free × L1 (§3ao 2×2 的最后一格), 4 强度 × 3 seeds = 12 run
    "stage1b_c2": ("Stage1B-L2", _s1b_c2_entries()),
    # 第十六轮 P2: Centered-L2 (§3aw), 4 强度 × 3 seeds = 12 run; 闭式路径 (forward 跳过显式响应)
    "stage1b_c3": ("Stage1B-L2", _s1b_c3_entries()),
    # 第十七轮 P1: DDO-L2 跨数据集 (§3ay), 3 数据集 × 4 强度 × 3 seeds = 36 run
    "p4_l2_awa2": ("P4-L2", _p4_l2_entries("AWA2")),
    "p4_l2_ladv": ("P4-L2", _p4_l2_entries("LADV")),
    "p4_l2_pacs": ("P4-L2", _p4_l2_entries("PACS")),
}

# 不带取值的开关: store_true -> True, store_false -> 其 dest 为 False
# 新增任何 store_true/store_false 参数都必须在这里登记, 否则 expected() 会把它当成"缺值的参数"而报错 (导入时自检)
STORE_TRUE = {"--grad_diag": "grad_diag", "--overwrite_run": "overwrite_run", "--grouped_weights": "grouped_weights",
              "--save_head": "save_head", "--ddo_l2_closed": "ddo_l2_closed", "--train_mixup": "train_mixup"}
STORE_FALSE = {"--no_save_model": "save_model"}


def expected(extra, ds=None, seed=None, tag=None):
    """完成判定用的配置: 命令行里出现的每一个参数 (同一参数出现多次时取最后一个, 与 argparse 一致),
    外加 dataset / seed / run_tag。由 run_status.result_is_complete 与结果 json 的 run_config 逐项比对
    (数值按数值比较)。--overwrite_run 由驱动控制、与训练结果无关, 不参与比对。"""
    out, toks = {}, list(extra)
    for i, t in enumerate(toks):
        if t in STORE_TRUE:
            out[STORE_TRUE[t]] = True
        elif t in STORE_FALSE:
            out[STORE_FALSE[t]] = False
        elif t.startswith("--"):
            assert i + 1 < len(toks) and not toks[i + 1].startswith("--"), f"参数 {t} 缺少取值"
            out[t[2:]] = toks[i + 1]
    out.pop("overwrite_run", None)
    if ds is not None:
        out.update(dataset=ds, seed=seed, run_tag=tag)
    return out


def _self_test_expected():
    """导入时的自检。2026-11-25 weights_dose 矩阵曾因 alpha 出现两次而被误判为失败;
    同日外审指出 expected() 只核验少数字段、成功判定不看退出码、epoch 判据对 0/None 不设防。"""
    e = expected(CH3 + A1 + ["--weight_mode", "prior_residual", "--alpha", "2.0"] + COMMON, "CUB", 2, "w_rwddo_a2")
    assert e["alpha"] == "2.0" and e["weight_mode"] == "prior_residual" and e["epochs"] == "100", e
    assert (e["grad_diag"] is True and e["save_model"] is False and e["target_eval"] == "final_only"
            and e["model_selection"] == "final" and e["lr"] == "0.0001" and "overwrite_run" not in e), e
    assert (e["dataset"], e["seed"], e["run_tag"]) == ("CUB", 2, "w_rwddo_a2"), e
    e = expected(EQUAL + ["--alpha", "0.125"] + COMMON)
    assert e["alpha"] == "0.125" and e["weight_mode"] == "none" and e["lambda_kl"] == "0", e
    for name, (out_dir, entries) in MATRICES.items():
        for ds, tag, extra in entries:
            ex = extra(1) if callable(extra) else extra
            assert "alpha" in expected(ex + COMMON), f"矩阵 {name} 的 {tag} 没有 alpha"
    assert len(_subspace_entries()) == 26, len(_subspace_entries())        # 22 预注册 + 4 低剂量配置
    assert len(MATRICES["mechanism"][1]) == 24, len(MATRICES["mechanism"][1])
    assert len(MATRICES["biasfree"][1]) == 16, len(MATRICES["biasfree"][1])       # 4 臂 x 4 剂量
    assert len(MATRICES["stage0"][1]) == 9, len(MATRICES["stage0"][1])
    # P1: 完成判定与实际命令行是同一份 (COMMON + extra)。P1 在 COMMON 之后又给了 --target_eval none, argparse 与
    # expected() 都取最后一个 -> none。(2026-11-26 自检抓到: 此前判定用的是 extra + COMMON, 会拿 final_only 去比对
    # 实际按 none 训练的结果, 21 个 run 全被误判为失败。)
    assert len(MATRICES["p1"][1]) == 7, len(MATRICES["p1"][1])
    e = expected(COMMON + MATRICES["p1"][1][0][2], "CUB", 1, "p1_dose_a0")
    assert (e["target_eval"] == "none" and e["save_head"] is True and e["alpha"] == "0.0" and e["weight_mode"] == "none"
            and e["train_subset_cache"] == AUG_CACHE and e["source_val_cache"] == AUG_CACHE and e["epochs"] == "100"), e
    assert expected(COMMON + MATRICES["p1"][1][4][2])["alpha"] == "1.0"
    # Stage 1C 八臂 (§3z): 19 个配置; LD 臂 alpha=0、eps 取标定值; PGD 臂 steps/restarts 显式给出
    assert len(MATRICES["stage1c"][1]) == 19, len(MATRICES["stage1c"][1])
    n_ld = sum(1 for _, t, _ in MATRICES["stage1c"][1] if "isda" not in t and t != "s1c_pgd_x1")
    assert n_ld == 14, n_ld                                   # 4 几何臂 × 3 强度 + 3 个 LD 对照 (identity_grad/randfull_same 在内)
    e = expected(COMMON + MATRICES["stage1c"][1][0][2], "CUB", 1, "s1c_langfull_x0p5")
    assert (e["ld_mode"] == "ld" and e["ld_ell"] == "lang_full" and float(e["ld_eps"]) == float(repr(float(LD_ARMS["lang_full"]["scan"]["0.5"])))
            and float(e["alpha"]) == 0.0 and e["target_eval"] == "none" and e["save_head"] is True
            and e["train_subset_cache"] == AUG_CACHE and e["source_val_cache"] == AUG_CACHE
            and os.path.normpath(e["ld_calib"]) == os.path.normpath(CALIB_JSON)), e
    e = expected(COMMON + [x for x in MATRICES["stage1c"][1] if x[1] == "s1c_identity_x1"][0][2], "CUB", 1, "s1c_identity_x1")
    assert float(e["ld_eps"]) == float(repr(float(LD_ARMS["identity"]["anchor"]))), e
    e = expected(COMMON + [x for x in MATRICES["stage1c"][1] if x[1] == "s1c_pgd_x1"][0][2], "CUB", 1, "s1c_pgd_x1")
    assert (e["ld_mode"] == "pgd" and e["pgd_steps"] == "5" and e["pgd_restarts"] == "1"
            and float(e["ld_eps"]) == float(repr(float(LD_ARMS["lang_full"]["anchor"])))), e
    e = expected(COMMON + [x for x in MATRICES["stage1c"][1] if x[1] == "s1c_isda_x1"][0][2], "CUB", 1, "s1c_isda_x1")
    assert e["ld_mode"] == "isda" and float(e["ld_lam"]) == float(repr(float(LD_ARMS["isda"]["anchor"]))), e
    # 同半径对照: randfull_same 的 eps 与 langfull x1 完全相同 (逐位)
    e_r = expected(COMMON + [x for x in MATRICES["stage1c"][1] if x[1] == "s1c_randfull_same"][0][2], "CUB", 1, "s1c_randfull_same")
    e_l = expected(COMMON + [x for x in MATRICES["stage1c"][1] if x[1] == "s1c_langfull_x1"][0][2], "CUB", 1, "s1c_langfull_x1")
    assert e_r["ld_eps"] == e_l["ld_eps"] and e_r["ld_ell"] == "rand_full", (e_r, e_l)
    # 第十一轮 (§3ad): 扩展扫描 4 配置; SDB 2×2 = 7 剂量 + 5 ISDA 强度 = 12 配置; SDB runs 带 --descriptor_bank
    assert len(MATRICES["s1c_ext"][1]) == 4, len(MATRICES["s1c_ext"][1])
    e = expected(COMMON + MATRICES["s1c_ext"][1][0][2], "CUB", 1, "s1c_langfull_x4")
    assert (e["ld_mode"] == "ld" and e["ld_ell"] == "lang_full"
            and float(e["ld_eps"]) == float(repr(float(LD_ARMS["lang_full"]["anchor"]) * 4))
            and e["target_eval"] == "none" and e["save_head"] is True), e
    e = expected(COMMON + MATRICES["s1c_ext"][1][3][2], "CUB", 1, "s1c_isda_x8")
    assert e["ld_mode"] == "isda" and float(e["ld_lam"]) == float(repr(float(LD_ARMS["isda"]["anchor"]) * 8)), e
    assert len(MATRICES["sdb22"][1]) == 12, len(MATRICES["sdb22"][1])
    e = expected(COMMON + MATRICES["sdb22"][1][0][2], "CUB", 1, "sdb_dose_a0")
    assert MATRICES["sdb22"][1][0][1] == "sdb_dose_a0"
    assert (e["descriptor_bank"] == SDB_BANK and float(e["alpha"]) == 0.0 and e["weight_mode"] == "none"
            and e["target_eval"] == "none" and e["train_subset_cache"] == AUG_CACHE), e
    e = expected(COMMON + MATRICES["sdb22"][1][7][2], "CUB", 1, "sdb_isda_x0p5")
    assert (e["ld_mode"] == "isda" and e["descriptor_bank"] == SDB_BANK
            and float(e["ld_lam"]) == float(repr(float(_SCAL["isda"]["anchor"]) * 0.5))
            and os.path.normpath(e["ld_calib"]) == os.path.normpath(SDB_CALIB)), e
    e = expected(COMMON + MATRICES["sdb22"][1][11][2], "CUB", 1, "sdb_isda_x8")
    assert float(e["ld_lam"]) == float(repr(float(_SCAL["isda"]["anchor"]) * 8)), e
    # 第十五轮: stage1b_c2 = 4 配置; bf_l1 用字面 alpha (标定锚点恰为 1.0), full_bf + ddo_norm l1
    assert len(MATRICES["stage1b_c2"][1]) == 4, len(MATRICES["stage1b_c2"][1])
    e = expected(COMMON + MATRICES["stage1b_c2"][1][0][2], "CUB", 1, "s1b_bf_l1_a0p5")
    assert (e["ddo_dirs"] == "full_bf" and e["ddo_norm"] == "l1" and float(e["alpha"]) == 0.5
            and e["target_eval"] == "none" and e["save_head"] is True), e
    assert float(expected(COMMON + MATRICES["stage1b_c2"][1][1][2], "CUB", 1, "s1b_bf_l1_a1")["alpha"]) == 1.0
    # 第十六轮: stage1b_c3 = 4 配置; Centered-L2 = ddo_norm l2c + 闭式 + full 方向集, alpha 从标定现算
    assert len(MATRICES["stage1b_c3"][1]) == 4, len(MATRICES["stage1b_c3"][1])
    e = expected(COMMON + MATRICES["stage1b_c3"][1][0][2], "CUB", 1, "s1b_cen_a0p5")
    assert (e["ddo_dirs"] == "full" and e["ddo_norm"] == "l2c" and "ddo_l2_closed" not in e
            and float(e["alpha"]) == float(repr(float(_L2C["scan"]["0.5"])))
            and e["target_eval"] == "none" and e["save_head"] is True), e
    assert float(expected(COMMON + MATRICES["stage1b_c3"][1][2][2], "CUB", 1, "s1b_cen_a2")["alpha"])         == float(repr(float(_L2C["scan"]["2"])))
    # 第十七轮: p4_l2 = 每数据集 4 配置; Original-L2 (full + 偏置) + 闭式 + 逐数据集 alpha; PACS batch 128
    for ds, mtx in (("AWA2", "p4_l2_awa2"), ("LADV", "p4_l2_ladv"), ("PACS", "p4_l2_pacs")):
        assert len(MATRICES[mtx][1]) == 4, (mtx, len(MATRICES[mtx][1]))
        with open(os.path.join(ROOT, "experiment_results", "Stage1B-L2",
                               f"stage1b_l2_calibration_{ds}.json"), encoding="utf-8") as f:
            cal = json.load(f)
        e = expected(COMMON + MATRICES[mtx][1][0][2], ds, 1, MATRICES[mtx][1][0][1])
        assert (e["ddo_dirs"] == "full" and e["ddo_norm"] == "l2" and e["ddo_l2_closed"] is True
                and float(e["alpha"]) == float(repr(float(cal["scan"]["0.5"])))
                and e["target_eval"] == "none" and e["save_head"] is True), e
        if ds == "PACS":
            assert int(e["batch_size"]) == 128, e
    # P3: warmup 矩阵 1 配置 × 3 seeds; λ 与 Original-ISDA 的 x8 逐位相同 (配对对象), warmup=20
    assert len(MATRICES["s11_warmup"][1]) == 1
    e = expected(COMMON + MATRICES["s11_warmup"][1][0][2], "CUB", 1, "isda_warm_x8")
    e8 = expected(COMMON + MATRICES["s1c_ext"][1][3][2], "CUB", 1, "s1c_isda_x8")
    assert (e["ld_lam"] == e8["ld_lam"] and e["isda_warmup_epochs"] == "20"
            and e8.get("isda_warmup_epochs", 0) == 0 and e["ld_calib"] == e8["ld_calib"]), (e, e8)
    # 第十二轮 (§3ag): 15 配置; 同 λ 对照两臂逐位相同且 = Language 4×; 倍数臂取 manifest 冻结值;
    # warmup 与对应固定 λ 逐位配对 (只差 isda_warmup_epochs)
    assert len(MATRICES["s12_geom"][1]) == 15, len(MATRICES["s12_geom"][1])
    by_tag = {t: expected(COMMON + ex, "CUB", 1, t) for _, t, ex in MATRICES["s12_geom"][1]}
    assert (float(by_tag["s12_isda_rand_samelam4"]["ld_lam"]) == float(by_tag["s12_isda_ident_samelam4"]["ld_lam"])
            == float(repr(float(_S12["same_lambda"]["value"])))), by_tag["s12_isda_rand_samelam4"]
    assert float(by_tag["s12_isda_rand_x4"]["ld_lam"]) == float(repr(float(_S12["lambda_grid"]["rand_full"]["4"])))
    assert float(by_tag["s12_isda_ident_x8"]["ld_lam"]) == float(repr(float(_S12["lambda_grid"]["identity"]["8"])))
    e_x4 = expected(COMMON + [x for x in MATRICES["s1c_ext"][1] if x[1] == "s1c_isda_x4"][0][2], "CUB", 1, "s1c_isda_x4")
    assert by_tag["s12_isda_lang_x4_warm20"]["ld_lam"] == e_x4["ld_lam"] \
        and by_tag["s12_isda_lang_x4_warm20"]["isda_warmup_epochs"] == "20" and e_x4.get("isda_warmup_epochs", 0) == 0
    assert by_tag["s12_isda_rand_x8_warm20"]["ld_lam"] == by_tag["s12_isda_rand_x8"]["ld_lam"]
    assert by_tag["s12_isda_ident_x8_warm20"]["ld_lam"] == by_tag["s12_isda_ident_x8"]["ld_lam"]
    assert all(by_tag[t]["ld_mode"] == "isda" and float(by_tag[t]["alpha"]) == 0.0 and by_tag[t]["target_eval"] == "none"
               for t in by_tag)
    # 完成判定: 配置按数值比对; epochs 必须是正整数; 任一项不匹配都不算完成
    base = {"status": "completed", "completed_epochs": 2, "run_config": {
        "epochs": 2, "lambda_kl": 0.0, "alpha": 1.0, "grad_diag": True, "save_model": False, "ddo_k": 8}}
    want = expected(["--epochs", "2", "--lambda_kl", "0", "--alpha", "1.0", "--grad_diag", "--no_save_model",
                     "--ddo_k", "8"])
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.json")

        def verdict(res):
            with open(p, "w", encoding="utf-8") as f:
                json.dump(res, f)
            return result_is_complete(p, want)

        assert verdict(base) is True                                  # 命令行的 "0" 与 json 的 0.0 视为相同
        assert verdict({**base, "completed_epochs": 1}) is False
        assert verdict({**base, "status": "incomplete"}) is False
        assert verdict({**base, "run_config": {**base["run_config"], "ddo_k": 32}}) is False
        assert verdict({"status": "completed", "completed_epochs": 0, "run_config": {"epochs": 0}}) is False
        assert verdict({"status": "completed", "run_config": {}}) is False      # None == None 不算完成



# ---- GLM LADA 补充 (2026-12-16 任务调整): 精简 P4-LADA 矩阵 ----
# DDO 七剂量 + Language-ISDA 五强度; 2026-12-21 补跑 rand 五强度 (ident/warmup/HybridRand 仍取消)。
# 注册放在导入自检之后, 且仅当 LADA 标定文件存在时注册 —— 避免标定缺失时阻塞原有命令的导入。
_LADA_CAL = os.path.join(ROOT, "experiment_results", "Stage1C-Radius", "stage1c_calibration_LADA.json")
if os.path.exists(_LADA_CAL):
    MATRICES["p4_lada"] = ("P4-CrossDataset", _p4_lada_entries("LADA"))
# DDO-L2 (DuPo 表3 补跑, 2026-12-21): 门 = 逐数据集等压标定文件存在
_LADA_L2_CAL = os.path.join(ROOT, "experiment_results", "Stage1B-L2", "stage1b_l2_calibration_LADA.json")
if os.path.exists(_LADA_L2_CAL):
    MATRICES["p4_l2_lada"] = ("P4-L2", _p4_l2_entries("LADA"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix", choices=sorted(MATRICES))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--dry_run", action="store_true", help="只打印每个 run 的配置与完成状态, 不训练、不加锁")
    ap.add_argument("--overwrite_run", action="store_true",
                    help="全部重跑: 不跳过已完成的 run, 并把覆盖开关传给训练入口")
    ap.add_argument("--max_runs", type=int, default=0,
                    help="本次最多新启动的 run 数（0 = 不限）。已完成的按完成状态跳过，不计入上限；"
                         "用于把长矩阵切成多段执行，下次调用自动续跑")
    opt = ap.parse_args()

    out_dir, entries = MATRICES[opt.matrix]
    jobs = []
    for ds, tag, extra in entries:
        for seed in opt.seeds:
            jobs.append((ds, tag, extra(seed) if callable(extra) else extra, seed))

    def path_of(ds, tag, seed):
        return os.path.join(ROOT, "logs", "results", f"{ds}_{tag}_seed{seed}.json")

    print(f"[matrix {opt.matrix}] {len(entries)} 个配置 x {len(opt.seeds)} seeds = {len(jobs)} runs", flush=True)
    if opt.dry_run:
        n_done = 0
        for ds, tag, extra, seed in jobs:
            done = result_is_complete(path_of(ds, tag, seed), expected(COMMON + extra, ds, seed, tag))
            n_done += done
            print(f"  {'[完成] ' if done else '[待跑] '}{ds}_{tag}_seed{seed}: {' '.join(extra)}")
        print(f"已完成 {n_done} / {len(jobs)}", flush=True)
        return

    log_dir = os.path.join(ROOT, "experiment_results", out_dir, "driver_logs")
    os.makedirs(log_dir, exist_ok=True)
    lock = RunLock(os.path.join(ROOT, "logs", "locks", f"matrix_{opt.matrix}.lock"), what=f"实验矩阵 {opt.matrix}")
    try:
        with lock:
            _drive(jobs, opt, log_dir, path_of, lock)
    except RuntimeError as e:
        print(f"{e}\n(只看进度请用 --dry_run)", flush=True)
        sys.exit(2)


def _drive(jobs, opt, log_dir, path_of, lock):
    os.makedirs(log_dir, exist_ok=True)
    t0 = time.time()
    done = skipped = failed = 0
    failures = []
    for i, (ds, tag, extra, seed) in enumerate(jobs):
        lock.heartbeat()
        run_name = f"{ds}_{tag}_seed{seed}"
        path = path_of(ds, tag, seed)
        argv = COMMON + extra                        # 实际执行的命令行; 完成判定必须用同一份 (见下方 expected)
        exp = expected(argv, ds, seed, tag)
        if result_is_complete(path, exp) and not opt.overwrite_run:
            skipped += 1
            print(f"[skip {i + 1}/{len(jobs)}] {run_name}", flush=True)
            continue
        cmd = [PY, "-u", "main_cached.py", "--dataset", ds, "--seed", str(seed), "--run_tag", tag]
        cmd += argv + (["--overwrite_run"] if opt.overwrite_run else [])
        log = os.path.join(log_dir, run_name + ".log")
        print(f"[run  {i + 1}/{len(jobs)}] {run_name}  {time.strftime('%H:%M:%S')}", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                               env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        # 成功必须同时满足: 退出码为 0, 且结果完整并与命令行配置逐项匹配
        ok = r.returncode == 0 and result_is_complete(path, exp)
        if ok:
            done += 1
        else:
            failed += 1
            failures.append(run_name)
        why = "" if ok else (f"exit={r.returncode}" if r.returncode != 0
                             else "exit=0, 但结果不完整或与命令行配置不匹配")
        print(f"       -> {'OK' if ok else 'FAIL ' + why}  (日志 {os.path.relpath(log, ROOT)})", flush=True)
        if getattr(opt, "max_runs", 0) and (done + failed) >= opt.max_runs:
            print(f"[--max_runs {opt.max_runs}] 本次已达到上限, 停止 (下次调用自动续跑)", flush=True)
            break

    print(f"\n新完成 {done} | 跳过 {skipped} | 失败 {failed} | 耗时 {(time.time() - t0) / 60:.1f} 分钟", flush=True)
    if failures:
        print("失败: " + ", ".join(failures), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
