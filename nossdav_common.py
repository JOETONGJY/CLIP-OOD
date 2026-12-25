"""NOSSDAV 2027 Phase 1 共享常量与工具 (协议: experiment_results/NOSSDAV2027/protocol.md v1.1)。

环境: D:/anaconda3/envs/trl4060/python.exe; CLIP 权重显式传本地 clip_weights/ViT-L-14.pt。
条件特征缓存写 cache/nossdav2027/{ds}/, 格式与 cache/{ds}_target_test.pt 一致
(encode_image 原始 fp16 未归一化输出; 归一化在模型 forward 内 float32 做)。
绝不读写/覆写 cache/ 下既有文件。
"""
import hashlib
import io
import json
import os
import sys

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

from PIL import Image  # noqa: E402

CLIP_PATH = os.path.abspath(os.path.join("clip_weights", "ViT-L-14.pt"))
CACHE_DIR = os.path.join("cache", "nossdav2027")
OUT_DIR = os.path.join("experiment_results", "NOSSDAV2027")

SEEDS = [1, 2, 3]
JPEG_QUALITIES = [95, 85, 75, 60, 50, 40, 30, 20, 10]
# Phase 2 密集质量轴 (protocol.md v1.2 P2-B): 与 JPEG_QUALITIES 合成 5 步全网格
DENSE_JPEG_ADDED = [5, 15, 25, 35, 45, 55, 65, 70, 80, 90]
DENSE_JPEG_QUALITIES = sorted(JPEG_QUALITIES + DENSE_JPEG_ADDED)
JOINT_JPEG = [95, 75, 50, 30, 10]
JOINT_RES = [384, 256, 160, 96]
RES_SHORTS = [512, 384, 256, 224, 160, 128, 96, 64, 48]
CORE_METHODS = ["CE-Only", "DDO", "DuPo-L", "DuPo-V", "DuPo"]
EXTRA_METHODS = ["DDO-L2", "DuPo-Rand"]
METHOD_ORDER = CORE_METHODS + EXTRA_METHODS
DATASETS = ["PACS", "CUB"]

SPLITS = ["target_test", "source_test", "heldout_val"]


def condition_names():
    out = ["clean"]
    out += [f"q{q}" for q in JPEG_QUALITIES]
    out += [f"r{s}" for s in RES_SHORTS]
    return out


def dense_jpeg_names():
    return [f"q{q}" for q in DENSE_JPEG_QUALITIES]


def joint_names():
    return [f"q{q}_r{r}" for q in JOINT_JPEG for r in JOINT_RES]


def cond_kind(name):
    """'clean' -> ('clean', None); 'q75' -> ('jpeg', 75); 'r96' -> ('res', 96);
    'q75_r256' -> ('jpegres', (75, 256)) (先降采样再 JPEG, P2-B 联合配置)。"""
    if name == "clean":
        return "clean", None
    if "_r" in name:
        q_part, r_part = name.split("_r", 1)
        if q_part.startswith("q") and q_part[1:].isdigit() and r_part.isdigit():
            return "jpegres", (int(q_part[1:]), int(r_part))
    if name.startswith("q"):
        return "jpeg", int(name[1:])
    if name.startswith("r"):
        return "res", int(name[1:])
    raise ValueError(name)


def jpeg_roundtrip(img, quality):
    """原始 PIL 图像 -> JPEG 编码(固定 4:2:0, 非 progressive) -> 解码。返回 (bytes, RGB PIL)。"""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), subsampling=2, optimize=False, progressive=False)
    data = buf.getvalue()
    return data, Image.open(io.BytesIO(data)).convert("RGB")


def downscale_short(img, target):
    """短边 > target 才降采样(保持宽高比, LANCZOS); 不放大。返回 (img, 是否降采样)。"""
    w, h = img.size
    m = min(w, h)
    if m <= target:
        return img, False
    scale = float(target) / m
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return img.resize((nw, nh), Image.LANCZOS), True


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def tag_of(k):
    s = f"{float(k):g}"
    return s.replace(".", "p")


# ---------------------------------------------------------------- 数据标注

_DATASET_CFG = {
    "PACS": {
        "train": ("data/pacs/photo_train.txt", os.path.join("data", "pacs", "PACS"), 0),
        "source_test": ("data/pacs/photo_test.txt", os.path.join("data", "pacs", "PACS"), 0),
        "target_test": ("data/pacs/art_test.txt", os.path.join("data", "pacs", "PACS"), 0),
    },
    "CUB": {
        "train": ("data/CUB/cub_train.txt", os.path.join("data", "CUB", "CUB_200_2011", "images"), 1),
        "source_test": ("data/CUB/cub_test.txt", os.path.join("data", "CUB", "CUB_200_2011", "images"), 1),
        "target_test": ("data/CUB/cubp_test.txt", os.path.join("data", "CUB", "CUB-200-Painting"), 1),
    },
    # P2-F 扩展: 标签直读 0 基 (lad_V_data.py/lad_A_data.py 均为 int(cls_label) 不减一;
    # 真实性由 load_split_list 对既有缓存的逐位断言裁决)
    "LADV": {
        "train": ("data/LAD_vehicle/train_vehicle.txt", os.path.join("data", "LAD_vehicle", "vehicles"), 0),
        "source_test": ("data/LAD_vehicle/test_vehicle.txt", os.path.join("data", "LAD_vehicle", "vehicles"), 0),
        "target_test": ("data/LAD_vehicle/test_CAD_vehicles.txt", os.path.join("data", "LAD_vehicle", "CAD-vehicles"), 0),
    },
    "LADA": {
        "train": ("data/LAD_animal/train_animal.txt", os.path.join("data", "LAD_animal", "animals"), 0),
        "source_test": ("data/LAD_animal/test_animal.txt", os.path.join("data", "LAD_animal", "animals"), 0),
        "target_test": ("data/LAD_animal/test_sculpture_animals.txt",
                        os.path.join("data", "LAD_animal", "sculpture-animals"), 0),
    },
}


def _read_annos(ds, split):
    """返回 [(相对仓库根的图像路径, 0 基标签)], 顺序 = txt 行序 (= 训练缓存顺序)。"""
    txt, root, one_based = _DATASET_CFG[ds][split]
    out = []
    with open(txt, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            rel, lab = parts[0], int(parts[1]) - one_based
            out.append((os.path.join(root, rel), lab))
    return out


def load_split_list(ds, split):
    """split ∈ {train, source_test, target_test, heldout_val}。
    heldout_val = train_aug 缓存划分, 映射回 train 标注。返回 (paths, labels LongTensor)。
    与既有缓存的标签逐位断言 (防 CUB off-by-one / 顺序错位)。"""
    import torch  # noqa: PLC0415
    if split == "heldout_val":
        annos = _read_annos(ds, "train")
        aug = torch.load(os.path.join("cache", f"{ds}_train_aug.pt"), map_location="cpu", weights_only=False)
        idx = torch.as_tensor(aug["split"]["heldout_val"], dtype=torch.long)
        lab_aug = torch.as_tensor(aug["labels"]).long()[idx]
        paths = [annos[int(i)][0] for i in idx]
        labels = torch.tensor([annos[int(i)][1] for i in idx], dtype=torch.long)
        assert torch.equal(labels, lab_aug), f"{ds} heldout_val 标签与 train_aug 缓存不一致 (顺序/off-by-one)"
        return paths, labels
    annos = _read_annos(ds, split)
    paths = [a[0] for a in annos]
    labels = torch.tensor([a[1] for a in annos], dtype=torch.long)
    ref = {"target_test": f"cache/{ds}_target_test.pt", "source_test": f"cache/{ds}_source_test.pt"}.get(split)
    if ref and os.path.exists(ref):
        lab_ref = torch.load(ref, map_location="cpu")["labels"].long()
        assert len(labels) == len(lab_ref), f"{ds}/{split} 样本数 {len(labels)} != 既有缓存 {len(lab_ref)}"
        assert torch.equal(labels, lab_ref), f"{ds}/{split} 标签与既有缓存不一致 (off-by-one 或顺序错位)"
    return paths, labels


def n_concepts(ds):
    p = {"PACS": "data/pacs/pacs_concepts.txt",
         "CUB": "data/CUB/cub_concepts.txt",
         "LADV": "data/LAD_vehicle/LAD_vehicle_conceptNet_concepts.txt",
         "LADA": "data/LAD_animal/LAD_animal_conceptNet_concepts.txt"}[ds]
    with open(os.path.join(os.path.abspath("."), p), encoding="utf-8") as f:
        return len([x for x in f.read().splitlines() if x.strip()])


# ---------------------------------------------------------------- 论文口径头解析

_EXP = os.path.join("experiment_results")


def _load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _sel(path, key="selection"):
    return _load_json(path)[key]


def _runs(prefix, seeds=SEEDS):
    return [f"{prefix}_seed{s}" for s in seeds]


def resolve_heads(ds):
    """论文口径 (build_ch3_supplement.cell() 同一逻辑, 从 selection json 现场解析强度)。
    返回 {method: {"runs": [run 名 ×3 seeds], "strength": str}}。"""
    heads = {}
    if ds == "CUB":
        s12sel = _sel(os.path.join(_EXP, "Stage1C-Training", "s12_source_selection.json"))
        kd = float(s12sel["ddo"]["R_joint"])
        kl = float(s12sel["language"]["R_joint"])
        heads["CE-Only"] = ("CUB_p1_dose_a0", "α=0")
        heads["DDO"] = (f"CUB_p1_dose_a{tag_of(kd)}", f"α={kd:g}")
        heads["DuPo-L"] = (f"CUB_s1c_isda_x{tag_of(kl)}", f"{kl:g}×")
        # CUB 的 L2: 与 build_ch3_supplement 相同, 由 stage1b_source 曲线 (clean+aug 均值) 取 argmax
        cur = _load_json(os.path.join(_EXP, "Stage1B-L2", "stage1b_source.json"))["curves"]
        scores = {m: (cur["orig_l2"][m] + cur["orig_l2_clean"][m]) / 2 for m in cur["orig_l2"]}
        k2 = float(max(scores, key=lambda m: scores[m]))
        heads["DDO-L2"] = (f"CUB_s1b_orig_l2_a{tag_of(k2)}", f"{k2:g}×")
    else:
        p4sel = _sel(os.path.join(_EXP, "P4-CrossDataset", f"{ds}_source_selection.json"))
        kd = float(p4sel["ddo"]["R_joint"])
        kl = float(p4sel["lang"]["R_joint"])
        k2 = float(_sel(os.path.join(_EXP, "P4-L2", f"p4_l2_{ds}_source_selection.json"))["R_joint"])
        heads["CE-Only"] = (f"{ds}_p4_dose_a0", "α=0")
        heads["DDO"] = (f"{ds}_p4_dose_a{tag_of(kd)}", f"α={kd:g}")
        heads["DuPo-L"] = (f"{ds}_p4_isda_lang_x{tag_of(kl)}", f"{kl:g}×")
        heads["DDO-L2"] = (f"{ds}_p4_l2_a{tag_of(k2)}", f"{k2:g}×")
    vis = float(_sel(os.path.join(_EXP, "VisCov-ISDA", f"source_selection_{ds}.json"))["R_joint"])
    hyb = float(_sel(os.path.join(_EXP, "Hybrid-ISDA", f"source_selection_{ds}.json"))["R_joint"])
    hrd = float(_sel(os.path.join(_EXP, "HybridRand-ISDA", f"source_selection_{ds}.json"))["R_joint"])
    heads["DuPo-V"] = (f"{ds}_viscov_isda_x{tag_of(vis)}", f"{vis:g}×")
    heads["DuPo"] = (f"{ds}_hybrid_isda_x{tag_of(hyb)}", f"{hyb:g}×")
    heads["DuPo-Rand"] = (f"{ds}_hybridrand_isda_x{tag_of(hrd)}", f"{hrd:g}×")
    return {m: {"runs": _runs(tag), "strength": st, "prefix": tag} for m, (tag, st) in heads.items()}


def recorded_target_accs(ds):
    """既有 target_eval json 里的逐 run target_acc (等价性闸门 a 的对照值)。
    返回 {run_name: acc}。"""
    if ds in ("LADV", "LADA"):
        # 通用扫描: 五个目录下含该数据集名的 target_eval json (两种命名顺序都匹配:
        # P4 系为 {ds}_target_eval.json, VisCov/Hybrid 系为 target_eval_{ds}.json), 按 run 名合并
        import glob  # noqa: PLC0415
        out = {}
        seen = set()
        for pat in ("P4-CrossDataset", "P4-L2", "VisCov-ISDA", "Hybrid-ISDA", "HybridRand-ISDA"):
            files = glob.glob(os.path.join(_EXP, pat, f"*{ds}*target_eval*.json")) + \
                glob.glob(os.path.join(_EXP, pat, f"*target_eval*{ds}*.json"))
            for p in sorted(set(files)):
                if p in seen:
                    continue
                seen.add(p)
                for run, v in _load_json(p)["heads"].items():
                    out[run] = float(v["target_acc"])
        return out
    files = {
        "PACS": {
            "CE-Only": "P4-CrossDataset/PACS_target_eval.json",
            "DDO": "P4-CrossDataset/PACS_target_eval.json",
            "DuPo-L": "P4-CrossDataset/PACS_target_eval.json",
            "DDO-L2": "P4-L2/p4_l2_PACS_target_eval.json",
            "DuPo-V": "VisCov-ISDA/target_eval_PACS.json",
            "DuPo-Rand": "HybridRand-ISDA/target_eval_PACS.json",
            "DuPo": "Hybrid-ISDA/target_eval_PACS.json",
        },
        "CUB": {
            "CE-Only": "Stage0D-Independent/p1_target_eval.json",
            "DDO": "Stage0D-Independent/p1_target_eval.json",
            "DuPo-L": "Stage1C-Training/s11_target_eval.json",
            "DDO-L2": "Stage1B-L2/stage1b_target_eval.json",
            "DuPo-V": "VisCov-ISDA/target_eval_CUB.json",
            "DuPo-Rand": "HybridRand-ISDA/target_eval_CUB.json",
            "DuPo": "Hybrid-ISDA/target_eval_CUB.json",
        },
    }[ds]
    out = {}
    for _m, rel in files.items():
        for run, v in _load_json(os.path.join(_EXP, rel))["heads"].items():
            out[run] = float(v["target_acc"])
    return out


def mssim(a, b):
    """MS-SSIM (Wang et al. 2003), 5 尺度 11×11 高斯 (σ=1.5), 输入 2D 亮度 [0,255]。
    numpy 实现 (环境无 scipy); 供 DSJ 外部基线的感知下限使用。"""
    import numpy as np  # noqa: PLC0415
    weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    g1 = np.exp(-np.arange(-5, 6) ** 2 / (2 * 1.5 ** 2))
    g1 = g1 / g1.sum()
    win = np.outer(g1, g1)
    K1, K2, L = 0.01, 0.03, 255.0
    C1, C2 = (K1 * L) ** 2, (K2 * L) ** 2

    def filt(x):
        from numpy.lib.stride_tricks import sliding_window_view
        # 可分离: 行向和列向分别 1D 卷积, 各 pad (win-1)//2 保持输出与输入同尺寸
        pad_c = np.pad(x, ((0, 0), (5, 5)), mode="reflect")       # 列向
        tmp = sliding_window_view(pad_c, 11, axis=1) @ g1         # (H, W)
        pad_r = np.pad(tmp, ((5, 5), (0, 0)), mode="reflect")     # 行向
        return sliding_window_view(pad_r, 11, axis=0) @ g1        # (H, W)

    vals = []
    x, y = a.astype(float), b.astype(float)
    d = min(x.shape)
    max_scale = 1
    while d >= 11 and max_scale < 5:
        max_scale += 1
        d //= 2
    ws = np.array(weights[:max_scale], dtype=float)
    ws = ws / ws.sum()                                # 归一化权重
    for lv in range(max_scale):
        mx, my = filt(x), filt(y)
        sx2 = filt(x * x) - mx ** 2
        sy2 = filt(y * y) - my ** 2
        sxy = filt(x * y) - mx * my
        ssim_map = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sx2 + sy2 + C2))
        cs = (2 * sxy + C2) / (sx2 + sy2 + C2)
        vals.append(cs.mean() ** ws[lv] if lv < max_scale - 1 else ssim_map.mean() ** ws[lv])
        if lv < max_scale - 1:
            h, w = x.shape
            h2, w2 = h - h % 2, w - w % 2
            xe, ye = x[:h2, :w2], y[:h2, :w2]
            x = (xe[::2, ::2] + xe[1::2, ::2] + xe[::2, 1::2] + xe[1::2, 1::2]) / 4.0
            y = (ye[::2, ::2] + ye[1::2, ::2] + ye[::2, 1::2] + ye[1::2, 1::2]) / 4.0
    return float(np.prod(vals))


# 统一口径均值 (unified_main.md, 审计快照; 只用于打印对照, 不作判定)
EXPECTED_UNIFIED = {
    "PACS": {"CE-Only": 85.73, "DDO": 87.27, "DDO-L2": 87.37, "DuPo-L": 87.01,
             "DuPo-V": 87.68, "DuPo-Rand": 87.01, "DuPo": 88.10},
    "CUB": {"CE-Only": 48.46, "DDO": 56.20, "DDO-L2": 56.37, "DuPo-L": 56.73,
            "DuPo-V": 57.23, "DuPo-Rand": 56.79, "DuPo": 57.93},
}
