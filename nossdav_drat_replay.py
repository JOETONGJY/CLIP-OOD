"""Offline DRAT replay. Run from the CLIP-OOD root, no model training.

策略集 (GPT 外审正式实验要求):
  original   S0 原图直传 (无重编码, 成本 = server+net)
  q75        S1 固定 q75 (全方法同一固定规则)
  budget     简单逐图预算匹配 (预测器消费 Q50 探针字节 → 计探针费, 无决策分布开销)
  DRAT       完整 DRAT (Q50 探针 + ridge 字节预测 + 误差校准 + 识别感知; 决策耗时计入)
  DRAT_nc    内部消融: 移除逐图成本预测 (源域均值字节, 无探针; 决策耗时仅 choose)
  DRAT_na    内部消融: 移除识别性能感知 (score = P(on-time))
  DRAT_nk    内部消融: 移除误差分布校准 (factors=1, 点估计可行性)
  DRAT_q     内部消融: 仅 JPEG 质量轴候选 (clean+q*, 无联合 q_r)

公平性: DRAT 族对每个 run 用该方法自己的源域验证精度向量 (acc[j]); original/q75/budget
为方法无关共享策略。决策耗时两种口径 (GPT P0-4): amortized = 批量调用摊销 (ms/图,
计入 DRAT 族延迟); single = 单图单次调用墙钟 (部署单发语义, 实测写入 source json)。

结构: prepare(ds) 加载/拟合/计时 → policy_cells(prep, acc_j, bw, net, dl) 输出逐策略
(选中配置, 成本基线, 决策开销) → replay 与 nossdav_drat_paired.py 共用同一实现。
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path
import numpy as np
from nossdav_drat import fit_cost, predict_cost, choose

ROOT = Path("experiment_results/NOSSDAV2027")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def load_grid(folder, ds, split, names, runs):
    sizes, hits = [], []
    ref = None
    for c in names:
        with np.load(folder / f"{ds}_{split}_{c}.npz", allow_pickle=False) as z:
            identity = np.column_stack((z["labels"], z["orig_bytes"], z["wh"][:, :2]))
            if ref is None:
                ref = identity
            if not np.array_equal(ref, identity):
                raise ValueError(f"unaligned samples {ds}/{split}/{c}")
            ids = list(z["runs"].astype(str))
            if len(ids) != len(set(ids)):
                raise ValueError("duplicate run")
            hits.append(z["correct"][[ids.index(r) for r in runs]])
            sizes.append(z["bytes"].astype(float))
    b = np.column_stack(sizes)
    if not np.isfinite(b).all() or np.any(b <= 0) or not np.array_equal(b[:, 0], ref[:, 1]):
        raise ValueError("invalid encoded sizes")
    return b, ref[:, 2:].astype(float).prod(axis=1), np.stack(hits, axis=-1)


def prepare(ds, out=None):
    """加载条件 npz + 源域拟合 + 决策耗时实测 (amortized 与 single-call)。"""
    base = ROOT / "conditions"
    folder = base / "predictions"
    e3 = read(ROOT / "E3_efficiency/e3_efficiency.json")["datasets"][ds]
    times = {"clean": 0., **e3["jpeg_encode_ms_per_image"],
             **e3.get("jpegres_encode_ms_per_image", {})}
    names = ["clean", "q50", "q75"] + sorted(
        c for c in times if re.fullmatch(r"q\d+(_r\d+)?", c) and c not in ("q50", "q75"))
    enc = np.array([times[c] for c in names], float)
    server = e3["decode_preprocess_ms_per_image"] + e3["inference_ms_per_image_b1"]
    src = read(base / f"{ds}_eval.json")["results"]["heldout_val"]["clean"]
    runs = sorted(r for r, v in src.items() if v["method"] in ("DDO", "DuPo"))
    if any(sum(src[r]["method"] == m for r in runs) != 3 for m in ("DDO", "DuPo")):
        raise ValueError("expected three heads per method")
    val, px, correct = load_grid(folder, ds, "heldout_val", names, runs)

    model = fit_cost(val[:, 1], px, val, clean_idx=0, probe_idx=1)
    acc = correct.mean(axis=1)                       # (runs, K) 每配置源域验证精度 (0-1)
    extra = enc.copy()
    extra[1] = 0                                     # DRAT 选中 q50 时复用探针

    b, px, truth = load_grid(folder, ds, "target_test", names, runs)
    n = len(px)
    i75 = names.index("q75")
    q_idx = np.array([i for i, c in enumerate(names)
                      if c == "clean" or (c.startswith("q") and "_r" not in c)], dtype=np.intp)
    model_q = dict(model, factors=[model["factors"][i] for i in q_idx],
                   clean_idx=int(np.where(q_idx == 0)[0][0]),
                   probe_idx=int(np.where(q_idx == 1)[0][0]))
    model_nk = dict(model, factors=[[1.0] * len(names)] * len(names))
    mean_bytes = val.mean(axis=0)

    # ---- DSJ 外部基线前置 (Deep Selector-JPEG, arXiv:2302.09560 的可复现适配:
    #      逐图质量选择, 感知下限 MS-SSIM≥0.95 (HV 准则), 亮度半分辨率计算;
    #      其学习型选择器以源域验证精度替代 (与本项目各策略同一信息约束)) ----
    ext_qs = [q for q in (30, 45, 60, 75, 90) if f"q{q}" in names]
    ext_idx = np.array([names.index(f"q{q}") for q in ext_qs], dtype=np.intp)
    ext_ok = np.ones((n, len(ext_qs)), dtype=bool)
    ext_client_ms, ext_note = 0.0, "skipped"
    if len(ext_qs) >= 2:
        try:
            from nossdav_common import load_split_list, mssim, jpeg_roundtrip  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415
            paths, _pl = load_split_list(ds, "target_test")
            t0 = time.perf_counter()
            ok_rows = []
            for p in paths:
                orig = Image.open(p).convert("RGB")
                half = (max(11, orig.width // 2), max(11, orig.height // 2))
                lum_o = np.asarray(orig.convert("L").resize(half), dtype=float)
                row = []
                for q in ext_qs:
                    _, enc_img = jpeg_roundtrip(orig, q)
                    lum_e = np.asarray(enc_img.convert("L").resize(half), dtype=float)
                    row.append(mssim(lum_o, lum_e) >= 0.95)
                ok_rows.append(row)
            ext_ok = np.array(ok_rows, dtype=bool)
            ext_client_ms = (time.perf_counter() - t0) * 1000.0 / len(paths)
            ext_note = "per-image MS-SSIM(τ=0.95) 实测"
        except Exception as exc:                               # 合成/缺路径 → 全可行降级
            ext_note = f"fallback all-feasible ({type(exc).__name__})"
    print(f"[drat] {ds}: DSJ 感知下限 {ext_note}, client {ext_client_ms:.2f} ms/图, "
          f"候选 {len(ext_qs)} 档 {ext_qs}", flush=True)

    pred = predict_cost(model, b[:, 1], px, clean_bytes=b[:, 0])
    fixed0 = server + extra + enc[1]

    # 决策耗时两种口径 (GPT P0-4)
    t0 = time.perf_counter()
    _ = choose(model, pred, acc[0], fixed0, 1.0, 200.0)
    t_choose = (time.perf_counter() - t0) * 1000.0
    dt_choose = t_choose / n                         # amortized: choose 摊销
    t0 = time.perf_counter()
    predict_cost(model, b[:, 1], px, clean_bytes=b[:, 0])
    dt_predict = (time.perf_counter() - t0) * 1000.0 / n
    dt_amortized = dt_choose + dt_predict

    one_px, one_probe, one_clean = int(px[0]), float(b[0, 1]), b[0, :1].astype(float)
    t_single = []
    for _ in range(50):
        t0 = time.perf_counter()
        p1 = predict_cost(model, np.array([one_probe]), np.array([one_px]),
                          clean_bytes=one_clean)
        _ = choose(model, p1, acc[0], fixed0, 1.0, 200.0)
        t_single.append((time.perf_counter() - t0) * 1000.0)
    dt_single = float(np.mean(t_single))
    print(f"[drat] {ds}: 决策耗时 amortized {dt_amortized:.4f} ms/图 | "
          f"single-call {dt_single:.3f} ms (50 次均值, N={n})", flush=True)

    if out is not None:
        (out / f"{ds}_source.json").write_text(json.dumps(
            dict(names=names, runs=runs, accuracy=acc.tolist(), model=model,
                 encode_ms=enc.tolist(), server_ms=server,
                 decision_ms_per_image_amortized=dt_amortized,
                 decision_ms_per_image_single_call=dt_single,
                 decision_choose_ms_amortized_total=t_choose,
                 decision_predict_ms_amortized_per_image=dt_predict,
                 n_single_calls=len(t_single))), encoding="utf8")

    return dict(names=names, enc=enc, server=server, extra=extra, src=src, runs=runs,
                acc=acc, model=model, model_q=model_q, model_nk=model_nk,
                pred=pred, b=b, px=px, truth=truth, n=n, i75=i75, q_idx=q_idx,
                mean_bytes=mean_bytes, dt_amortized=dt_amortized,
                dt_choose_only=dt_choose, dt_single=dt_single, val=val,
                ext_qs=ext_qs, ext_idx=ext_idx, ext_ok=ext_ok,
                ext_client_ms=ext_client_ms, ext_note=ext_note)


def policy_cells(prep, j, bw, net, dl):
    """逐策略: tag → (sel (N,) 全局候选索引, 成本基线 (标量或 (K,) 逐配置), 决策开销 ms/图)。"""
    acc_j = prep["acc"][j]
    n = prep["n"]
    names = prep["names"]
    server = prep["server"] + float(net)
    extra, enc = prep["extra"], prep["enc"]
    dt = prep["dt_amortized"]
    dt_choose = prep["dt_choose_only"]

    extra_nc = enc.copy()                            # nc: 无探针复用, Q50 编码全额计费
    fixed_dr = server + extra + enc[1] + dt          # DRAT: 探针 + 终编码 + 决策
    fixed_dr_q = fixed_dr[prep["q_idx"]]
    fixed_budget = server + extra + enc[1]           # budget 消费探针字节 → 计探针
    fixed_nc = server + extra_nc + dt_choose         # nc: 无探针, Q50 等配置全额编码
    estimated = fixed_budget[None, :] + prep["pred"] * .008 / bw
    feasible = estimated <= dl
    budget = np.where(feasible.any(1), np.where(feasible, prep["pred"], -1).argmax(1),
                      prep["pred"].argmin(axis=1))
    i75 = prep["i75"]
    cells = {
        "original": (np.zeros(n, np.intp), server, 0.0),
        "q75": (np.full(n, i75, np.intp), server + enc[i75], 0.0),  # 编码时间计入
        "budget": (budget, fixed_budget, 0.0),
        "DRAT": (choose(prep["model"], prep["pred"], acc_j, fixed_dr, bw, dl),
                 fixed_dr, dt),
        "DRAT_nc": (choose(prep["model_nk"],
                           np.broadcast_to(prep["mean_bytes"], (n, len(names))).copy(),
                           acc_j, fixed_nc, bw, dl), fixed_nc, dt_choose),
        "DRAT_na": (choose(prep["model"], prep["pred"], np.ones(len(names)),
                           fixed_dr, bw, dl), fixed_dr, dt),
        "DRAT_nk": (choose(prep["model_nk"], prep["pred"], acc_j, fixed_dr, bw, dl),
                    fixed_dr, dt),
        "DRAT_q": (choose(prep["model_q"], prep["pred"][:, prep["q_idx"]],
                          acc_j[prep["q_idx"]], fixed_dr_q, bw, dl), fixed_dr_q, dt),
    }
    # ---- ext_DSJ (Adapted DSJ 外部基线): 感知下限 MS-SSIM≥0.95 ∩ 预算可行;
    #      客户端开销 = 逐图 MS-SSIM 计算 (含全部候选重编码+解码), 同 DRAT 探针口径 ----
    if len(prep["ext_qs"]) >= 2:
        e_idx, ext_ok = prep["ext_idx"], prep["ext_ok"]
        est_ext = (server + extra[e_idx])[None, :] + \
            prep["mean_bytes"][e_idx][None, :] * .008 / bw
        ok_m = ext_ok & (est_ext <= dl)
        # 选中候选 → 映射回全局候选索引 (sel 供 b/truth 索引)
        sel_e_global = e_idx[np.where(ok_m, acc_j[e_idx][None, :], -1).argmax(1)]
        sel_e_global = np.where(ok_m.any(1), sel_e_global, 0)   # 回退: clean (全局索引 0)
        # 成本基线: 逐配置数组 (server + 探针 + 该配置的终编码) — replay 循环 sel 索引取值
        base_ext = np.full(len(names), server)
        for li, gi in enumerate(e_idx):
            base_ext[gi] = server + extra[gi] + enc[1]          # 探针 + 终编码
        base_ext[0] = server                                    # clean 回退: 无编码无探针
        cells["ext_DSJ"] = (sel_e_global, base_ext, prep["ext_client_ms"])
    return cells


def replay(ds, out, check):
    prep = prepare(ds, None if check else out)
    if check:
        print(ds, len(prep["names"]), "timed configurations aligned", len(prep["runs"]), "heads")
        return
    names, b, n = prep["names"], prep["b"], prep["n"]
    truth, src, runs = prep["truth"], prep["src"], prep["runs"]
    with (out / f"{ds}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("method run strategy mbps net_ms deadline_ms acc_pct eff_pct miss_pct "
                   "mean_bytes latency_ms p95_ms client_overhead_ms".split())
        for bw in (.5, 1, 2, 5, 10, 20):
            for net in (20, 50):
                for dl in (100, 200, 500, 1000):
                    for j, r in enumerate(runs):
                        cells = policy_cells(prep, j, bw, net, dl)
                        for tag, (sel, cost_base, oh) in cells.items():
                            size = b[np.arange(n), sel]
                            base_sel = cost_base[sel] if np.ndim(cost_base) else cost_base
                            latency = base_sel + size * .008 / bw
                            hit = truth[j, np.arange(n), sel].astype(bool)
                            ok = latency <= dl
                            w.writerow([src[r]["method"], r, tag, bw, net, dl, 100 * hit.mean(),
                                        100 * (hit & ok).mean(), 100 * (~ok).mean(), size.mean(),
                                        latency.mean(), np.percentile(latency, 95), oh])
    np.savetxt(out / f"{ds}_mape.csv",
               (100 * np.abs(prep["pred"] - b) / b).mean(0)[None],
               delimiter=",", header=",".join(names), comments="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["CUB", "PACS", "LADV", "LADA"])
    p.add_argument("--check", action="store_true", help="validate inputs only")
    p.add_argument("--out", type=Path, default=ROOT / "E7_DRAT")
    args = p.parse_args()
    if not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        replay(dataset, args.out, args.check)
