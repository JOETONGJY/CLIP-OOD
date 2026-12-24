"""Offline DRAT replay. Run from the CLIP-OOD root, no model training.

策略集 (GPT 外审正式实验要求):
  original   S0 原图直传 (无重编码, 成本 = server+net)
  q75        S1 固定 q75 (全方法同一固定规则)
  budget     简单逐图预算匹配 (预测器消费 Q50 探针字节 → 计探针费, 无决策分布开销)
  DRAT       完整 DRAT (Q50 探针 + ridge 字节预测 + 误差校准 + 识别感知; 决策耗时实测计入)
  DRAT_nc    内部消融: 移除逐图成本预测 (源域均值字节, 无探针; 决策耗时仅 choose)
  DRAT_na    内部消融: 移除识别性能感知 (score = P(on-time))
  DRAT_nk    内部消融: 移除误差分布校准 (factors=1, 点估计可行性)
  DRAT_q     内部消融: 仅 JPEG 质量轴候选 (clean+q*, 无联合 q_r)

公平性: DRAT 族对每个 run 用该方法自己的源域验证精度向量 (acc[j]); original/q75/budget
为方法无关共享策略。客户端决策耗时 (predict+choose, ms/图) 实测一次并计入全部 DRAT 族。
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


def replay(ds, out, check):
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
    if check:
        load_grid(folder, ds, "target_test", names, runs)
        print(ds, len(names), "timed configurations aligned", len(runs), "heads")
        return

    # ---- 源域拟合 (仅 heldout_val; 目标域标签不进入任何决策路径) ----
    model = fit_cost(val[:, 1], px, val, clean_idx=0, probe_idx=1)
    acc = correct.mean(axis=1)                       # (runs, K) 每配置源域验证精度 (0-1)
    extra = enc.copy()
    extra[1] = 0                                     # DRAT 选中 q50 时复用探针, 不重复编码

    b, px, truth = load_grid(folder, ds, "target_test", names, runs)
    n = len(px)
    i75 = names.index("q75")

    # ---- 候选子集 (DRAT_q 消融: 仅质量轴 clean+q*) ----
    q_idx = np.array([i for i, c in enumerate(names)
                      if c == "clean" or (c.startswith("q") and "_r" not in c)], dtype=np.intp)
    model_q = dict(model, factors=[model["factors"][i] for i in q_idx],
                   clean_idx=int(np.where(q_idx == 0)[0][0]),
                   probe_idx=int(np.where(q_idx == 1)[0][0]))
    model_nk = dict(model, factors=[[1.0] * len(names)] * len(names))
    mean_bytes = val.mean(axis=0)                    # 源域均值字节 (DRAT_nc)

    # ---- 决策耗时实测 (外审清单(7)): choose 与 predict 分开计时, 按策略分别计入 ----
    pred = predict_cost(model, b[:, 1], px, clean_bytes=b[:, 0])
    t0 = time.perf_counter()
    _ = choose(model, pred, acc[0], server + extra + enc[1], 1.0, 200.0)
    t_choose = (time.perf_counter() - t0) * 1000.0
    dt_choose = t_choose / n                         # ms/图 (DRAT_nc 只付这一部分)
    t0 = time.perf_counter()
    predict_cost(model, b[:, 1], px, clean_bytes=b[:, 0])
    dt_predict = (time.perf_counter() - t0) * 1000.0 / n
    dt_client = dt_choose + dt_predict               # DRAT/na/nk/q 的完整决策开销
    print(f"[drat] {ds}: 决策耗时 choose {dt_choose:.4f} + predict {dt_predict:.4f} "
          f"= {dt_client:.4f} ms/图 (N={n})", flush=True)
    (out / f"{ds}_source.json").write_text(json.dumps(
        dict(names=names, runs=runs, accuracy=acc.tolist(), model=model,
             encode_ms=enc.tolist(), server_ms=server,
             decision_ms_per_image=dt_client, decision_choose_ms_per_image=dt_choose,
             decision_predict_ms_per_image=dt_predict)), encoding="utf8")

    strategies = ["original", "q75", "budget", "DRAT",
                  "DRAT_nc", "DRAT_na", "DRAT_nk", "DRAT_q"]

    with (out / f"{ds}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("method run strategy mbps net_ms deadline_ms acc_pct eff_pct miss_pct "
                   "mean_bytes latency_ms p95_ms client_overhead_ms".split())
        for bw in (.5, 1, 2, 5, 10, 20):
            for net in (20, 50):
                # DRAT 族: 探针 + 终编码 + 决策 (choose+predict); budget: 探针 + 终编码 (无决策分布);
                # nc: 无探针无预测, 仅 choose 开销 (审查修正: 各策略开销口径与其信息假设一致)
                fixed_dr = server + net + extra + enc[1] + dt_client
                fixed_dr_q = server + net + extra[q_idx] + enc[1] + dt_client
                fixed_budget = server + net + extra + enc[1]          # budget 消费探针字节 → 计探针
                fixed_nc = server + net + extra + dt_choose           # nc 只付 choose
                estimated = fixed_nc[None, :] + mean_bytes[None, :] * .008 / bw
                for dl in (100, 200, 500, 1000):
                    feasible = estimated <= dl
                    # 预算匹配: 预测字节最大且估计时延达标的配置; 无达标则取预测字节最小 (最快)
                    budget = np.where(feasible.any(1), np.where(feasible, pred, -1).argmax(1),
                                      pred.argmin(axis=1))
                    for j, r in enumerate(runs):
                        acc_j = acc[j]
                        # 方法无关共享策略
                        shared = [("original", np.zeros(n, np.intp), np.full(n, server + net)),
                                  ("q75", np.full(n, i75, np.intp), np.full(n, server + net)),
                                  ("budget", budget, fixed_budget)]
                        # DRAT 族 (逐 run 的 acc[j])
                        drat = [
                            ("DRAT", choose(model, pred, acc_j, fixed_dr, bw, dl), fixed_dr),
                            ("DRAT_nc", choose(dict(model, factors=[[1.0] * len(names)] * len(names)),
                                               np.broadcast_to(mean_bytes, (n, len(names))).copy(),
                                               acc_j, fixed_nc, bw, dl), fixed_nc),
                            ("DRAT_na", choose(model, pred, np.ones(len(names)), fixed_dr, bw, dl),
                             fixed_dr),
                            ("DRAT_nk", choose(model_nk, pred, acc_j, fixed_dr, bw, dl), fixed_dr),
                            ("DRAT_q", choose(model_q, pred[:, q_idx], acc_j[q_idx],
                                              fixed_dr_q, bw, dl), fixed_dr_q),
                        ]
                        oh_map = {"DRAT": dt_client, "DRAT_na": dt_client, "DRAT_nk": dt_client,
                                  "DRAT_q": dt_client, "DRAT_nc": dt_choose}
                        for tag, sel, cost_base in shared + drat:
                            size = b[np.arange(n), sel]
                            base_sel = cost_base[sel] if np.ndim(cost_base) else cost_base
                            latency = base_sel + size * .008 / bw
                            hit = truth[j, np.arange(n), sel].astype(bool)
                            ok = latency <= dl
                            oh = oh_map.get(tag, 0.0)
                            w.writerow([src[r]["method"], r, tag, bw, net, dl, 100 * hit.mean(),
                                        100 * (hit & ok).mean(), 100 * (~ok).mean(), size.mean(),
                                        latency.mean(), np.percentile(latency, 95), oh])
    # MAPE 只输出非 exact 列 (clean/q50 为部署时精确已知, 恒 0 会稀释误差统计; 审查修正)
    non_exact = [i for i, c in enumerate(names) if c not in ("clean", "q50")]
    np.savetxt(out / f"{ds}_mape.csv", (100 * abs(pred - b) / b).mean(0)[non_exact][None],
               delimiter=",", header=",".join(names[i] for i in non_exact), comments="")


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
