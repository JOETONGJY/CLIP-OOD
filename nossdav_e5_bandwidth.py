"""E5: 带宽受限的多媒体分析系统模拟 (Phase 1: quality 轴配置)。

场景: Client(可选 JPEG 重编码) -> 网络(传输压缩图像) -> Server(JPEG 解码 -> CLIP -> 概念层 -> 头)。
计时模型: T_total = t_enc(Q) + 8*bytes_i/BW + T_net + t_decode + t_preprocess + t_inference。
  - t_enc / t_decode+preprocess / t_inference 来自 E3 实测 (nossdav_e3_efficiency.py);
  - 8*bytes_i/BW 与 T_net 为模型估算, 与实测项分开报告。

策略 (全部方法共享同一候选配置集; Phase 1 = clean + q95..q10, Phase 2 可扩密集/联合轴):
  S0     固定高质量: 每图上传原图 (clean, 成本 = 原图盘上字节);
  S1     固定规则: 全方法固定 q75 (与 S0 同为共用规则基线);
  S2     源域验证集策略: 在 heldout_val 上建立 配置->(验证均值KB, 验证acc) 映射, 在给定
         (BW, deadline) 下选估计时延<=deadline 且验证 acc 最高的配置, 锁定后用于目标域
         (体积估计用验证集均值字节, 不接触目标域标签);
  S3     源域 P95 字节保守策略 (P2-D): 估计时延用源域 P95 字节, 可行集内取验证 acc 最高;
         无可行集回退最低平均字节配置 (fallback 列标记);
  S4     源域有效成功率最大化 (P2-D): 在 heldout_val 逐图估计 P(correct ∧ ≤deadline),
         取最大者; 全零回退最低字节配置 (fallback 列标记);
  Oracle 目标域逐配置选最优 (事后上限, 与可部署策略分列)。

指标: acc / 平均KB / mean,P95 时延 / Deadline Miss Rate / Accuracy under Deadline
     (有效识别成功率 = 正确 且 时延<=deadline, 超时样本计入分母)。

输出: E5_bandwidth_system/{e5_results.csv, e5_summary.md, e5_s2_locks.json}

用法: python nossdav_e5_bandwidth.py [--datasets PACS CUB] [--net_ms 20 50]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from nossdav_common import DATASETS, METHOD_ORDER, JPEG_QUALITIES, OUT_DIR  # noqa: E402

TAB = os.path.join(OUT_DIR, "tables")
E3 = os.path.join(OUT_DIR, "E3_efficiency", "e3_efficiency.json")
OUT = os.path.join(OUT_DIR, "E5_bandwidth_system")
BW_MBPS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
DEADLINES_MS = [100, 200, 500, 1000]
S1_COND = "q75"


def e3_timings(ds):
    """按数据集取 E3 分层计时: JPEG 编码逐质量 (+P2-B 联合配置实测) / 解码+预处理 / 推理 b1。
    clean 配置客户端直传原图, 无重编码, 编码耗时记 0。"""
    d = json.load(open(E3, encoding="utf-8"))
    dd = d["datasets"][ds]
    enc = {"clean": 0.0, **dd["jpeg_encode_ms_per_image"]}
    enc.update(dd.get("jpegres_encode_ms_per_image", {}))
    return enc, dd["decode_preprocess_ms_per_image"], dd["inference_ms_per_image_b1"]


def load_pred(ds, split, cond):
    p = os.path.join(OUT_DIR, "conditions", "predictions", f"{ds}_{split}_{cond}.npz")
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def val_curve(ds):
    """heldout_val 上每方法每配置 (均值KB, P95 KB, 3-seed acc)。"""
    ej = json.load(open(os.path.join(OUT_DIR, "conditions", f"{ds}_eval.json"), encoding="utf-8"))
    hv = ej["results"]["heldout_val"]
    out = {}
    for cond in hv:
        z = load_pred(ds, "heldout_val", cond)
        kb_mean = float(z["bytes"].mean() / 1024) if z is not None else None
        kb_p95 = float(np.percentile(z["bytes"], 95) / 1024) if z is not None else None
        for m in METHOD_ORDER:
            accs = [hv[cond][r]["acc"] for r in sorted(hv[cond]) if hv[cond][r]["method"] == m]
            out.setdefault(m, {})[cond] = {"val_acc": float(np.mean(accs)), "val_kb": kb_mean,
                                           "val_kb_p95": kb_p95}
    return out


def simulate(cond, bytes_arr, correct, t_enc_ms, fixed_ms, bw_mbps, deadline_ms):
    """返回该配置在给定带宽/截止下的逐图时延与指标。bytes/latency 模型为估算, 计算项为实测。"""
    up_ms = 8.0 * bytes_arr / (bw_mbps * 1e6) * 1000.0
    total = t_enc_ms + up_ms + fixed_ms
    miss = total > deadline_ms
    ok = correct.astype(bool) & (~miss)
    return {
        "acc": 100.0 * float(correct.mean()),
        "mean_kb": float(bytes_arr.mean() / 1024),
        "lat_mean_ms": float(total.mean()),
        "lat_p95_ms": float(np.percentile(total, 95)),
        "miss_rate": float(miss.mean()),
        "eff_acc": 100.0 * float(ok.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--net_ms", type=float, nargs="*", default=[20.0, 50.0])
    a = ap.parse_args()
    if not os.path.exists(E3):
        print(f"[拒绝] 缺 {E3} — 先运行 nossdav_e3_efficiency.py")
        return 2
    os.makedirs(OUT, exist_ok=True)

    all_rows = ["dataset,method,strategy,bw_mbps,net_ms,deadline_ms,cond,acc,mean_kb,"
                "lat_mean_ms,lat_p95_ms,miss_rate,eff_acc,fallback"]
    locks = {}
    for ds in a.datasets:
        p = os.path.join(TAB, f"{ds}_e1_summary.json")
        if not os.path.exists(p):
            print(f"[skip] {p} 不存在")
            continue
        enc_ms, dec_pre_ms, infer_ms = e3_timings(ds)
        fixed_ms = dec_pre_ms + infer_ms          # 服务器侧固定计算 (实测); 上传与网络时延为估算
        vc = val_curve(ds)
        conds = ["clean"] + [f"q{q}" for q in JPEG_QUALITIES]
        # Phase 2: 联合配置建成即纳入候选集 (字节语义)
        from nossdav_common import joint_names  # noqa: PLC0415
        for jn in joint_names():
            if load_pred(ds, "target_test", jn) is not None:
                conds.append(jn)
        conds = [c for c in conds if load_pred(ds, "target_test", c) is not None]
        npzs = {c: load_pred(ds, "target_test", c) for c in conds}
        if any(npzs[c] is None for c in conds):
            print(f"[missing] {ds} 目标域 predictions 不全")
            return 3
        # 各方法的逐图正确矩阵按 run 对齐 (correct[run_idx, N]); 3 seeds 均值在各指标上先逐 seed 算再平均
        name_to_i = {str(r): i for i, r in enumerate(npzs["clean"]["runs"])}
        ej = json.load(open(os.path.join(OUT_DIR, "conditions", f"{ds}_eval.json"), encoding="utf-8"))
        seed_of = lambda r: int(r.rsplit("seed", 1)[1])
        runs_m = {m: sorted([r for r in ej["results"]["target_test"]["clean"]
                             if ej["results"]["target_test"]["clean"][r]["method"] == m], key=seed_of)
                  for m in METHOD_ORDER}

        def per_seed_metrics(m, cond, bw, net, dl):
            z = npzs[cond]
            b = z["bytes"]
            outs = []
            for r in runs_m[m]:
                corr = z["correct"][name_to_i[r]]
                outs.append(simulate(cond, b, corr, enc_ms[cond], net + fixed_ms, bw, dl))
            keys = outs[0].keys()
            return {k: float(np.mean([o[k] for o in outs])) for k in keys}

        def byte_conds(cs):
            """有真实字节语义的配置 (clean + q*); r* 分辨率条件 Phase 1 不计费 (-1)。"""
            return [c for c in cs if c == "clean" or c.startswith("q")]

        def choose_s34(m, bw, net, dl):
            """P2-D: S3 (源域 P95 字节保守可行 + 最高 val acc) 与 S4 (源域逐图估计
            P(correct ∧ ≤deadline) 最大化)。返回 (s3c, s3fb, s4c, s4fb, lowc),
            fb=True 表示无可行集已回退最低字节配置 lowc。"""
            cand3, cand4, lowest = [], [], (None, None)
            for cond in byte_conds(conds):
                v = vc[m].get(cond)
                if v is None or not v.get("val_kb") or v["val_kb"] <= 0:
                    continue
                if lowest[0] is None or v["val_kb"] < lowest[1]:
                    lowest = (cond, v["val_kb"])
                est_p95 = enc_ms[cond] + 8.0 * (v["val_kb_p95"] * 1024) / (bw * 1e6) * 1000.0 + net + fixed_ms
                if est_p95 <= dl:
                    cand3.append((v["val_acc"], -v["val_kb"], cond))
                z = load_pred(ds, "heldout_val", cond)
                want = set(runs_m[m])
                rows = [i for i, r in enumerate([str(x) for x in z["runs"]]) if str(r) in want]
                if rows:
                    corr = z["correct"][rows].astype(np.float32).mean(axis=0)
                    lat = enc_ms[cond] + 8.0 * z["bytes"] / (bw * 1e6) * 1000.0 + net + fixed_ms
                    p = float(np.mean((corr > 0.5) & (lat <= dl)))
                    cand4.append((p, -v["val_kb"], cond))
            c3 = max(cand3, default=None)
            c4 = max(cand4, default=None)
            s3c = c3[2] if c3 is not None else lowest[0]
            s4c = c4[2] if (c4 and c4[0] > 0) else lowest[0]
            return (s3c, c3 is None, s4c, not (c4 and c4[0] > 0), lowest[0])

        for net in a.net_ms:
            for bw in BW_MBPS:
                for dl in DEADLINES_MS:
                    for m in METHOD_ORDER:
                        # S0 / S1
                        rows_s = []
                        for strat, cond in (("S0", "clean"), ("S1", S1_COND)):
                            mt = per_seed_metrics(m, cond, bw, net, dl)
                            rows_s.append((strat, cond, mt, False))
                        # S2: 源域验证集选配置
                        cands = []
                        for cond in byte_conds(conds):
                            v = vc[m][cond]
                            if not v.get("val_kb") or v["val_kb"] <= 0:
                                continue
                            est = enc_ms[cond] + 8.0 * (v["val_kb"] * 1024) / (bw * 1e6) * 1000.0 + net + fixed_ms
                            if est <= dl:
                                cands.append((v["val_acc"], -v["val_kb"], cond))
                        if cands:
                            cond_s2 = max(cands)[2]
                            mt = per_seed_metrics(m, cond_s2, bw, net, dl)
                            rows_s.append(("S2", cond_s2, mt, False))
                            locks.setdefault(f"S2/{ds}/{m}/{bw:g}mbps/{net:g}ms/{dl}ms", cond_s2)
                        else:
                            rows_s.append(("S2", "infeasible", None, False))
                        # S3 / S4 (P2-D)
                        s3c, s3fb, s4c, s4fb, lowc = choose_s34(m, bw, net, dl)
                        for strat, cond, fb in (("S3", s3c, s3fb), ("S4", s4c, s4fb)):
                            if cond is None:
                                rows_s.append((strat, "infeasible", None, fb))
                                continue
                            mt = per_seed_metrics(m, cond, bw, net, dl)
                            rows_s.append((strat, cond, mt, fb))
                            locks.setdefault(f"{strat}/{ds}/{m}/{bw:g}mbps/{net:g}ms/{dl}ms", cond)
                        locks.setdefault(f"fallback_minbytes/{ds}/{m}", lowc)
                        # Oracle: 目标域逐配置选最优 eff_acc (上限)
                        best = None
                        for cond in conds:
                            mt = per_seed_metrics(m, cond, bw, net, dl)
                            if best is None or mt["eff_acc"] > best[2]["eff_acc"]:
                                best = ("Oracle", cond, mt, False)
                        rows_s.append(best)
                        for strat, cond, mt, fb in rows_s:
                            if mt is None:
                                all_rows.append(f"{ds},{m},{strat},{bw:g},{net:g},{dl},infeasible,NA,NA,NA,NA,NA,NA,NA")
                                continue
                            all_rows.append(
                                f"{ds},{m},{strat},{bw:g},{net:g},{dl},{cond},{mt['acc']:.2f},"
                                f"{mt['mean_kb']:.2f},{mt['lat_mean_ms']:.1f},{mt['lat_p95_ms']:.1f},"
                                f"{mt['miss_rate']:.4f},{mt['eff_acc']:.2f},{int(bool(fb))}")
        print(f"[e5] {ds} 模拟完成")

    with open(os.path.join(OUT, "e5_results.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(all_rows) + "\n")
    with open(os.path.join(OUT, "e5_s2_locks.json"), "w", encoding="utf-8") as f:
        json.dump(locks, f, ensure_ascii=False, indent=1)

    # ---- 汇总 md: DuPo vs DDO vs CE, bw=1 与 5, net=第一个 (逐数据集) ----
    net0 = a.net_ms[0]
    md = [f"# E5 带宽受限系统 — 有效识别成功率 (%) (net={net0:g} ms; 完整结果见 e5_results.csv)", "",
          "有效识别成功率 = (预测正确 且 端到端时延≤deadline) / 全部样本; 超时不剔除。",
          "S3=源域P95字节保守策略, S4=源域有效成功率最大化策略; fallback=1 表示该策略无可行集, 回退最低字节配置。", ""]
    for ds in a.datasets:
        md.append(f"## {ds}")
        md.append("")
        for bw in (1.0, 5.0):
            for dl in DEADLINES_MS:
                md.append(f"## BW={bw:g} Mbps, deadline={dl} ms")
                md.append("")
                md.append("| Method | S0 eff | S1 eff | S2 cond/eff | S3 cond/eff | S4 cond/eff | Oracle cond | Oracle eff |")
                md.append("|---|---|---|---|---|---|---|---|")
                for m in METHOD_ORDER:
                    cells = {}
                    for strat in ("S0", "S1", "S2", "S3", "S4", "Oracle"):
                        for line in all_rows[1:]:
                            parts = line.split(",")
                            if parts[0] == ds and parts[1] == m and parts[2] == strat \
                                    and float(parts[3]) == bw and float(parts[4]) == net0 and int(parts[5]) == dl:
                                cells[strat] = (parts[6], parts[7], parts[12], parts[13] if len(parts) > 13 else "")
                    s2 = cells.get("S2", ("-", "NA", "NA", ""))
                    s3 = cells.get("S3", ("-", "NA", "NA", ""))
                    s4 = cells.get("S4", ("-", "NA", "NA", ""))
                    orc = cells.get("Oracle", ("-", "NA", "NA", ""))
                    md.append(f"| {m} | {cells.get('S0',('-','NA','NA',''))[2]} | {cells.get('S1',('-','NA','NA',''))[2]} "
                              f"| {s2[0]}/{s2[2]}{'(fb)' if s2[3] == '1' else ''} "
                              f"| {s3[0]}/{s3[2]}{'(fb)' if s3[3] == '1' else ''} "
                              f"| {s4[0]}/{s4[2]}{'(fb)' if s4[3] == '1' else ''} "
                              f"| {orc[0]} | {orc[2]} |")
                md.append("")
    with open(os.path.join(OUT, "e5_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"[saved] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
