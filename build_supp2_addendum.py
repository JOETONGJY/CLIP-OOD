# -*- coding: utf-8 -*-
"""论文实验汇总 · 第三章: 写入第二批补充结果 (LADA 各向同性对照 / 谱与子空间分析 / 计算开销)。

数字全部从原始文件动态读取, 不手抄:
  - 各向同性对照: experiment_results/Ch3-Supplement/target_eval_ident.json (LADA 各向同性@4×),
    experiment_results/P4-CrossDataset/LADA_target_eval.json (LADA 语言/同谱随机),
    其余四集取各 final_report 的 G1 / G1b 逐种子配对差 (已与论文表5 逐格核对)
  - 谱分析: experiment_results/Ch3-Supplement/spectrum_analysis.json
  - 计算开销: experiment_results/Ch3-Supplement/overhead_benchmark.json
改动两处: §3 表中 LADA 行的前三列 (补跑值); 文末带标记区块 <!-- supp2:start --> … <!-- supp2:end -->。
缺 overhead_benchmark.json 时 7.3 写"待测"。

运行: D:/anaconda3/envs/trl4060/python.exe -X utf8 build_supp2_addendum.py   (只读 JSON, 可用 utf8 模式)
"""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.join(ROOT, "experiment_results", "论文实验汇总", "第三章_主实验与消融.md")
SUPP = os.path.join(ROOT, "experiment_results", "Ch3-Supplement")
START, END = "<!-- supp2:start -->", "<!-- supp2:end -->"
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA"]
SEEDS = (1, 2, 3)
STRENGTHS = ["0.5", "1", "2", "4", "8"]
PAPER_DS = ["CUB", "PACS", "LADV", "AWA2"]


def jload(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return json.load(f)


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    return {"per_seed": d, "mean": statistics.mean(d), "median": statistics.median(d),
            "n_pos": sum(x > 0 for x in d)}


def lada_heads():
    return jload("experiment_results/P4-CrossDataset/LADA_target_eval.json")["heads"]


def acc3(heads, run):
    return [heads[f"{run}_seed{s}"]["target_acc"] for s in SEEDS]


def table5_lada():
    """LADA 行前三列: 语言−同谱随机(同 4×), 语言−各向同性(同 4×), 语言−同谱随机(各自最优)。"""
    h = lada_heads()
    ident = jload(os.path.join("experiment_results", "Ch3-Supplement", "target_eval_ident.json"))["heads"]
    lang4, rand4 = acc3(h, "LADA_p4_isda_lang_x4"), acc3(h, "LADA_p4_isda_rand_x4")
    ident4 = acc3(ident, "LADA_sup_ident_x4")
    curves = {arm: {m: acc3(h, f"LADA_p4_isda_{arm}_x{m.replace('.', 'p')}") for m in STRENGTHS}
              for arm in ("lang", "rand")}
    kl = max(STRENGTHS, key=lambda m: statistics.median(curves["lang"][m]))
    kr = max(STRENGTHS, key=lambda m: statistics.median(curves["rand"][m]))
    return {"same4_rand": paired(lang4, rand4), "same4_ident": paired(lang4, ident4),
            "own_best_rand": paired(curves["lang"][kl], curves["rand"][kr]), "kl": kl, "kr": kr,
            "means": {"lang4": statistics.mean(lang4), "rand4": statistics.mean(rand4),
                      "ident4": statistics.mean(ident4)}}


def isotropic_table():
    """语言 − 各向同性 (同为 4×) 的逐种子配对差: 前四集取 final_report, LADA 取补跑。"""
    out, lada = {}, table5_lada()
    for ds in PAPER_DS:
        rep = jload("experiment_results/Stage1C-Training/s12_final_report.json" if ds == "CUB"
                    else f"experiment_results/P4-CrossDataset/{ds}_final_report.json")
        out[ds] = {"per_seed": [float(x) for x in rep["paired"]["G1b_lang_x4_vs_ident_x4"]["diff_per_seed"]]}
        out[ds].update(mean=statistics.mean(out[ds]["per_seed"]), median=statistics.median(out[ds]["per_seed"]),
                       n_pos=sum(x > 0 for x in out[ds]["per_seed"]))
    out["LADA"] = lada["same4_ident"]
    return out


def main():
    with open(DOC, encoding="utf-8", newline="") as f:      # 保留文档原有换行风格
        raw = f.read()
    nl = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.replace("\r\n", "\n").split("\n")
    lada = table5_lada()
    iso = isotropic_table()

    # ---- §3 表的 LADA 行: 前三列填补跑值, 后两列保留论文口径的原值 ----
    i3 = next(i for i, l in enumerate(lines) if l.startswith("## 3."))
    irow = next(i for i in range(i3, len(lines)) if lines[i].startswith("| LADA |"))
    cells = [c.strip() for c in lines[irow].strip().strip("|").split("|")]
    assert len(cells) == 6, cells
    lines[irow] = (f"| LADA | +{lada['same4_rand']['median']:.2f}（补跑） | +{lada['same4_ident']['median']:.2f}（补跑） | "
                   f"+{lada['own_best_rand']['median']:.2f}（补跑） | {cells[4]} | {cells[5]} |")

    # ---- 文末带标记区块 ----
    block = ["## 7. 第二批补充（2026-12-23）", "",
             "### 7.1 各向同性对照：语言椭球 − 各向同性椭球（同为 4× 标定强度，逐种子配对差，百分点）", "",
             "| 数据集 | 均值 | 中位数 | 正差种子 |", "|---|---|---|---|"]
    for ds in DSS:
        r = iso[ds]
        block.append(f"| {ds} | {r['mean']:+.2f} | {r['median']:+.2f} | {r['n_pos']}/3 |")
    block.append(f"| 五集平均（各集指标再等权平均） | {statistics.mean(iso[d]['mean'] for d in DSS):+.2f} | "
                 f"{statistics.mean(iso[d]['median'] for d in DSS):+.2f} | — |")
    block += ["",
              f"- 表 5 的 LADA 行前三列（补跑，配对差中位数）：语言−同谱随机（同 4×）+{lada['same4_rand']['median']:.2f}；"
              f"语言−各向同性（同 4×）+{lada['same4_ident']['median']:.2f}；语言−同谱随机（各自最优，语言 {lada['kl']}× 对随机 {lada['kr']}×）"
              f"+{lada['own_best_rand']['median']:.2f}。",
              f"- LADA 同为 4× 的三方对照（3 种子均值）：各向同性 {lada['means']['ident4']:.2f} < "
              f"同谱随机 {lada['means']['rand4']:.2f} < 语言椭球 {lada['means']['lang4']:.2f}。"]

    sp = os.path.join(SUPP, "spectrum_analysis.json")
    if os.path.exists(sp):
        spec = jload("experiment_results/Ch3-Supplement/spectrum_analysis.json")["datasets"]
        block += ["", "### 7.2 谱与子空间分析（语言二阶矩 Σ_lang 与视觉类内协方差 Σ_vis，矩阵与训练逐位相同）", "",
                  "| 数据集 | K | 语言 参与比 | 视觉 参与比 | 语言 λmax/迹 | 视觉 λmax/迹 | 首主轴 \\|cos\\|（随机基线） | "
                  "视觉前 8 主轴覆盖的语言迹（随机基线） | 覆盖比 |", "|---|---|---|---|---|---|---|---|---|"]
        for ds in DSS:
            r = spec[ds]
            cov, base = r["vis_top8_covers_lang_trace"], r["random_subspace_baseline_8"]
            block.append(f"| {ds} | {r['K']} | {r['lang']['participation_ratio']:.2f} | {r['vis']['participation_ratio']:.2f} | "
                         f"{r['lang']['lambda_max_over_trace']:.3f} | {r['vis']['lambda_max_over_trace']:.3f} | "
                         f"{r['first_axis_abs_cos']:.3f}（{r['random_baseline_abs_cos_rms']:.3f}） | "
                         f"{cov:.3f}（{base:.3f}） | {cov / base:.1f}× |")
        rng = lambda f: (min(f(r) for r in spec.values()), max(f(r) for r in spec.values()))  # noqa: E731
        lpr, vpr = (rng(lambda r: r["lang"]["participation_ratio"]), rng(lambda r: r["vis"]["participation_ratio"]))
        ratios = [r["vis_top8_covers_lang_trace"] / r["random_subspace_baseline_8"] for r in spec.values()]
        block += ["", f"- 读法：语言椭球的参与比为 {lpr[0]:.1f}–{lpr[1]:.1f}（高度各向异性），视觉协方差为 {vpr[0]:.1f}–{vpr[1]:.1f}（平坦得多）；"
                  f"视觉前 8 主轴承载的语言迹是随机子空间基线的 {min(ratios):.1f}–{max(ratios):.1f} 倍。"
                  "完整表格（累计覆盖率、有效秩、谱间隙）见 `experiment_results/Ch3-Supplement/spectrum_analysis.md`。"]

    ob = os.path.join(SUPP, "overhead_benchmark.json")
    if os.path.exists(ob):
        res = jload("experiment_results/Ch3-Supplement/overhead_benchmark.json")
        gpu = [x.strip() for x in res["environment"]["gpu"][0].split(",")]     # 名称, 总显存 (不记瞬时负载)
        block += ["", f"### 7.3 计算开销（零训练计时；{gpu[0]} {gpu[1]}；单轮训练重复 {res['repeats']} 次；"
                      "推理只含概念投影与分类头）", ""]
        for ds, node in res["datasets"].items():
            rows = {r["method"]: r for r in node["rows"]}
            ce = rows["CE-Only"]
            block += [f"**{ds}**（训练子集 {ce['n_train']}，批大小 {ce['batch_size']}，每轮 {ce['steps_per_epoch']} 步）", "",
                      "| 方法 | 预计算 (s) | 单轮训练 (s，均值 ± 标准差，中位数) | 相对 CE-Only 的增量 (ms/轮) | 显存峰值 (MiB) | 推理 ms/图（协议批） |",
                      "|---|---|---|---|---|---|"]
            for m in ("CE-Only", "DDO", "DDO-L2", "DuPo-V", "DuPo"):
                r = rows[m]
                block.append(f"| {m} | {r['precompute_seconds_mean']:.3f} | {r['epoch_seconds_mean']:.3f} ± "
                             f"{r['epoch_seconds_std']:.3f}（中位数 {r['epoch_seconds_median']:.3f}） | "
                             f"{1000.0 * (r['epoch_seconds_mean'] - ce['epoch_seconds_mean']):+.1f} | "
                             f"{r['peak_alloc_MiB_mean']:.0f} | {r['inference_protocol_batch']['ms_per_image']:.4f} |")
            du = rows["DuPo"]
            block += ["",
                          f"- DuPo 相对 CE-Only：单轮训练 ×{du['epoch_seconds_mean'] / ce['epoch_seconds_mean']:.2f}"
                          f"（按中位数 ×{du['epoch_seconds_median'] / ce['epoch_seconds_median']:.2f}），"
                          f"100 轮折算 {du['epoch100_seconds']:.1f} s 对 {ce['epoch100_seconds']:.1f} s，"
                          f"显存峰值 {du['peak_alloc_MiB_mean']:.0f} 对 {ce['peak_alloc_MiB_mean']:.0f} MiB；"
                          f"另有一次性预计算 {du['precompute_seconds_mean']:.3f} s。",
                          f"- 可训练参数各方法相同（{ce['n_trainable_params']:,}）；推理图相同，各方法推理延迟差异在计时噪声内"
                          f"（CE-Only 复测漂移 {node['drift_infer_pct']:+.1f}%）。"]
            other = [r for r in node["rows"] if r["method"].startswith("DDO-L2 (")]
            if other:
                o = other[0]
                block.append(f"- 另一种实现的 DDO-L2（{o['method'].split('(')[1].rstrip(')')}）单轮 {o['epoch_seconds_mean']:.3f} ± "
                             f"{o['epoch_seconds_std']:.3f} s，显存峰值 {o['peak_alloc_MiB_mean']:.0f} MiB；"
                             "完整表（含批=1 推理、常量存储、L2 补充行）见 `experiment_results/Ch3-Supplement/overhead_benchmark.md`。")
            block.append("")
    else:
        block += ["", "### 7.3 计算开销", "", "待测。"]

    text = "\n".join(block)
    s = "\n".join(lines)
    if START in s:
        head, rest = s.split(START, 1)
        tail = rest.split(END, 1)[1] if END in rest else ""
        s = head + START + "\n" + text + "\n" + END + tail
    else:
        s = s.rstrip("\n") + "\n\n" + START + "\n" + text + "\n" + END + "\n"
    with open(DOC, "w", encoding="utf-8", newline="") as f:
        f.write(s.replace("\n", nl))
    print(f"[saved] {os.path.relpath(DOC, ROOT)}: §3 LADA 行前三列 + §7 ({len(block)} 行)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
