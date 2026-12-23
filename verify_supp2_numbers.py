# -*- coding: utf-8 -*-
"""第二批补充实验 · 独立复算 (与生成脚本不同的代码路径: numpy + 原始文件 / 矩阵原件)。

  1) LADA 各向同性对照: 逐种子配对差 (语言@4x − 各向同性@4x)、表 5 LADA 行前三列、三方对照均值;
     并核对已训练 run 的实际配置、登记顺序与训练记录
  2) 谱分析: 用 numpy.linalg.eigh 从 cache/ch3_spectrum_matrices.pt 重算参与比 / λmax 占迹 / 首主轴余弦 /
     前 8 主轴覆盖率 / 谱间隙, 与 spectrum_analysis.json 逐项对比
  3) 计算开销: overhead_benchmark.md 与论文汇总 §7.3 的数字逐格对比 JSON; 逐次记录复算均值/中位数/标准差

只读; 不用 GPU。
运行: D:/anaconda3/envs/trl4060/python.exe -X utf8 verify_supp2_numbers.py              核对
      D:/anaconda3/envs/trl4060/python.exe -X utf8 verify_supp2_numbers.py --selftest   变异测试 (红-绿):
          把若干数字故意改错, 核对脚本必须报 BAD; 未改动时必须 PASS
"""
import contextlib
import io
import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
SUPP = os.path.join("experiment_results", "Ch3-Supplement")
DOC = os.path.join("experiment_results", "论文实验汇总", "第三章_主实验与消融.md")
MAIN = ("CE-Only", "DDO", "DDO-L2", "DuPo-V", "DuPo")
DSS = ["CUB", "PACS", "LADV", "AWA2", "LADA"]
ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(("  OK  " if cond else "  BAD  ") + name + ("  [%s]" % detail if detail else ""))


def read(p):
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return f.read()


def jload(p):
    return json.loads(read(p))


def acc3(heads, run):
    return np.array([heads[f"{run}_seed{s}"]["target_acc"] for s in (1, 2, 3)])


def part_isotropic():
    p4 = jload("experiment_results/P4-CrossDataset/LADA_target_eval.json")["heads"]
    tev = jload(os.path.join(SUPP, "target_eval_ident.json"))
    te = tev["heads"]
    lang4, rand4, ident4 = (acc3(p4, "LADA_p4_isda_lang_x4"), acc3(p4, "LADA_p4_isda_rand_x4"),
                            acc3(te, "LADA_sup_ident_x4"))
    d = lang4 - ident4
    print(f"  语言@4x {lang4.round(4)} | 各向同性@4x {ident4.round(4)}")
    print(f"  语言−各向同性 逐种子 {d.round(4)} | 均值 {d.mean():+.4f} 中位数 {np.median(d):+.4f} 正差 {(d > 0).sum()}/3")
    dr = lang4 - rand4
    curves = {arm: {m: acc3(p4, f"LADA_p4_isda_{arm}_x{m}") for m in ("0p5", "1", "2", "4", "8")}
              for arm in ("lang", "rand")}
    kl = max(curves["lang"], key=lambda m: np.median(curves["lang"][m]))
    kr = max(curves["rand"], key=lambda m: np.median(curves["rand"][m]))
    do = curves["lang"][kl] - curves["rand"][kr]
    print(f"  语言−同谱随机(同4x) 中位数 {np.median(dr):+.4f} | 各自最优 语言@{kl} 随机@{kr} 中位数 {np.median(do):+.4f}")
    print(f"  评估文件: {len(te)} 头, 评估时提交 {tev['code']['commit'][:7]}")

    text = read(DOC)
    row = next(l for l in text.splitlines() if l.startswith("| LADA | +"))
    cells = [re.sub(r"（.*?）", "", c.strip()) for c in row.strip().strip("|").split("|")]
    want = [f"+{np.median(dr):.2f}", f"+{np.median(d):.2f}", f"+{np.median(do):.2f}"]
    check("论文汇总 §3 LADA 行前三列 = 独立复算的配对差中位数", cells[1:4] == want, f"doc {cells[1:4]} vs numpy {want}")
    m = re.search(r"各向同性 ([\d.]+) < 同谱随机 ([\d.]+) < 语言椭球 ([\d.]+)", text)
    check("论文汇总 §7.1 三方对照均值", bool(m) and list(m.groups()) == [f"{v:.2f}" for v in
                                                                  (ident4.mean(), rand4.mean(), lang4.mean())],
          m.group(0) if m else "未找到")
    # 五集各向同性对照表: 前四集取 final_report, LADA 取上面的复算
    iso = {"LADA": (d.mean(), np.median(d))}
    for ds in ("CUB", "PACS", "LADV", "AWA2"):
        rep = jload("experiment_results/Stage1C-Training/s12_final_report.json" if ds == "CUB"
                    else f"experiment_results/P4-CrossDataset/{ds}_final_report.json")
        x = np.array([float(v) for v in rep["paired"]["G1b_lang_x4_vs_ident_x4"]["diff_per_seed"]])
        iso[ds] = (x.mean(), np.median(x))
    got = {ds: re.search(r"\| " + ds + r" \| ([+\-\d.]+) \| ([+\-\d.]+) \| 3/3 \|", text) for ds in iso}
    check("论文汇总 §7.1 五个数据集行的均值与中位数",
          all(got[ds] and list(got[ds].groups()) == [f"{v[0]:+.2f}", f"{v[1]:+.2f}"] for ds, v in iso.items()),
          str({ds: got[ds].groups() if got[ds] else None for ds in iso}))
    ma = np.mean([v[0] for v in iso.values()])
    md = np.mean([v[1] for v in iso.values()])
    m5 = re.search(r"\| 五集平均（各集指标再等权平均） \| ([+\-\d.]+) \| ([+\-\d.]+) \|", text)
    check("论文汇总 §7.1 五集平均", bool(m5) and list(m5.groups()) == [f"{ma:+.2f}", f"{md:+.2f}"],
          f"doc {m5.groups() if m5 else None} vs numpy {ma:+.4f} {md:+.4f}")

    # 已训练 run 的实际配置: 与语言@4x 相比只应差椭球 / λ / run_tag (及两处已知的非数学差异)
    runs = [jload(f"logs/results/LADA_sup_ident_x4_seed{s}.json") for s in (1, 2, 3)]
    a, b = runs[0]["run_config"], jload("logs/results/LADA_p4_isda_lang_x4_seed1.json")["run_config"]

    def same(x, y):
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            return float(x) == float(y)
        return str(x) == str(y)

    diff = sorted(k for k in a if k in b and not same(a[k], b[k]))
    check("各向同性 run 与语言@4x 的实际训练配置只差椭球 / λ / run_tag (及已知的 CLIP_type, grad_diag)",
          set(diff) == {"ld_ell", "ld_lam", "run_tag", "CLIP_type", "grad_diag"}, str(diff))
    cal = jload("experiment_results/Stage1C-Radius/stage1c_calibration_LADA.json")
    lam = float(cal["arms"]["isda_identity"]["scan"]["4"])
    check("3 个 run: λ = 标定文件 isda_identity.scan['4'], 100 轮完成, 训练期未评估目标域",
          all(float(r["run_config"]["ld_lam"]) == lam and r["completed_epochs"] == 100 and r["status"] == "completed"
              and r.get("target_acc") is None for r in runs))
    pre = jload(os.path.join(SUPP, "presets.json"))
    check("presets.json 含 3 条 I 臂登记, 登记的 argv 与训练一致",
          all(f"LADA_sup_ident_x4_seed{s}" in pre for s in (1, 2, 3))
          and all(pre[f"LADA_sup_ident_x4_seed{s}"]["argv"] == pre["LADA_sup_ident_x4_seed1"]["argv"] for s in (1, 2, 3))
          and float(pre["LADA_sup_ident_x4_seed1"]["argv"][pre["LADA_sup_ident_x4_seed1"]["argv"].index("--ld_lam") + 1]) == lam)
    batches = [x for x in pre["_meta"].get("batches", []) if x["arms"] == "I"]
    check("presets.json 的 I 批次指纹恰有一条 (登记先于训练, 无重复盖章)", len(batches) == 1, str(batches))
    commits = {(r.get("git") or {}).get("commit", "")[:7] for r in runs}
    clean = {(r.get("git") or {}).get("tracked_dirty") for r in runs}
    check("3 个训练 run 的记录: 同一提交、干净代码态 (tracked_dirty=False)", len(commits) == 1 and clean == {False},
          f"{commits} {clean}")


def part_spectrum():
    mp = os.path.join(ROOT, "cache", "ch3_spectrum_matrices.pt")
    if os.path.exists(mp):                         # 矩阵原件在 cache/ (不入库); 新克隆需先跑 ch3_spectrum_analysis.py
        mats = torch.load(mp, map_location="cpu", weights_only=False)
    else:
        print("  (矩阵原件 cache/ch3_spectrum_matrices.pt 不存在, 跳过 numpy 复算; 先运行 ch3_spectrum_analysis.py)")
        mats = {}
    res = jload(os.path.join(SUPP, "spectrum_analysis.json"))
    worst = 0.0
    for ds, m in mats.items():
        Gl, Gv = m["G_lang"].double().numpy(), m["G_vis"].double().numpy()
        wl, Vl = np.linalg.eigh(Gl)
        wv, Vv = np.linalg.eigh(Gv)
        wl, Vl, wv, Vv = wl[::-1], Vl[:, ::-1], wv[::-1], Vv[:, ::-1]
        pl, pv = wl.clip(0) / wl.clip(0).sum(), wv.clip(0) / wv.clip(0).sum()
        V8 = Vv[:, :8]
        cov = float(np.einsum("ik,jk,ij->", V8, V8, Gl) / np.trace(Gl))   # Σ_k v_kᵀ G v_k, V8 的列是主轴
        r = res["datasets"][ds]
        chk = {"lang_PR": (1 / (pl ** 2).sum(), r["lang"]["participation_ratio"]),
               "vis_PR": (1 / (pv ** 2).sum(), r["vis"]["participation_ratio"]),
               "lang_lmax": (pl[0], r["lang"]["lambda_max_over_trace"]),
               "vis_lmax": (pv[0], r["vis"]["lambda_max_over_trace"]),
               "first_cos": (abs(Vl[:, 0] @ Vv[:, 0]), r["first_axis_abs_cos"]),
               "vis8_cov": (cov, r["vis_top8_covers_lang_trace"]),
               "lang_gap": ((wl[0] - wl[1]) / wl[0], r["lang"]["top_gap_rel"])}
        e = max(abs(x - y) for x, y in chk.values())
        worst = max(worst, e)
        print(f"  {ds}: 与 JSON 的最大绝对偏差 {e:.2e}")
    if mats:
        check("谱分析七项指标 (numpy 独立重算) 与 JSON 一致 (偏差 < 1e-9)", worst < 1e-9, f"最大 {worst:.2e}")
    check("五个数据集的逐位闸门全部通过", set(res["datasets"]) == set(DSS)
          and all(all(r["integrity_sha256_vs_training"].values()) for r in res["datasets"].values()))
    text = read(DOC)
    for ds, r in res["datasets"].items():
        cov, base = r["vis_top8_covers_lang_trace"], r["random_subspace_baseline_8"]
        m = re.search(r"\| " + ds + r" \| " + str(r["K"]) + r" \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)（"
                      + r"([\d.]+)） \| ([\d.]+)（([\d.]+)） \| ([\d.]+)× \|", text)
        want = (f"{r['lang']['participation_ratio']:.2f}", f"{r['vis']['participation_ratio']:.2f}",
                f"{r['lang']['lambda_max_over_trace']:.3f}", f"{r['vis']['lambda_max_over_trace']:.3f}",
                f"{r['first_axis_abs_cos']:.3f}", f"{r['random_baseline_abs_cos_rms']:.3f}",
                f"{cov:.3f}", f"{base:.3f}", f"{cov / base:.1f}")
        check(f"论文汇总 §7.2 {ds} 行 = JSON", bool(m) and m.groups() == want, str(m.groups()) if m else "未找到")


def part_overhead():
    p = os.path.join(SUPP, "overhead_benchmark.json")
    if not os.path.exists(p):
        print("  (overhead_benchmark.json 不存在, 跳过)")
        return
    res = jload(p)
    md = read(os.path.join(SUPP, "overhead_benchmark.md"))
    doc = read(DOC)
    check("开销基准的单轮训练重复次数 ≥ 3", res["repeats"] >= 3, str(res["repeats"]))
    check("开跑时同卡无其它 python 计算进程", not res["environment"].get("shared_gpu"),
          str(res["environment"].get("other_python_compute_apps")))
    for ds, node in res["datasets"].items():
        sec = md.split(f"## {ds} (", 1)[1].split("\n## ", 1)[0]              # 只在该数据集的小节里比对
        dsec = doc.split(f"**{ds}**（", 1)[1].split("\n**", 1)[0]
        ce = next(x for x in node["rows"] if x["method"] == "CE-Only")
        for r in node["rows"]:
            if r["method"].endswith("复测)"):
                continue
            m = re.search(r"\| " + re.escape(r["method"]) + r" \| [^|]+ \| ([\d.]+) \| ([\d.]+) ± ([\d.]+) \(中位数 ([\d.]+)\) \|", sec)
            want = (f"{r['precompute_seconds_mean']:.3f}", f"{r['epoch_seconds_mean']:.3f}",
                    f"{r['epoch_seconds_std']:.3f}", f"{r['epoch_seconds_median']:.3f}")
            check(f"overhead_benchmark.md {ds}/{r['method']} = JSON", bool(m) and m.groups() == want,
                  "" if m and m.groups() == want else f"md {m.groups() if m else None} vs json {want}")
            if r["method"] not in MAIN:
                continue
            xs, n = r["epoch_seconds"], res["repeats"]
            check(f"  {ds}/{r['method']}: 重复 {n} 次; 均值 / 样本标准差 / 中位数可由逐次记录复算",
                  len(xs) == n and abs(np.mean(xs) - r["epoch_seconds_mean"]) < 1e-12
                  and abs(np.median(xs) - r["epoch_seconds_median"]) < 1e-12
                  and abs(np.std(xs, ddof=1) - r["epoch_seconds_std"]) < 1e-9)
            mm = re.search(r"\| " + re.escape(r["method"]) + r" \| ([\d.]+) \| ([\d.]+) ± ([\d.]+)（中位数 ([\d.]+)） \| "
                           r"([+\-\d.]+) \| (\d+) \| ([\d.]+) \|", dsec)
            dwant = want + (f"{1000.0 * (r['epoch_seconds_mean'] - ce['epoch_seconds_mean']):+.1f}",
                            f"{r['peak_alloc_MiB_mean']:.0f}", f"{r['inference_protocol_batch']['ms_per_image']:.4f}")
            check(f"  论文汇总 §7.3 {ds}/{r['method']} 行 = JSON", bool(mm) and mm.groups() == dwant,
                  "" if mm and mm.groups() == dwant else f"doc {mm.groups() if mm else None} vs json {dwant}")
        check(f"{ds}: 计时用推理路径与模型分类输出逐位相同 (全部行)",
              all(r["clean_inference_equals_model_logits"] for r in node["rows"]))
        check(f"{ds}: 各方法初始分类头逐位相同、可训练参数量相同",
              node["init_logits_identical"] and node["n_trainable_params_identical"])
        inf = [r["inference_protocol_batch"]["ms_per_image"] for r in node["rows"]]
        check(f"{ds}: 推理延迟各方法在同一量级 (最大/最小 < 1.5)", max(inf) / min(inf) < 1.5,
              f"{min(inf):.4f}–{max(inf):.4f} ms/图")
        main = [r for r in node["rows"] if r["method"] in MAIN]
        worst = max(abs(r["epoch_seconds_mean"] - r["epoch_seconds_median"]) / r["epoch_seconds_mean"] for r in main)
        check(f"{ds}: 五个主行的均值稳健 (|均值−中位数|/均值 < 5%)", worst < 0.05, f"最大 {100 * worst:.1f}%")
        # 复测漂移是测量噪声的量度: 噪声本身要小, 且 DuPo 相对 CE-Only 的增量要远大于它
        again = next(r for r in node["rows"] if r["method"].endswith("复测)"))
        dupo = next(r for r in main if r["method"] == "DuPo")
        noise_ms = abs(again["epoch_seconds_mean"] - ce["epoch_seconds_mean"]) * 1000.0
        effect_ms = (dupo["epoch_seconds_mean"] - ce["epoch_seconds_mean"]) * 1000.0
        check(f"{ds}: CE-Only 复测漂移 < 10% 且 DuPo 的增量 > 5 × 漂移",
              abs(node["drift_epoch_pct"]) < 10 and effect_ms > 5 * noise_ms,
              f"漂移 {node['drift_epoch_pct']:+.1f}% ({noise_ms:.1f} ms); DuPo 增量 {effect_ms:.1f} ms")


def self_test():
    """变异测试 (红-绿): 基线必须 PASS; 逐个注入错误, 每个变异必须让核对脚本报 FAIL。
    全程在内存里打补丁 (替换模块的 read / jload), 不改动任何真实文件。"""
    print("== 变异测试 (红-绿) ==")
    results = []

    def run(parts, overlay):
        global ok_all
        real_read, real_jload = globals()["read"], globals()["jload"]
        norm = lambda p: os.path.normpath(os.path.join(ROOT, p))  # noqa: E731

        def patched_read(p):
            for k, v in overlay.items():
                if norm(k) == norm(p):
                    return v
            return real_read(p)

        def patched_jload(p):
            for k, v in overlay.items():
                if norm(k) == norm(p):
                    return json.loads(v)
            return real_jload(p)

        globals()["read"], globals()["jload"] = patched_read, patched_jload
        ok_all = True
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                for fn in parts:
                    fn()
        except Exception as e:            # 崩溃也算"抓到" (对畸形数据的响亮失败)
            ok_all = False
            buf.write(f"EXCEPTION: {type(e).__name__}: {e}")
        finally:
            globals()["read"], globals()["jload"] = real_read, real_jload
        bads = [l.strip() for l in buf.getvalue().splitlines() if "  BAD  " in l]
        return ok_all, bads

    def mut_json(key, mut):
        r = jload(key)
        mut(r)
        return json.dumps(r, ensure_ascii=False, indent=1, allow_nan=False)

    parts_all = [part_isotropic, part_spectrum, part_overhead]
    ident_key = os.path.join(SUPP, "target_eval_ident.json")
    spec_key = os.path.join(SUPP, "spectrum_analysis.json")
    ob_key = os.path.join(SUPP, "overhead_benchmark.json")
    pre_key = os.path.join(SUPP, "presets.json")

    green, _ = run(parts_all, {})
    results.append(("基线 (未改动) 必须 PASS", green))

    def ident_mut(mut):
        return mut_json(ident_key, mut)

    def mut_case(name, overlay, parts=None):
        ok, bads = run(parts or parts_all, overlay)
        results.append((name, not ok))      # ok=False = 报 FAIL 或崩溃, 都算"抓到"

    # --- 各向同性对照 (part_isotropic) ---
    def m1(t):
        t["heads"]["LADA_sup_ident_x4_seed2"]["target_acc"] += 1.0
    mut_case("M1 各向同性 seed2 的 target_acc +1.0", {ident_key: ident_mut(m1)}, [part_isotropic])
    mut_case("M2 文档 §3 LADA 行 +3.79（补跑）→ +3.80", {DOC: read(DOC).replace("+3.79（补跑）", "+3.80（补跑）")},
             [part_isotropic])

    def m9(p):
        p["_meta"]["batches"].append({"arms": "I", "n_jobs": 3})
    mut_case("M9 presets 追加第二条 I 批次指纹", {pre_key: mut_json(pre_key, m9)}, [part_isotropic])

    def m10(p):
        argv = p["LADA_sup_ident_x4_seed1"]["argv"]
        argv[argv.index("--ld_lam") + 1] = "0.0"
    mut_case("M10 presets 登记的 λ 改 0.0", {pre_key: mut_json(pre_key, m10)}, [part_isotropic])

    def m11(t):
        del t["heads"]["LADA_sup_ident_x4_seed3"]
    mut_case("M11 删除各向同性 seed3 的评估记录 (应崩溃或报 BAD)", {ident_key: ident_mut(m11)}, [part_isotropic])

    # --- 谱分析 (part_spectrum) ---
    def m3(r):
        r["datasets"]["LADA"]["lang"]["participation_ratio"] += 0.01
    mut_case("M3 谱 JSON LADA 语言参与比 +0.01", {spec_key: mut_json(spec_key, m3)}, [part_spectrum])
    mut_case("M4 文档 §7.2 LADA 参与比 3.65 → 3.75", {DOC: read(DOC).replace("| LADA | 240 | 3.65 |", "| LADA | 240 | 3.75 |")},
             [part_spectrum])

    def m5(r):
        r["datasets"]["LADA"]["integrity_sha256_vs_training"]["E"] = False
    mut_case("M5 LADA 完整性闸门 E → False", {spec_key: mut_json(spec_key, m5)}, [part_spectrum])

    # --- 计算开销 (part_overhead) ---
    def m6(r):
        du = next(x for x in r["datasets"]["CUB"]["rows"] if x["method"] == "DuPo")
        du["epoch_seconds_mean"] += 0.001
    mut_case("M6 开销 JSON DuPo(CUB) 均值 +1ms", {ob_key: mut_json(ob_key, m6)}, [part_overhead])

    def m7(r):
        du = next(x for x in r["datasets"]["CUB"]["rows"] if x["method"] == "DuPo")
        du["epoch_seconds"][0] += 0.01
    mut_case("M7 开销 JSON DuPo(CUB) 某次逐轮记录 +10ms", {ob_key: mut_json(ob_key, m7)}, [part_overhead])
    mut_case("M8 文档 §7.3 PACS/DuPo 增量 +14.4 → +15.4",
             {DOC: read(DOC).replace("（中位数 0.040） | +14.4 |", "（中位数 0.040） | +15.4 |")}, [part_overhead])

    ok = results[0][1] and all(r[1] for r in results[1:])
    for name, passed in results:
        print(("  OK  " if passed else "  BAD  ") + name)
    print("MUTATION-TEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main():
    if "--selftest" in sys.argv[1:]:
        return self_test()
    print("[1] LADA 各向同性对照")
    part_isotropic()
    print("[2] 谱与子空间分析")
    part_spectrum()
    print("[3] 计算开销")
    part_overhead()
    print("VERIFY:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
