"""E1/E2/E4/E5 论文风格图表 (matplotlib, 浅色模式, 参考调色板前 7 槽固定顺序)。

颜色按实体固定映射 (METHOD_ORDER 顺序 = 槽位 1..7, 全部图表一致, 绝不按排名重排);
调色板已通过 dataviz 六检查 (相邻对 CVD ΔE 9.1 / 常视 19.6); 三个浅色槽位对比度
<3:1 的 relief 由 表格视图 (E1_jpeg/e1_main.md 等) + 右缘直接标注 提供。

版式 (修复: 图例压线 / 刻度标签碰撞 / 直接标注越界):
- 图例固定在数据区之外 (轴下方, 4+3 两行), 任何情况下不与曲线/数据点重叠;
- E2/E4 非均匀密集刻度用两行错开标注 (rotation 0, 偶数序号上行/奇数序号下行);
- DuPo/DDO 直接标注放在轴右缘留白处 (对齐端点 y), 间距过近时自动错开;
- 全部文字用墨色 (#0b0b0b 主 / #52514e 次 / #898781 刻度), 不用系列色写字;
- 网格只留 y 向细线; 去顶右边框; 每图单一 y 轴。

输出: experiment_results/NOSSDAV2027/figures/
用法: python nossdav_figures.py [--datasets PACS CUB]
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

from nossdav_common import DATASETS, METHOD_ORDER, JPEG_QUALITIES, RES_SHORTS, OUT_DIR  # noqa: E402

TAB = os.path.join(OUT_DIR, "tables")
FIG = os.path.join(OUT_DIR, "figures")
E5 = os.path.join(OUT_DIR, "E5_bandwidth_system", "e5_results.csv")

SURFACE, INK, INK2, MUTED = "#ffffff", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
METHOD_COLOR = dict(zip(METHOD_ORDER, SLOTS))

# 固定版式: 右缘留 0.19 给 DuPo/DDO 直接标注, 底部留 0.24 给两行刻度 + x 轴题 + 图例。
FIG_W, FIG_H, DPI = 5.6, 4.2, 200
AX_RECT = (0.105, 0.24, 0.70, 0.665)  # [left, bottom, width, height]


def new_fig():
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes(AX_RECT)
    return fig, ax


def style_ax(ax, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.grid(False, axis="x")
    ax.tick_params(colors=MUTED, labelsize=8)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_color(INK2)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9, labelpad=6)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def plot_series(ax, xs, acc_by_m, methods, markers="o", ms=4.5):
    for m in methods:
        ax.plot(xs, [acc_by_m[m][i] for i in range(len(xs))], color=METHOD_COLOR[m],
                linewidth=1.8, marker=markers, markersize=ms, label=m,
                markerfacecolor=METHOD_COLOR[m], markeredgecolor="none", zorder=3)


def add_legend(fig, ax):
    """图例放数据区外 (轴下方两行), 保证 7 个方法完整呈现且不与任何线/点重叠。"""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.455, 0.002),
               ncol=4, frameon=False, fontsize=8, handlelength=1.5,
               handletextpad=0.45, columnspacing=1.0, labelcolor=INK2)


def end_labels(fig, ax, xs, accs, label_methods=("DuPo", "DDO"), min_sep_px=12):
    """DuPo/DDO 直接标注: 放在轴右缘留白内, 短引线 (系列色) 系回各自末点;
    标注间距过近时自动错开 (引线随之倾斜到错开后的 y)。"""
    x_lead0 = AX_RECT[0] + AX_RECT[2] + 0.004
    x_text = AX_RECT[0] + AX_RECT[2] + 0.016
    inv_fig = fig.transFigure.inverted()
    placed = []
    for m in label_methods:
        if m not in accs:
            continue
        x_end, y_disp = ax.transData.transform((float(xs[-1]), float(accs[m][-1])))
        xf, yf = inv_fig.transform((x_end, y_disp))
        placed.append([m, xf, yf, yf])
    sep = min_sep_px / (FIG_H * DPI)
    for i in range(len(placed)):
        for j in range(i + 1, len(placed)):
            if abs(placed[i][3] - placed[j][3]) < sep:
                mid = (placed[i][3] + placed[j][3]) / 2.0
                lo, hi = sorted((placed[i], placed[j]), key=lambda p: p[3])
                lo[3], hi[3] = mid - sep / 2.0, mid + sep / 2.0
    for m, xf, y0, y in placed:
        y = min(max(y, 0.03), 0.97)
        fig.add_artist(plt.Line2D([xf, x_lead0], [y0, y], transform=fig.transFigure,
                                  color=METHOD_COLOR[m], linewidth=1.2, solid_capstyle="round",
                                  clip_on=False, zorder=4))
        fig.text(x_text, y, m, fontsize=8, fontweight="bold", color=INK,
                 ha="left", va="center")


def stagger_xticks(ax, values, fmt):
    """非均匀密集刻度: 两行错开 (rotation 0, 偶数序号上行 / 奇数序号下行), 杜绝碰撞。"""
    labels = [fmt.format(v) + "\n" if i % 2 == 0 else "\n" + fmt.format(v)
              for i, v in enumerate(values)]
    ax.set_xticks(values)
    ax.set_xticklabels(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    a = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)

    for ds in a.datasets:
        p1 = os.path.join(TAB, f"{ds}_e1_summary.json")
        p2 = os.path.join(TAB, f"{ds}_e2_summary.json")
        if not (os.path.exists(p1) and os.path.exists(p2)):
            print(f"[skip] {p1} / {p2}")
            continue
        s = json.load(open(p1, encoding="utf-8"))
        acc = s["acc"]
        acc_e2 = json.load(open(p2, encoding="utf-8"))["acc"]

        # ---- E1: 准确率 vs JPEG 质量 ----
        qs = sorted(JPEG_QUALITIES)
        accs = {m: [acc[m][f"q{q}"] for q in qs] for m in METHOD_ORDER}
        fig, ax = new_fig()
        style_ax(ax, "JPEG quality", "Top-1 accuracy (%)")
        plot_series(ax, qs, accs, METHOD_ORDER)
        ax.set_xticks(qs)
        ax.set_xticklabels([str(q) for q in qs])
        ax.set_title(f"{ds} — accuracy under JPEG recompression", color=INK, fontsize=10, loc="left")
        add_legend(fig, ax)
        end_labels(fig, ax, qs, accs)
        fig.savefig(os.path.join(FIG, f"e1_quality_{ds}.png"), facecolor=SURFACE)
        plt.close(fig)

        # ---- E2: 准确率 vs 短边分辨率 ----
        rs = sorted(RES_SHORTS)
        accs = {m: [acc_e2[m][f"r{r}"] for r in rs] for m in METHOD_ORDER}
        fig, ax = new_fig()
        style_ax(ax, "short side (px)", "Top-1 accuracy (%)")
        plot_series(ax, rs, accs, METHOD_ORDER, markers="s")
        stagger_xticks(ax, rs, "{:g}")
        ax.set_title(f"{ds} — accuracy vs input resolution", color=INK, fontsize=10, loc="left")
        add_legend(fig, ax)
        end_labels(fig, ax, rs, accs)
        fig.savefig(os.path.join(FIG, f"e2_resolution_{ds}.png"), facecolor=SURFACE)
        plt.close(fig)

        # ---- E4: Rate-Accuracy (x = 平均传输 KB, 按字节升序) ----
        conds = ["clean"] + [f"q{q}" for q in sorted(JPEG_QUALITIES)]
        order = sorted(range(len(conds)), key=lambda i: s["bytes"][conds[i]]["mean_kb"])
        conds_o = [conds[i] for i in order]
        kbs = [s["bytes"][c]["mean_kb"] for c in conds_o]
        accs = {m: [acc[m][c] for c in conds_o] for m in METHOD_ORDER}
        fig, ax = new_fig()
        style_ax(ax, "mean transmitted KB / image", "Top-1 accuracy (%)")
        plot_series(ax, kbs, accs, METHOD_ORDER)
        ax.margins(x=0.06)
        stagger_xticks(ax, kbs, "{:.1f}")
        ax.set_title(f"{ds} — rate-accuracy (JPEG quality sweep)", color=INK, fontsize=10, loc="left")
        add_legend(fig, ax)
        end_labels(fig, ax, kbs, accs)
        fig.savefig(os.path.join(FIG, f"e4_rate_accuracy_{ds}.png"), facecolor=SURFACE)
        plt.close(fig)
        print(f"[figures] {ds}: e1/e2/e4")

    # ---- E5: S2 有效识别成功率 vs 带宽 (deadline=200ms) ----
    if os.path.exists(E5):
        rows = list(csv.DictReader(open(E5, encoding="utf-8")))
        for ds in a.datasets:
            fig, ax = new_fig()
            style_ax(ax, "upload bandwidth (Mbps, log)", "effective accuracy (%)")
            ax.set_xscale("log")
            # 只留主刻度整数标签, 压掉次刻度的科学计数 (避免与 KB 标签叠字)
            ax.xaxis.set_minor_locator(mticker.NullLocator())
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=6, steps=[1, 2, 5]))
            has = False
            for m in METHOD_ORDER:
                pts = sorted([(float(r["bw_mbps"]), float(r["eff_acc"])) for r in rows
                              if r["dataset"] == ds and r["method"] == m and r["strategy"] == "S2"
                              and r["deadline_ms"] == "200" and r["eff_acc"] != "NA"])
                if not pts:
                    continue
                has = True
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=METHOD_COLOR[m],
                        linewidth=1.8, marker="o", markersize=4.5, label=m, zorder=3)
            if has:
                ax.set_title(f"{ds} — S2 policy, deadline 200 ms", color=INK, fontsize=10, loc="left")
                add_legend(fig, ax)
                fig.savefig(os.path.join(FIG, f"e5_s2_effacc_{ds}.png"), facecolor=SURFACE)
                print(f"[figures] {ds}: e5")
            plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
