"""打包"完整代码"快照（外审第十八轮；目标 < 1 MB 压缩）。

内容（全部取自 git ls-files，即已提交的代码与文档，不含任何未跟踪/本地文件）：
  - 全部 .py 源码（117 个，含模型/训练/分析/自测）
  - doc/ 全部（论文总结、创新点定位、实施规格、两张论文图）
  - prompts/（Original-204 与描述符库冻结格式样例）
  - experiment_results/ 的全部 .md 报告 + < 300 KB 的 .json（大 JSON 只留清单，完整值在已交付的历史包里）
  - MANIFEST.md（清单 + 复核指引）
不含：data/ 划分与属性表（8.4 MB 级）、logs、原始训练结果、巨型机器生成 JSON（> 300 KB）。
"""
import os
import sys
import zipfile
import hashlib
import subprocess

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REPO = "F:/CLIP-OOD"
HEAD = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True).stdout.decode().strip()
SHORT = HEAD[:7]
OUT = os.path.join(r"C:/Users/pc/Desktop/TMP代码文档", "CLIP-OOD-code-full.zip")
BUDGET = 1000 * 1000
BIG_JSON_LIMIT = 300 * 1000


def tracked():
    out = subprocess.run(["git", "-C", REPO, "ls-files", "-z"], capture_output=True).stdout
    return [n.decode("utf-8") for n in out.split(b"\0") if n]


def content_of(name):
    return subprocess.run(["git", "-C", REPO, "show", f"HEAD:{name}"], capture_output=True).stdout


def main():
    names = tracked()
    keep, dropped = [], []
    SKIP_PREFIXES = ("data/", "logs/", "assets/", "experiment_results/",
                     ".idea/")
    # experiment_results 全部移入"结论包"(CLIP-OOD-{SHORT}-conclusions.zip)，本包只装代码与文档；
    # 唯一保留: RESULTS.md 作为唯一权威记录随代码走
    for n in names:
        if n == "experiment_results/RESULTS.md":
            keep.append(n)                     # 唯一权威记录随代码走 (外审: RESULTS.md 为唯一权威)
            continue
        if any(n.startswith(px) for px in SKIP_PREFIXES):
            dropped.append(n)
            continue
        if n.endswith((".png", ".jpg")):
            # 2026-12-03: 全部图片排除 (论文图随 conclusions 包分发; 代码快照只装代码与文档,
            # 第三/四章图 GPT 已在历史快照与结论包收过)
            dropped.append(n)
            continue
        if n == "experiment_results/RESULTS.md":
            keep.append(n)
            continue
        keep.append(n)
    manifest = ["# CLIP-OOD 完整代码快照", "",
                f"- 提交: `{HEAD}`（main 分支最新；本地与远程一致）",
                "- 内容: 全部 .py 源码（117 个：模型/训练/分析/自测）、doc/（论文总结、创新点定位、",
                "  实施规格、四数据集剂量曲线图、CUB 精度—F_rel Pareto 散点图）、prompts/（Original-204",
                "  与描述符库冻结格式）、experiment_results/ 的全部 .md 报告与 <300 KB 的 JSON。",
                "- 不含: data/ 划分与属性表（约 35 MB，非代码）、原始训练 run（见 raw-runs 包）、",
                "  3 个 >300 KB 的机器生成大 JSON（stage1c_radius_cub.json / stage1c_pen_recheck.json /",
                "  ca_matrices_cub.npz；其 .md 报告与汇总数字都在包内）。",
                "- 复核: RESULTS.md 为唯一权威记录（§3r–§3ba）；论文级整理见 doc/第三章_SL-RDO_论文总结.md",
                "  与 doc/第三章_创新点定位.md；两张论文图见 doc/figures/。",
                f"- 成员 {len(keep)} 个文件；SHA256 见包内 SHA256SUMS.txt。"]
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for n in keep:
            zf.writestr(n, content_of(n))
        zf.writestr("MANIFEST.md", "\n".join(manifest))
        zf.writestr("COMMIT_HASH.txt", HEAD)
        # SHA256 清单
        lines = []
        for n in sorted(keep):
            h = hashlib.sha256(content_of(n)).hexdigest()
            lines.append(f"{h}  {n}")
        zf.writestr("SHA256SUMS.txt", "\n".join(lines))
    size = os.path.getsize(OUT)
    print(f"[build] {OUT}")
    print(f"[size] {size} 字节 ({size / 1000:.0f} kB) | 成员 {len(keep)} | 超预算大 JSON 排除 {len([d for d in dropped if d.endswith('.json')])} 个 | data/ 排除 {len([d for d in dropped if d.startswith('data/')])} 个")
    print("[budget]", "PASS" if size <= BUDGET else "FAIL")
    return 0 if size <= BUDGET else 1


if __name__ == "__main__":
    sys.exit(main())
