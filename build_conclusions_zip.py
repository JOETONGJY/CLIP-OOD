"""打包"结论与成果汇总"快照（外审第十八轮；目标 < 1 MB 压缩）。

与 build_code_full.py 同约定：全部取自 git ls-files（HEAD 已提交内容），稳定输出名
TMP代码文档/CLIP-OOD-conclusions.zip，原地覆盖更新。
内容 = 全局总览 + RESULTS.md（唯一权威记录）+ 两章论文总结 + 创新点定位表
+ 两张论文图 + 收口 JSON/报告（选参主表、闭式计时、等价核对、公共分量占比、Pareto 前沿）。
"""
import os
import sys
import zipfile
import hashlib
import subprocess

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
REPO = "F:/CLIP-OOD"
HEAD = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True).stdout.decode().strip()
OUT = os.path.join(r"C:/Users/pc/Desktop/TMP代码文档", "CLIP-OOD-conclusions.zip")
BUDGET = 1000 * 1000

MEMBERS = [
    "RESULTS.md",
    "doc/全局总览.md",
    "doc/第三章_SL-RDO_论文总结.md",
    "doc/第四章_SRDA_论文总结.md",
    "doc/第三章_创新点定位.md",
    "doc/figures/dose_curves_four_datasets.png",
    "doc/figures/cub_accuracy_frel_pareto.png",
    "experiment_results/P4-L2/selection_main_table.json",
    "experiment_results/P4-L2/p4_l2_PACS_final.md",
    "experiment_results/P4-L2/p4_l2_LADV_final.md",
    "experiment_results/P4-L2/p4_l2_AWA2_final.md",
    "experiment_results/Stage1B-L2/stage1b_closed_timing.json",
    "experiment_results/Stage1B-L2/stage1b_l2_closed_crosscheck.json",
    "experiment_results/Stage1B-L2/common_component_share.json",
    "experiment_results/ConceptFidelity/cub_pareto_frontier.json",
    "experiment_results/round17_final_checks.txt",
]

# zip 成员名 -> 仓库路径（RESULTS.md 在仓库顶层视角位于 experiment_results/）
REPO_PATH = {"RESULTS.md": "experiment_results/RESULTS.md"}


def content_of(name):
    return subprocess.run(["git", "-C", REPO, "show", f"HEAD:{name}"], capture_output=True).stdout


def main():
    tracked = set(subprocess.run(["git", "-C", REPO, "ls-files", "-z"],
                                 capture_output=True).stdout.decode("utf-8", "replace").split("\0"))
    missing = [n for n in MEMBERS if REPO_PATH.get(n, n) not in tracked]
    if missing:
        print("[missing]", missing)
        return 1
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for n in MEMBERS:
            zf.writestr(n, content_of(REPO_PATH.get(n, n)))
        zf.writestr("COMMIT_HASH.txt", HEAD)
        lines = [f"{hashlib.sha256(content_of(REPO_PATH.get(n, n))).hexdigest()}  {n}"
                 for n in sorted(MEMBERS)]
        zf.writestr("SHA256SUMS.txt", "\n".join(lines))
    size = os.path.getsize(OUT)
    print(f"[build] {OUT}")
    print(f"[size] {size} 字节 ({size / 1000:.0f} kB) | 成员 {len(MEMBERS)} + 2 元数据 | HEAD {HEAD[:7]}")
    print("[budget]", "PASS" if size <= BUDGET else "FAIL")
    return 0 if size <= BUDGET else 1


if __name__ == "__main__":
    sys.exit(main())
