"""构建给 GPT 的代码/结果 diff 双包 (输出 TMP代码文档, 各 <1MB; 与 build_code_full 同目录约定)。

GPT 插件无法访问 GitHub, 每轮外审需要打包。本脚本从指定基线 commit 到 HEAD 生成两个包:
  代码包 CLIP-OOD-{from}-to-{to}-code-diff.zip
      diff.patch (git diff 完整补丁) + 全部变更/新增 .py 的完整新版 (可直接读现状) + COMMITS.md
  结果包 CLIP-OOD-{from}-to-{to}-results-diff.zip
      RESULTS.md 全量 (唯一权威记录) + experiment_results 下变更/新增的 json/md + doc 下变更 md + 说明.md

用法: python build_diff_zip.py --from af22120 [--out "C:/Users/pc/Desktop/TMP代码文档"]
"""
import argparse
import os
import subprocess
import sys
import time
import zipfile

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.abspath(__file__))
LIMIT = 1024 * 1024


def git(*args):
    r = subprocess.run(["git", "-c", "core.quotepath=false"] + list(args), cwd=ROOT,
                       capture_output=True, check=True)
    return r.stdout.decode("utf-8", errors="replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="frm", default="af22120", help="基线 commit (上次给 GPT 的版本)")
    ap.add_argument("--out", default=r"C:\Users\pc\Desktop\TMP代码文档")
    a = ap.parse_args()

    head = git("rev-parse", "--short", "HEAD").strip()
    frm = git("rev-parse", "--short", a.frm).strip()
    files = [l.strip() for l in git("diff", "--name-only", frm + "..HEAD").splitlines() if l.strip()]
    commits = git("log", "--oneline", "--no-decorate", frm + "..HEAD")
    print(f"基线 {frm} -> HEAD {head}: {len(files)} 个变更文件")

    code_files = [f for f in files if f.endswith(".py")]
    results_files = [f for f in files if not f.endswith(".py")]
    patch = git("diff", frm + "..HEAD")

    stamp = time.strftime("%Y-%m-%d %H:%M")
    readme_code = (
        f"# CLIP-OOD 代码 diff 包 ({frm} -> {head}, {stamp})\n\n"
        f"基线 = 上次给你的代码包 ({a.frm}); 本包含此后全部代码变更。\n"
        f"- diff.patch: git diff 完整补丁 (精确到行)\n"
        f"- 各 .py 为当前完整新版 (直接读现状即可, patch 仅备核对)\n"
        f"- COMMITS.md: 全部提交信息\n\n"
        f"变更文件 ({len(code_files)}):\n" + "\n".join("- " + f for f in code_files))
    readme_results = (
        f"# CLIP-OOD 结果 diff 包 ({frm} -> {head}, {stamp})\n\n"
        f"- RESULTS.md: 唯一权威实验记录全量新版 (新增 §2h B4 梯度隔离四臂 / §2i B6 保护子空间诊断 / "
        f"§2j B7 随机概念泄漏审计, 并含 F4 口径 17.3%→21.5% 的就地修正)\n"
        f"- experiment_results/: 本轮新增产物 (P4-GradArms / SPDA-Protection)\n"
        f"- doc/: 变更的文档 (第四章总结的口径修正)\n\n"
        f"变更文件 ({len(results_files)}):\n" + "\n".join("- " + f for f in results_files))

    def build(zip_name, entries, readme):
        path = os.path.join(a.out, zip_name)
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("README.md", readme)
            for arc, text in entries:
                z.writestr(arc, text)
        size = os.path.getsize(path)
        flag = "OK" if size < LIMIT else "超限!"
        print(f"[{flag}] {zip_name}: {size/1024:.0f} KB")
        if size >= LIMIT:
            raise SystemExit(f"{zip_name} 超过 1MB, 请精简内容")
        return path

    code_entries = [("diff.patch", patch), ("COMMITS.md", commits)]
    for f in code_files:
        with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
            code_entries.append((f, fh.read()))
    p1 = build(f"CLIP-OOD-{frm}-to-{head}-code-diff.zip", code_entries, readme_code)

    results_entries = [("COMMITS.md", commits)]
    for f in results_files:
        with open(os.path.join(ROOT, f), encoding="utf-8") as fh:
            results_entries.append((f, fh.read()))
    p2 = build(f"CLIP-OOD-{frm}-to-{head}-results-diff.zip", results_entries, readme_results)

    print(f"[saved] {p1}\n[saved] {p2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
