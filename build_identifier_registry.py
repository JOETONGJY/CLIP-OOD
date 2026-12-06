"""统一编号注册表生成器 (方案 A, 2026-12-02 用户决策): 数据单源 → 编号总目录.md + identifier_registry.json。

ID 语法: {章}-{域}-{两位序}
  章: C3=第三章(SL-RDO), C4=第四章(SRDA/P4+), SYS=早期工程与闸门(章节未分的 2026-09~11 遗产)
  域: ALG=算法/方法模块, EXP=训练实验(含预注册/结果对), MECH=机制诊断(零训练/观测),
      AUD=审计/评价体系, ENG=工程协议/口径修正, CON=贡献/创新模块
规则:
  1. RESULTS.md 为 append-only 权威记录, 历史 § 号一律不改不删; 统一 ID 只是注册表别名层。
  2. 新实验/新模块向注册表取下一号 (同章同域内递增), 注册表改动随实验 commit 入库。
  3. 旧字母系列 (A/B/C/D/E/F/Stage/算法ABC) 与 run_tag 前缀全部作为 aliases 保留, GPT/Gemini
     可继续用旧号, 查表即得。
  4. 外审轮次 (第一~十八轮) 继续作为时间主键, 不参与本编号。
用法: python build_identifier_registry.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

OUT_MD = os.path.join("doc", "编号总目录.md")
OUT_JSON = os.path.join("doc", "identifier_registry.json")

# (统一ID, RESULTS节号或空, 标题, [别名], 判定/状态短注)
SECTIONS = [
    # ---- SYS: 早期工程与闸门 (2026-09~11, 章节未分遗产) ----
    ("SYS-ENG-01", "1", "实验设置", [], "历史"),
    ("SYS-EXP-01", "2", "CUB 闸门实验 (修复前)", [], "历史闸门"),
    ("SYS-EXP-02", "2b", "AWA2 闸门实验 (修复后)", [], "历史闸门"),
    ("SYS-EXP-03", "2c", "论文主表 (基线=前期记录口径)", [], "历史主表"),
    ("SYS-EXP-04", "2c-2", "LADA/LADV 闸门实验", [], "历史闸门"),
    ("SYS-EXP-05", "2c-2b", "PACS/Office-Home 多域扩展", [], "历史扩展"),
    ("SYS-EXP-06", "2c-2c", "DomainNet 第七基准", [], "历史扩展"),
    ("SYS-MECH-01", "4", "机制诊断 (免训练/训练中观测)", [], "历史诊断"),
    ("SYS-MECH-02", "4b", "补充敏感性实验", [], "历史诊断"),
    ("SYS-ENG-02", "5", "实现 bug 发现与修复", [], "已修复"),
    ("SYS-ENG-03", "6", "基线策略 (用户最终决定)", [], "已冻结"),
    ("SYS-ENG-04", "7", "待办 (历史)", [], "已过时"),
    # ---- C4-EXP: 第四章训练实验 ----
    ("C4-EXP-01", "2c-2d", "算法 C (full_align) 首批结果", ["算法C", "full_align"], "SPDA 前身"),
    ("C4-EXP-02", "2c-3", "第四章门控递进消融 SADS", ["SADS"], "历史消融"),
    ("C4-EXP-03", "3", "CUB 第四章消融 (修复前)", [], "历史消融"),
    ("C4-EXP-04", "§2g", "C 系列: graph 干净对照 + 去冗余", ["C-1", "C-4", "C系列"], "C-1 降级鲁棒性组件"),
    ("C4-EXP-05", "§2k", "P4+ 候选 D1/D2 立项 + CUB 初筛 + λ 扫描", ["D1", "D2", "d1*", "d2*", "λ扫描"], "D1 负结果; D2@λ0.03 帕累托双优 (单seed)"),
    ("C4-EXP-06", "§2n", "SRDA+ 七臂筛选结果 (21 run + fair_init 复筛 12 run)", ["srdaP_screen", "srdaP*", "fairinit"], "探索性筛选: 公平复筛后增益增强 (CUB D−C +9.02, PACS +11.86), AWA2 止损; 判据2 负结果公平条件下保持"),
    ("C4-EXP-07", "§2o/§2p/§2q", "SRDA+ 正式集成验证 (I0-I6 两阶段矩阵, 42 run + r2 重跑)", ["I0", "I1", "I2", "I3", "I4", "I5", "I6", "i_matrix", "srdaP_int", "augr2"], "§2q r2 确认版: 判据1 复现通过 (CUB +4.4~5.5 / PACS +5.3, 各 3/3 seeds), 交互强负复现 (Adapter×P4 冗余), R_joint 锁定 Free 不变; 结构选择待外审 (I2/I3/I6)"),
    # ---- C4-MECH: 第四章机制诊断 ----
    ("C4-MECH-01", "§2h", "B4 梯度隔离四臂 + B5 不变头投影对照", ["B4", "B5", "spdaG*"], "耦合次要因素 (四成缺口); B≡C≡D; B5 收口"),
    ("C4-MECH-02", "§2i", "B6 SPDA 保护子空间诊断 (v2)", ["B6"], "秩饥饿证实; 初始重叠仅 6-9%; Q_joint 暂停"),
    # ---- C4-AUD: 第四章审计/评价 ----
    ("C4-AUD-01", "§2f", "F1-F4 评估修正 + A1/A2 概念保真度探索", ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "A1", "A2", "E2", "E2-R", "E4"], "E2-R 权威口径; 精度-保真权衡坐实; A1 无效负结果"),
    ("C4-AUD-02", "§2j", "B7 随机概念字典泄漏审计 (v2 2×2)", ["B7", "leak*"], "语义特异性数据集二分 (CUB 9/9 正, AWA2/LADA 0/9)"),
    ("C4-LOC-01", "§2l 补充", "局部空间证据诊断 (P0 修复前向)", ["C4-LOC", "L1"], "研发资源止损归档 (外审 d1a67d7 统一口径, 不宣称普遍无空间定位能力); L23 α1.0 弱信号 (+0.0074) 留档未探索; region_pool 勘误已修, 不再投入"),
    # ---- C4-ALG: 第四章算法模块 ----
    ("C4-ALG-01", "§2d", "SPDA 语义保护域对齐 (定稿)", ["SRDA"], "四基线集 +2.2~+5.2"),
    ("C4-ALG-02", "§2e", "P4 低秩概念校准 (定稿 r=16)", ["P4", "cal_rank"], "CUB 62.28; F3 严格 DG 混合"),
    ("C4-ALG-03", "§2m", "SRDA+ 跨视图残差表征适配器 (立项)", ["SRDA+", "srda_plus", "Adapter"], "正式集成验证通过 (§2p): 独立收益两数据集 3/3 seeds 大额正 (+5.0~5.9), 修复 PACS 短板; 与 P4 冗余; 主方法结构 (I2/I3/I6) 待外审裁决"),
    # ---- C3-EXP: 第三章训练实验 (§3g–§3ba, 预注册/结果对按序编号) ----
    ("C3-EXP-01", "§3h", "E1 可信-困难象限干预 (因果检验)", ["E1"], "因果链未建立, 方案A不立项"),
    ("C3-MECH-01", "§3g", "δ–ℓ 耦合诊断: RW-DDO 的 weight avoidance 判别", [], "逃逸成立且非先验放大; 与§3h合成机制闭环"),
    ("C3-EXP-02", "§3i", "E3 方案 B: 簇级分组去冗余 + 注入扰动", ["E3"], "结构保持; 相对话语权严格不变"),
    ("C3-EXP-03", "§3l", "DDO-Dose 正则强度扫描 (加权变体统一口径)", ["DDO-Dose"], "等权最强, 加权只改工作点"),
    ("C3-EXP-04", "§3n", "DDO-Subspace 正式矩阵: 评价口径预注册", ["DDO-Subspace"], "预注册"),
    ("C3-EXP-05", "§3o", "DDO-Subspace 正式矩阵结果 (66 run)", [], "等权原始分布优于正交标架"),
    ("C3-EXP-06", "§3p", "机制对照矩阵与低剂量补充: 预注册", [], "预注册"),
    ("C3-EXP-07", "§3q", "Split 偏置对照: 预注册", [], "预注册"),
    ("C3-EXP-08", "§3r", "主线 B · Stage 0A/0B 预注册", ["Stage 0A", "Stage 0B"], "预注册"),
    ("C3-EXP-09", "§3t", "Stage 0B 第二层 + 0D 预注册", ["Stage 0D"], "预注册"),
    ("C3-EXP-10", "§3v", "Stage 0D 独立验证: 预注册", ["p1_dose"], "预注册"),
    ("C3-EXP-11", "§3w", "Stage 0D 独立验证: 结果 (21 run)", ["p1_dose"], "regret=0 (CUB)"),
    ("C3-MECH-05", "§3x", "Stage 1C 半径诊断: 预注册", ["Stage 1C", "s1c*"], "预注册"),
    ("C3-MECH-06", "§3y", "Stage 1C 半径诊断: 结果", ["s1c*"], "半径/标定"),
    ("C3-EXP-12", "§3z", "第十轮: LD-DRO 八臂训练预注册", ["LD-DRO", "ld_*"], "预注册"),
    ("C3-EXP-13", "§3ab", "SDB-204 v1.0 零训练诊断: 预注册", ["SDB-204"], "预注册"),
    ("C3-EXP-14", "§3ac", "SDB-204 v1.0 零训练诊断: 结果", ["SDB-204"], "文本侧好训练略负"),
    ("C3-EXP-15", "§3ad", "第十一轮预注册: 扩展强度 + SDB 2×2 + warmup", ["s11"], "预注册"),
    ("C3-EXP-16", "§3ae", "第十一轮结果: 扩展扫描 + SDB 2×2 + warmup", ["s11"], "已收口"),
    ("C3-MECH-07", "§3af", "Stage 0C 的 L1 梯度比补充", ["Stage 0C"], "描述性"),
    ("C3-EXP-17", "§3ag", "第十二轮预注册: ISDA 几何对照 + warmup + 选参冻结", ["s12*", "Language-ISDA"], "预注册"),
    ("C3-EXP-18", "§3ah", "第十二轮结果: ISDA 几何归因 + warmup + 选参", ["s12*", "Language-ISDA"], "几何成立"),
    ("C3-EXP-19", "§3ai", "第十二轮 P4 预注册: 跨数据集验证", ["p4"], "预注册"),
    ("C3-EXP-20", "§3aj", "第十二轮 P4 结果: 跨数据集验证", ["p4"], "已验证"),
    ("C3-ENG-01", "§3ak", "第十二轮 P3: 研究分支收口声明", [], "收口"),
    ("C3-MECH-08", "§3al", "第十二轮跨数据集总结: 几何成立, 算法门槛未过", [], "总结"),
    ("C3-AUD-01", "§3am", "第十二轮 P4 补充: 决策层概念保真度 (CUB)", ["F_rel"], "描述性"),
    ("C3-ENG-02", "§3an", "第十三轮 P0: 三处结论更正与可复现性补记", [], "更正"),
    ("C3-EXP-21", "§3ao", "第十三轮 P2 预注册: Stage 1B 的 L1/L2 × 偏置 2×2", ["Stage 1B", "s1b*"], "预注册"),
    ("C3-EXP-22", "§3ap", "第十三轮 P2 结果: L1/L2 × 偏置 (24 run)", ["s1b*"], "已收口"),
    ("C3-ENG-03", "§3aq", "第十五轮 P0: 口径更正", [], "更正"),
    ("C3-ALG-01", "§3ar", "第十五轮 P1: DDO-L2 二阶矩闭式——数学、实现与验证", ["DDO-L2 闭式", "stage1b_l2_closed"], "损失差 ≤8.3e-08"),
    ("C3-EXP-23", "§3as", "第十五轮 P2 结果: BF-L1 补齐 + L2 保真度 + 等压 C3", ["BF-L1", "C-3"], "等压 L2 +1.62"),
    ("C3-ALG-02", "§3at", "第十五轮 P3: Centered-L2 设计草案 (只设计)", ["Centered-L2"], "设计"),
    ("C3-AUD-02", "§3au", "第十六轮 P0: 数学更正 + 完整精度—语义 Pareto 前沿", ["Pareto"], "42 配置前沿"),
    ("C3-ENG-04", "§3av", "第十六轮 P1: 闭式实现完善与计时协议", ["stage1b_closed_timing"], "6→3 ms"),
    ("C3-EXP-24", "§3aw", "第十六轮 P2 预注册: Centered-L2", ["l2c"], "预注册"),
    ("C3-EXP-25", "§3ax", "第十六轮 P2 结果: Centered-L2", ["l2c"], "公共分量功能无关"),
    ("C3-EXP-26", "§3ay", "第十七轮: P0 轻量修正 + DDO-L2 跨数据集预注册", ["p4_l2"], "预注册"),
    ("C3-EXP-27", "§3az", "第十七轮 P2/P3: 四数据集最终评价与 CUB 收口 (36 run)", ["p4_l2"], "剂量稳定性跨数据集复现"),
    ("C3-ENG-05", "§3ba", "第十八轮 P0: 报告修正 + 源域选参四数据集主表", [], "选参后无稳定胜出"),
    # ---- C3-MECH 补齐早期 ----
    ("C3-MECH-02", "§3j", "第三章扩展候选门控 Stage 0 (五方向诊断收口)", ["Stage 0"], "五方向全部收口"),
    ("C3-MECH-03", "§3k", "DS-Local 诊断: v1 → v2.1", ["DS-Local"], "诊断"),
    ("C3-MECH-04", "§3m", "DDO-Subspace 准备分析: 谱与训练实现", [], "准备分析"),
]

MODULES = [
    # (统一ID, 名称, [别名], 状态短注)
    ("C3-CON-01", "语言域联合几何建模 + 同谱随机对照", ["创新点1", "G1"], "核心理论, 四数据集 3/3"),
    ("C3-CON-02", "Language-ISDA 主算法 + DDO-L2 简化变体", ["创新点2", "ISDA"], "最终候选"),
    ("C3-CON-03", "平方响应的剂量稳定性", ["创新点3"], "较强, 四数据集"),
    ("C3-CON-04", "决策层语义对齐 F_rel + Pareto 分析", ["创新点4"], "CBM 特色, 仅 CUB"),
    ("C3-CON-05", "二阶矩闭式等价计算", ["创新点5"], "理论与效率"),
    ("C3-CON-06", "warmup 线性调度", ["创新点6"], "辅助策略, 数据集依赖"),
    ("C3-CON-07", "源域增强选参协议", ["创新点7", "R_aug", "R_joint"], "协议研究 (regret=0 CUB)"),
    ("C3-ALG-03", "Hybrid-ISDA 混合椭球 (语言+视觉联合)", ["Hybrid-ISDA", "hybrid", "混合椭球"],
     "小论文主线候选; 四数据集混合−语言 +0.85~+2.10 全 3/3 正, 对 DDO 全 3/3 正; 记录 experiment_results/Hybrid-ISDA/"),
    ("C3-ALG-04", "VisCov-ISDA 视觉协方差椭球对照", ["VisCov-ISDA", "VisCov", "视觉协方差", "vis_full"],
     "对照臂; 规则一在 CUB/AWA2/LADV 高于语言椭球; 两椭球均大幅高于同谱随机 (+8.3/+8.8); 记录 experiment_results/VisCov-ISDA/"),
    ("C3-ALG-05", "HybridRand-ISDA 混合+随机语言对照", ["HybridRand-ISDA", "hybrid_rand", "lang_rank"],
     "对照臂; 检验 hybrid 中语言成分贡献; 记录 experiment_results/HybridRand-ISDA/"),
    ("C4-CON-01", "SRDA / SPDA 语义保护域对齐", ["SPDA", "SRDA", "算法C"], "核心创新, 主表口径=论文基线"),
    ("C4-CON-02", "P4 低秩概念校准", ["P4", "cal_rank"], "基础模块"),
    ("C4-CON-03", "D2 域正交补受限残差 (收口: CUB 特定)", ["D2", "cal_residual"], "完整验证终判: CUB 有效 (3/3 正, Pearson 全过) / AWA2-LADA 不成立; 不进主方法"),
    ("C4-CON-04", "局部—全局概念增强 (止损降级)", ["局部分支", "C4-LOC-01"], "Phase 1 止损触发 (免训练局部证据无前景定位); 复活需可训练致密定位头, 另行立项"),
]

ALIAS_INDEX = {}   # 别名 → 统一ID (由数据自动构建)
for sid, sec, title, aliases, status in SECTIONS:
    for a in [sec] + aliases:
        if a:
            ALIAS_INDEX[a] = sid
for mid, name, aliases, status in MODULES:
    for a in aliases:
        ALIAS_INDEX.setdefault(a, mid)


def main():
    os.makedirs("doc", exist_ok=True)
    # 按 (章, 域) 分组输出 md
    from collections import OrderedDict
    groups = OrderedDict()
    for sid, sec, title, aliases, status in SECTIONS:
        ch, dom, _ = sid.split("-")
        groups.setdefault((ch, dom), []).append((sid, sec, title, aliases, status))

    md = ["# 编号总目录 (统一注册表, 方案 A)",
          "",
          "> 2026-12-02 立表。RESULTS.md 为 append-only 权威记录——历史 § 号一律不改,",
          "> 本目录提供统一 ID ↔ 旧引用的映射层。GPT/Gemini 可继续用旧号, 查表即得。",
          "> 外审轮次 (第一~十八轮) 继续作为时间主键, 不参与本编号。",
          "",
          "## 取号规则",
          "",
          "1. 新实验/新文档向本表取**同章同域的下一序号** (如 C4-EXP-06, C4-MECH-03…);",
          "2. 注册表新增行随实验 commit 一起入库 (先于 run 更佳, 预注册纪律);",
          "3. 机器可读版: `doc/identifier_registry.json` (id / aliases / verdict / results_section);",
          "4. 代码里新增实验臂 run_tag 时, 在本表对应条目的 aliases 里登记前缀。",
          "",
          "## ID 语法",
          "",
          "`{章}-{域}-{两位序}` — 章: C3 (第三章 SL-RDO) / C4 (第四章 SRDA 与 P4+) / SYS (早期工程与闸门,",
          "章节未分的 2026-09~11 遗产); 域: ALG 算法模块 / EXP 训练实验 / MECH 机制诊断 / AUD 审计评价 /",
          "ENG 工程协议 / CON 贡献模块。", ""]

    ch_titles = {"SYS": "SYS · 早期工程与闸门 (章节未分遗产)", "C4": "C4 · 第四章 (SRDA / P4+)",
                 "C3": "C3 · 第三章 (SL-RDO)"}
    dom_titles = {"ENG": "工程协议", "EXP": "训练实验", "MECH": "机制诊断", "AUD": "审计评价",
                  "ALG": "算法模块", "CON": "贡献模块", "LOC": "局部空间诊断"}
    for (ch, dom), rows in groups.items():
        rows = sorted(rows, key=lambda r: r[0])
        md.append(f"## {ch_titles[ch]} · {dom_titles[dom]}")
        md.append("")
        md.append("| 统一 ID | RESULTS 节 | 标题 | 别名 | 判定/状态 |")
        md.append("|---|---|---|---|---|")
        for sid, sec, title, aliases, status in rows:
            al = "、".join(aliases) if aliases else "—"
            md.append(f"| **{sid}** | {sec} | {title} | {al} | {status} |")
        md.append("")

    md.append("## 贡献/创新模块 (CON)")
    md.append("")
    md.append("| 统一 ID | 模块 | 别名 | 状态 |")
    md.append("|---|---|---|---|")
    for mid, name, aliases, status in MODULES:
        md.append(f"| **{mid}** | {name} | {'、'.join(aliases)} | {status} |")
    md.append("")
    md.append("## 别名反查索引 (旧引用 → 统一 ID)")
    md.append("")
    md.append("字母系列与常见速记的映射 (完整映射见 JSON 的 alias_index):")
    md.append("")
    md.append("| 旧引用 | 统一 ID |")
    md.append("|---|---|")
    for a in sorted(ALIAS_INDEX):
        md.append(f"| {a} | {ALIAS_INDEX[a]} |")
    md.append("")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    registry = {
        "meta": {
            "created": "2026-12-02",
            "scheme": "方案A 注册表制 (用户决策)",
            "id_grammar": "{章 C3|C4|SYS}-{域 ALG|EXP|MECH|AUD|ENG|CON}-{两位序}",
            "rules": [
                "RESULTS.md append-only, 历史 § 号不改; 统一 ID 为别名层",
                "新实体取同章同域下一序号, 注册表随实验 commit 入库",
                "外审轮次 (第一~十八轮) 为独立时间主键",
                "字母系列/旧速记全部作为 aliases 保留"],
        },
        "sections": [
            {"id": sid, "results_section": sec, "title": title, "aliases": aliases,
             "chapter": sid.split("-")[0], "domain": sid.split("-")[1], "status": status}
            for sid, sec, title, aliases, status in SECTIONS],
        "modules": [
            {"id": mid, "name": name, "aliases": aliases, "status": status}
            for mid, name, aliases, status in MODULES],
        "alias_index": ALIAS_INDEX,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=1)
    print(f"[saved] {OUT_MD} ({len(SECTIONS)} 节 + {len(MODULES)} 模块, 别名 {len(ALIAS_INDEX)} 条)")
    print(f"[saved] {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
