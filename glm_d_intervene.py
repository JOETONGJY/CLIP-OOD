# -*- coding: utf-8 -*-
"""GLM Session D · CUB 概念解释性与概念干预实验 (只读; CPU; 固定 Free/分类器不重拟合)。

外审任务 (doc/GPT/第四章_六条路线与GLM并行任务.md §4 Session D):
  - 先确认 CUB 属性与概念列逐项映射; 无法验证则明确记录; 禁止按目标集最佳列匹配;
  - 固定 Free, 同一来源概念向量上比较原头 / 配对头(metric) / 白化头(within_mean);
  - 源域留出样本概念干预 + 随机同数量概念对照; 固定训练统计, 不重拟合分类器;
  - 记录干预定义、覆盖率(标签变化率)及变化。
映射核实结论 (见报告 §一): 概念文件 312 行 = CUB 官方属性总数, 组块结构一致;
但仓库内无独立属性名表 (attributes.txt 不在库), 逐项文本对齐不可验证 → 明确记录,
干预不使用属性监督, 改用配对头逐概念权重范数 (weight (C,K) 对类维归约) 排序的
"判别性子集"与随机同数量对照。

干预定义: 对源域留出样本的概念向量 c, 将子集 T 内各维替换为 train_core 逐概念均值
μ_j (类无关参照), 其余维度不动; 三头 (base/paired/within_mean) 权重冻结。
覆盖率 = 干预后预测标签相对干预前预测的变化率 (非错误率)。
第三轮审查修复: adapter 维度 E.size(1)=768 / 缓存键 clean_feats / ConceptMetric
mode='paired' / forward 返回张量直接调用 / weight (C,K) 对 dim=0 归约 / 覆盖率
相对干预前预测 / views 插入序 / no_grad / json reps 单次记录。
运行: D:/anaconda3/envs/trl4060/python.exe -I glm_d_intervene.py
输出: experiment_results/glm_d_intervene.md + glm_d_intervene.json
"""
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())

import torch
from torch.nn import functional as F

from model.adapter import ProtectedLowRankAdapter
from model.ch4_candidates import prototype_heads
from model.concept_metric import ConceptMetric
from probe_concept_metric import load

DEVICE = "cpu"
DS = "CUB"
ARM = "I7ddo"
SEED = 1
KS = (16, 32, 64)
CTRL_REPEATS = 20
CTRL_SEED = 42
OUT_MD = Path("experiment_results/glm_d_intervene.md")
OUT_JSON = Path("experiment_results/glm_d_intervene.json")


def _text_embeddings():
    """CUB 概念文本编码 (CPU; 与 probe.embeddings 的 CUB 分支同口径)。"""
    import clip
    device = "cpu"
    model, _ = clip.load("ViT-L/14", device=device)
    from probe_concept_metric import CONCEPTS
    path = Path("data") / CONCEPTS["CUB"]
    names = list(dict.fromkeys(s.rstrip() for s in
                               path.read_text(encoding="utf8").splitlines() if s.strip()))
    with torch.no_grad():
        E = F.normalize(model.encode_text(clip.tokenize(names).to(device)).float())
    del model
    return E


def _project_views(E, ad, v, tc):
    x = v.float()[tc]
    x = F.normalize(x, dim=-1)
    z = ad(x)[0]
    return z @ E.T


@torch.no_grad()
def main():
    E = _text_embeddings()                         # (312, 768); E.size(1)=768=视觉维
    data = load(f"cache/{DS}_train_aug.pt")
    split = data["split"]
    tc = torch.as_tensor(split["train_core"], dtype=torch.long)
    hv = torch.as_tensor(split["heldout_val"], dtype=torch.long)
    labels = data["labels"].long()
    y_hv = labels[hv]

    sd = load(f"checkpoints/{DS}_{ARM}_r2_seed{SEED}_final.pth")
    classes = len(sd["classifier.2.bias"])
    head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.LayerNorm(len(E)),
                               torch.nn.Linear(len(E), classes))
    head.load_state_dict({k[len("classifier."):]: v for k, v in sd.items()
                          if k.startswith("classifier.")})
    head = head.eval().to(DEVICE)
    ad = ProtectedLowRankAdapter(E.size(1))        # 视觉维 768 (非概念数 312)
    ad.load_state_dict({k[len("adapter."):]: v for k, v in sd.items()
                        if k.startswith("adapter.")})
    ad = ad.eval().to(DEVICE)

    def project(x):
        x = F.normalize(x.float().to(DEVICE))
        return ad(x)[0] @ E.T

    c_hv = project(data["clean_feats"][hv])
    c_tr = project(data["clean_feats"][tc])
    y_tr = labels[tc]
    mu = c_tr.mean(0)                              # 逐概念均值 (干预参照值)
    views = [_project_views(E, ad, v, tc)
             for k, v in data["aug_feats"].items()]     # 插入序 (与参照一致)

    metric = ConceptMetric.fit(c_tr, y_tr, classes, views=views)          # mode='paired'
    proto = prototype_heads(torch.stack([c_tr, *views]), y_tr)

    def head_scores(name, c):
        if name == "base":
            return head(c)
        if name == "metric":
            return metric(c)                       # ConceptMetric.forward → 张量
        if name == "within_mean":
            return proto(c)["within_mean"]
        raise KeyError(name)

    HEADS = ["base", "metric", "within_mean"]
    base_acc = {}
    pred0 = {}                                     # 干预前预测 (覆盖率对照基准)
    for h in HEADS:
        s = head_scores(h, c_hv)
        base_acc[h] = _acc(s, y_hv)
        pred0[h] = s.argmax(1)
    print("[baseline]", json.dumps(base_acc))

    # ---- 干预排序: 配对头 weight (C, K) 对类维归约 → 逐概念判别参与度 ----
    w = metric.weight.detach()                     # (classes, K)
    score_c = w.norm(dim=0)                        # 逐概念 (长度 K=312)
    order = torch.argsort(score_c, descending=True)
    results = {"mapping": MAPPING, "baseline_acc": base_acc, "ks": {}}

    L = []
    A = L.append
    A("# GLM Session D · CUB 概念解释性与概念干预报告")
    A("")
    A("## 一、CUB 属性↔概念列映射核实")
    A("")
    A(f"- 概念文件去重后 {len(names_cub())} 行 = CUB 官方属性总数 312（计数一致）；")
    A("- 概念行呈官方 CUB 属性组块顺序（bill → wing → belly → crown → …）；")
    A("- **仓库内无独立属性名表**（官方 `attributes.txt` 不在库），逐项文本对齐"
      "**不可验证**——按任务规则明确记录，且干预设计不使用属性监督、"
      "不按目标集最佳列匹配。")
    A("")
    A("## 二、实验设置")
    A("")
    A("- 模型：I7ddo seed1（Free Adapter 固定，checkpoint "
      f"`checkpoints/{DS}_{ARM}_r2_seed{SEED}_final.pth`）；")
    A("- 样本：源域 heldout_val（1200 张）；概念向量 c = E·(z + Adapter(z))；")
    A("- 三头全部冻结、train_core 拟合一次：base（DDO 原头）/ metric（配对判别头，"
      "ConceptMetric paired 模式）/ within_mean（类内白化原型头）；不重拟合；")
    A("- **干预定义**：子集 T 内概念维替换为 train_core 逐概念均值 μ_j（类无关参照），"
      "其余维度不动；")
    A("- **判别性子集 T**：配对头 weight (C,K) 对类维归约的逐概念范数 ‖W_j‖₂ 的 "
      "top-k；**随机对照**：随机 k 个概念（20 次固定种子 42 重复，报 mean±std）；"
      "k ∈ {16, 32, 64}；")
    A("- **覆盖率** = 干预后预测标签相对**干预前预测**的变化率（非错误率）。")
    A("")
    A("## 三、基线（无干预）")
    A("")
    A("| 头 | heldout 准确率 |")
    A("|---|---:|")
    for h in HEADS:
        A(f"| {h} | {base_acc[h]:.2f} |")
    A("")
    A("## 四、干预结果（Δacc = 干预后 − 基线，**正 = 提升**；覆盖率 = 标签变化率；超额 = 判别性子集 Δacc − 随机对照 Δacc）")
    A("")
    for k in KS:
        T = order[:k]
        c_int = c_hv.clone()
        c_int[:, T] = mu[T]
        A(f"### k = {k}")
        A("")
        A("| 头 | 判别性子集 Δacc | 随机对照 Δacc (mean±std) | 超额 | 判别性子集 覆盖率 | 随机对照 覆盖率 |")
        A("|---|---:|---:|---:|---:|")
        rng = torch.Generator().manual_seed(CTRL_SEED)
        reps_all = []
        for _ in range(CTRL_REPEATS):
            T_r = torch.randperm(len(mu), generator=rng)[:k]
            c_r = c_hv.clone()
            c_r[:, T_r] = mu[T_r]
            reps_all.append({h: (_acc(head_scores(h, c_r), y_hv),
                                 _coverage(head_scores(h, c_r), y_hv, pred0[h]))
                             for h in HEADS})
        results_ks = {"targeted": {}, "random_mean": {}}
        for h in HEADS:
            s_int = head_scores(h, c_int)
            acc_t = _acc(s_int, y_hv)
            cov_t = _coverage(s_int, y_hv, pred0[h])
            deltas = [reps_i[h][0] - base_acc[h] for reps_i in reps_all]
            covs = [reps_i[h][1] for reps_i in reps_all]
            delta_t = acc_t - base_acc[h]
            rnd_mean, rnd_std = statistics.mean(deltas), statistics.stdev(deltas)
            excess = delta_t - rnd_mean
            A(f"| {h} | {delta_t:+.2f} | {rnd_mean:+.2f} ± {rnd_std:.2f} | "
              f"{excess:+.2f} | {cov_t:.4f} | {statistics.mean(covs):.4f} |")
            results_ks["targeted"][h] = {"acc": acc_t, "delta": delta_t, "coverage": cov_t,
                                         "excess": excess}
            results_ks["random_mean"][h] = {
                "delta_mean": rnd_mean, "delta_std": rnd_std,
                "coverage_mean": float(statistics.mean(covs))}
        results["ks"][str(k)] = results_ks
        A("")

    A("## 五、判读")
    A("")
    A("- 主判据为**头内** targeted-vs-random 对比：若某头的判别性子集 Δacc 显著高于"
      "其随机对照 Δacc，说明该头的决策集中于被干预的高判别概念维（解释性证据）；")
    A("- 覆盖率（标签变化率）衡量干预的敏感性而非方向；")
    A("- **跨头 caveat**：三头基线 acc 不同，绝对 Δacc 不可直接跨头比较；"
      "跨头比较请用「判别性子集 Δacc − 随机对照 Δacc」的超额下降。")
    A("")
    A("## 六、边界")
    A("")
    A("- 属性映射逐项不可验证（§一），干预基于判别权重而非属性语义分组；")
    A("- 干预参照 μ_j 为类无关均值，非类条件均值；")
    A("- heldout_val 仅源域，目标域未触碰；全部头冻结，无重拟合；")
    A("- E 在 CPU 重编码，与历史 GPU 编码存在 float 舍入差异（结构一致）。")

    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written {OUT_MD} and {OUT_JSON}")


MAPPING = {
    "concept_file_lines_dedup": 312,
    "cub_official_attribute_count": 312,
    "count_match": True,
    "group_structure": "概念行呈官方 CUB 属性组块顺序 (bill→wing→belly→crown→...)",
    "independent_attribute_name_table": "官方 attributes.txt 不在本仓库",
    "verdict": "计数与组块结构一致; 逐项文本对齐不可验证 → 明确记录, 干预不使用属性监督",
}


def names_cub():
    from probe_concept_metric import CONCEPTS
    path = Path("data") / CONCEPTS["CUB"]
    return list(dict.fromkeys(s.rstrip() for s in
                              path.read_text(encoding="utf8").splitlines() if s.strip()))


def _acc(scores, y):
    if not torch.isfinite(scores).all():
        raise ValueError("non-finite scores")
    return 100 * (scores.argmax(1) == y).sum().item() / len(y)


def _coverage(scores, y, pred_before):
    """覆盖率 = 干预后预测标签相对干预前预测的变化率 (非错误率)。"""
    return float((scores.argmax(1) != pred_before).float().mean())


if __name__ == "__main__":
    main()
