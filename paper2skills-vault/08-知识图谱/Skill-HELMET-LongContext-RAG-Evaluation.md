---
title: Skill-HELMET-LongContext-RAG-Evaluation
doc_type: knowledge
module: 08-知识图谱
topic: helmet-longcontext-rag-evaluation
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-HELMET-LongContext-RAG-Evaluation

## ① 算法原理

长上下文 RAG 评测（HELMET 一类基准）把"**能塞进去**"和"**用得上**"当成两件事量：同一批检索文档，换顺序、换条数，模型答案质量并不等价。评测脚手架固定四件事：

1. **任务族**：输入归属（答案能追溯到哪篇文档）、问答、摘要、少样本学习——同一模型在四族上的退化幅度不同，单看问答会低估风险。
2. **自变量**：文档条数 n、目标文档落位 p、拼接后的上下文长度。
3. **判分**：LLM-as-judge 对参考答案打分，配人工抽检校准。
4. **报告口径**：按落位分桶的命中曲线。经验形态是 **U 型**——首尾落位明显好于正中间，且 n 增大时整条曲线整体下移。

与 Skill-RAGAS-RAG-Evaluation-Framework 的分工：RAGAS 量"召回回来的东西对不对"，本技能量"召回对了、塞进去之后模型还读得到吗"。③ 给出可跑的代理评测器（相关性 × 位置 U 型权重 × 长度惩罚），把落位与截断长度直接做成可比数字。

## ② 母婴出海应用案例

**场景 1｜独立站 + TikTok Shop 客服知识库问答上线前评测**

客服机器人挂 8 类知识文档（过敏原与段数适用性、CPC/GCC 认证、宽口/标准口奶瓶兼容表、退货政策、跨境时效）。研发图省事把召回结果原序拼进上下文：③ 示例里 24 篇文档、目标文档落在第 12 位，期望命中只有 **0.2247**，而同一条文档落在首位或末位是 **0.3945**（中段比首尾低 43%）；把长度从 24 篇压到 4 篇（目标保持首位）期望命中从 0.3945 回到 **0.6116**。决策动作：上线前加一层相关性精排 + 截断 top-4，期望命中 **0.2247 → 0.6116（+0.3869，相对 +172.2%）**，代价是每轮少注入 20 篇噪声文档。

**场景 2｜Amazon Listing 合规问答的落位回归**

法规文档（CPC 证书、婴幼用品强制标识）在长上下文里被商品描述挤到中段，模型答"该产品无需 CPC"这类高危错误。用 ③ 的落位扫描对每次知识库更新跑一遍回归：任何让强制合规文档落到中段的召回策略调整，先拦下来再上线。

## ③ 代码模板

```python
"""长上下文 RAG 代理评测：文档相关性 x 位置 U 型衰减 x 长度惩罚 -> 期望命中分。

shortcut: 位置衰减与长度惩罚是假设参数（复刻 long-context 评测观察到的 U 型退化），
用于在离线标注集上比较拼接与精排策略；上线前须换成真实 LLM 判分。
"""
import re

CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z0-9]+")
EDGE_BONUS = 0.45   # 正中间相对首尾损失的命中概率
LEN_PENALTY = 0.03  # 每多塞一篇文档的单篇命中概率衰减

DOCS = {
    "doc_allergen": "3 段 奶粉 牛奶 蛋白 过敏 婴幼儿 配方 过敏原 提示",
    "doc_cert_cpc": "CPC 认证 儿童产品证书 美国 亚马逊 婴幼儿用品 要求",
    "doc_warmer": "暖奶器 恒温 40 度 母乳 营养 使用方法",
    "doc_stroller": "婴儿推车 避震 折叠 登机 重量 限制",
    "doc_return": "退货政策 30 天 无理由 美国站 FBA 移除",
    "doc_bottle": "奶瓶 口径 宽口 标准口 奶嘴 尺码 对照",
    "doc_ship": "跨境物流 时效 海运 空运 海外仓 入库",
    "doc_vitamin": "维生素 D 滴剂 剂量 婴幼儿 补充",
}
POOL = sorted(DOCS)


def tokenize(text):
    return set(CJK.findall(text)) | {t.lower() for t in LATIN.findall(text)}


def relevance(query, doc):
    """相关性 = 查询与文档的 token 重合比例（示例召回器，生产中换成向量分数）。"""
    qt = tokenize(query)
    if not qt:
        return 0.0
    return len(qt & tokenize(DOCS[doc])) / len(qt)


def pos_weight(pos, n):
    """U 型位置权重：首尾 1.0，正中间 1-EDGE_BONUS。"""
    if n <= 1:
        return 1.0
    center = min(pos, n - 1 - pos) / ((n - 1) / 2.0)  # 0=贴边, 1=正中间
    return 1.0 - EDGE_BONUS * center


def len_factor(n):
    return 1.0 / (1.0 + LEN_PENALTY * max(0, n - 1))


def build_sequence(n, gold, pos):
    """拼出长度恰为 n 的上下文：目标文档落在 pos，其余位置按文档池轮转填充。"""
    rest = [POOL[i % len(POOL)] for i in range(n * 2) if POOL[i % len(POOL)] != gold][: n - 1]
    return (rest[:pos] + [gold] + rest[pos:])[:n]


def expected_hit(query, seq, gold):
    n = len(seq)
    pos = seq.index(gold)
    return relevance(query, gold) * pos_weight(pos, n) * len_factor(n), pos


def rerank(query, k):
    return sorted(POOL, key=lambda d: (-relevance(query, d), d))[:k]


def main():
    query = "牛奶蛋白过敏的宝宝能喝 3 段奶粉吗 过敏原"
    gold = "doc_allergen"
    others = [d for d in POOL if d != gold]

    raw = build_sequence(24, gold, 12)          # 未精排：召回 24 篇全塞，目标落在正中间
    hit_raw, pos_raw = expected_hit(query, raw, gold)
    short = rerank(query, 4)                     # 相关性精排并截断 top-4
    hit_rer, pos_rer = expected_hit(query, short, gold)
    sweep = [(p, expected_hit(query, build_sequence(24, gold, p), gold)[0]) for p in (0, 6, 12, 23)]
    decay = [(n, expected_hit(query, build_sequence(n, gold, 0), gold)[0]) for n in (4, 8, 16, 24)]

    print(f"相关性：目标文档={relevance(query, gold):.4f} 其余文档均值="
          f"{sum(relevance(query, d) for d in others) / len(others):.4f}")
    print(f"未精排（24 篇，目标落位={pos_raw}）期望命中={hit_raw:.4f}")
    print(f"精排截断 top-4（目标落位={pos_rer}）期望命中={hit_rer:.4f} 提升={hit_rer - hit_raw:+.4f}"
          f"（相对提升={(hit_rer / hit_raw - 1) * 100:.1f}%）")
    for pos, sc in sweep:
        print(f"24 篇落位扫描：位置={pos} 期望命中={sc:.4f}")
    for n, sc in decay:
        print(f"首位落位长度扫描：n={n} 期望命中={sc:.4f}")

    assert len(raw) == 24 and len(short) == 4, "上下文长度应与设定一致"
    assert pos_rer == 0 and hit_rer > hit_raw, "精排截断应把目标推到首位并提升期望命中"
    assert sweep[0][1] > sweep[2][1] and sweep[3][1] > sweep[2][1], "首尾落位应优于正中间落位"
    assert all(decay[i][1] > decay[i + 1][1] for i in range(len(decay) - 1)), "同落位塞得越长期望命中越低"
    assert relevance(query, gold) > max(relevance(query, d) for d in others), "目标文档应是最相关的一篇"
    assert gold in short and hit_raw > 0.0, "精排保留目标且分数落在 (0,1]"
    print("[✓] Skill-HELMET-LongContext-RAG-Evaluation 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- 对照技能：[[Skill-RAGAS-RAG-Evaluation-Framework]] — 同为 RAG 评测，RAGAS 偏检索质量指标
- 可组合：[[Skill-LongRAG-Long-Context-Hybrid]] — 长上下文混合策略正是 HELMET 的被测对象

## ⑤ 商业价值评估

- **ROI 预估**：年化 **2.5–4.0 万元**（中性约 3.0 万元）。推导：独立站 + TikTok Shop 年客服工单 4.8 万单，走知识库问答的占 35% ≈ 1.68 万单；③ 的期望命中 0.2247 → 0.6116 不直接等于答对率，保守按自助解决率 +5pp 计 → 840 单/年 × 人工处理 8 元 ≈ 0.7 万元；其余来自风险规避——段数/过敏建议答错引发的退货与投诉，单次处理成本 0.5–2 万元、年暴露 1–1.5 次，风险下降 40%–60% → 1.8–2.4 万元。
- **实施难度**：⭐⭐⭐☆☆。③ 是零依赖的代理评测脚手架，可直接跑落位与长度扫描；换成真实评测需要 LLM-as-judge 调用与 100–200 条标注问答，约 2 周。
- **优先级**：高。母婴的过敏原与月龄建议出错，品牌与合规代价远高于客服工时；而且"24 篇全塞进长上下文"这类冲动上线，必须有一把落位尺子拦住。
