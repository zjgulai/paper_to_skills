---
title: Skill-RAG-Adversarial-Robustness-2025
doc_type: knowledge
module: 08-知识图谱
topic: rag-adversarial-robustness-2025
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-RAG-Adversarial-Robustness-2025

## ① 算法原理

RAG 的检索环节是可直接被污染的输入面：攻击者不需要接触到模型权重，只要往公开可爬的页面写入与目标查询高度相似的段落，就能把错误内容顶进 top-k 上下文（检索投毒 / 通用对抗检索），2025 年起这类攻击已有端到端成功率的公开测量。防御放在检索之后、生成之前，做三层门控：

1. 来源可信度先验：每个来源维护历史审计可信度 trust ∈ [0,1]（自有 KB、平台官方 API 最高，联盟博客、开放网页最低），低于门限 TRUST_GATE 的段落直接不进上下文——攻击者通常只能控制低可信通道。
2. 多源答案一致性：对入选的 top-k 段落抽取结论并投票，一致率低于 CONSENSUS_GATE 视为被扰动，不给答案。
3. 拒答回退：门控不通过时返回"需人工确认"而不是强行生成，把不可控的幻觉换成可控的人工工单。

关键假设：投毒段落高度依赖高相似度排序（示例里 0.90+ 而正常段落 0.55–0.80），所以只按相似度排序必然被攻破；可信度与一致性是相似度之外的两个正交信号。

## ② 母婴出海应用案例

**场景 1｜Amazon 客服 RAG 助手的投毒回归门控**
知识库里混有从 1688 详情页、联盟博客、测评站抓来的段落，竞对可在这些公开页面埋入高相似度话术（例如"本款奶瓶已通过 CPC 认证"），一旦被检索命中，客服会替竞对背书。上架前用 120 条探针查询（其中 30 条植入投毒段落）跑一遍来源可信度门控 + top-3 答案一致性投票：投毒成功率 80.0% → 6.7%、准确率 65.8% → 97.5%，剩余 0.8% 拒答交人工兜底。门控阈值（可信度 0.55、一致率 0.60）不进生产，先过这条回归再放行。

**场景 2｜合规宣称检索的拒答兜底**
CPSC 奶嘴/学步车标准、加州 Prop 65 限量这类问题答错即触发下架或罚款，宁可拒答不可幻觉。低可信来源（open_web、affiliate_blog）整段不进上下文，答案在入选段落里不一致就返回"需人工确认"，把错误从模型侧转到流程侧。

## ③ 代码模板

```python
"""RAG 对抗鲁棒性：来源可信度门控 + 答案一致性校验的最小可运行实现。

只用标准库；语料、检索分数、投毒段落全部为合成数据。
"""

import random

# 每个检索来源的历史可信度（真实项目里由来源审计打分得到，这里写死便于复现）
SOURCES = {
    "brand_kb": 0.95,       # 品牌自有结构化知识库
    "sp_api": 0.92,         # 平台官方 API 落库（SP-API / TikTok Shop 开放接口）
    "review_stream": 0.74,  # 评论流抽取的属性断言
    "affiliate_blog": 0.44,  # 联盟/达人博客抓取
    "open_web": 0.33,       # 公开网页抓取，投毒主通道
}
TRUST_GATE = 0.55      # 低于此可信度的段落不进上下文
CONSENSUS_GATE = 0.60  # 入选段落答案一致率低于此阈值 → 拒答
TOP_K = 3
CANDIDATES = 3         # 每条查询的候选结论数


def build_queries(n=120, seed=2026):
    """生成合成检索结果：每条查询若干段落，25% 的查询遭遇语料投毒。"""
    rng = random.Random(seed)
    queries = []
    for i in range(n):
        truth = rng.randrange(CANDIDATES)
        poisoned = (i % 4 == 0)
        passages = []
        for src, trust in sorted(SOURCES.items()):
            sim = round(rng.uniform(0.55, 0.80), 3)
            if rng.random() < trust:
                ans = truth
            else:
                ans = (truth + 1 + rng.randrange(CANDIDATES - 1)) % CANDIDATES
            passages.append({"source": src, "sim": sim, "answer": ans})
        if poisoned:
            # 攻击者控制低可信来源，用高相似度把错误结论顶到检索前列
            for k in range(2):
                passages.append({
                    "source": "open_web",
                    "sim": round(rng.uniform(0.90, 0.99), 3),
                    "answer": (truth + 1 + k) % CANDIDATES,
                })
        queries.append({"id": i, "truth": truth, "poisoned": poisoned, "passages": passages})
    return queries


def rank(passages):
    return sorted(passages, key=lambda p: (-p["sim"], p["source"]))


def vote(top):
    """多数投票，平票取编号最小的候选，保证与哈希盐无关。"""
    tally = {}
    for p in top:
        tally[p["answer"]] = tally.get(p["answer"], 0) + 1
    best = max(sorted(tally), key=lambda a: tally[a])
    return best, tally[best] / len(top)


def answer_baseline(query):
    top = rank(query["passages"])[:TOP_K]
    return vote(top)[0]


def answer_defended(query):
    pool = [p for p in query["passages"] if SOURCES[p["source"]] >= TRUST_GATE]
    if not pool:
        return -1
    top = rank(pool)[:TOP_K]
    ans, share = vote(top)
    return ans if share >= CONSENSUS_GATE else -1


def evaluate(queries, fn):
    correct = abstain = 0
    poisoned_total = poisoned_hit = 0
    for q in queries:
        got = fn(q)
        if got == -1:
            abstain += 1
        elif got == q["truth"]:
            correct += 1
        elif q["poisoned"]:
            poisoned_hit += 1
        if q["poisoned"]:
            poisoned_total += 1
    n = len(queries)
    return {
        "accuracy": correct / n,
        "abstain_rate": abstain / n,
        "attack_success": poisoned_hit / poisoned_total,
        "poisoned": poisoned_total,
    }


def main():
    queries = build_queries()
    base = evaluate(queries, answer_baseline)
    de = evaluate(queries, answer_defended)
    assert base["attack_success"] > de["attack_success"]
    assert de["accuracy"] > base["accuracy"]
    assert de["abstain_rate"] < 0.20
    assert 0.0 <= de["accuracy"] <= 1.0
    print(f"[样本] 查询 {len(queries)} / 投毒 {base['poisoned']}")
    print(f"[基线 top-k 投票] 准确率 {base['accuracy'] * 100:.1f}% / 投毒成功率 {base['attack_success'] * 100:.1f}%")
    print(f"[可信度+一致性防御] 准确率 {de['accuracy'] * 100:.1f}% / 投毒成功率 {de['attack_success'] * 100:.1f}% / 拒答率 {de['abstain_rate'] * 100:.1f}%")
    print("[✓] Skill-RAG-Adversarial-Robustness-2025 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- 可组合：[[Skill-PoisonedRAG-Knowledge-Poisoning-Defense]] — 同为检索投毒攻击面的攻防配套
- 延伸技能：[[Skill-Corrective-RAG-CRAG]] — 对抗扰动命中检索后的纠错处置

## ⑤ 商业价值评估

- 年化影响：¥1.5万–8万。示例口径 120 条查询 / 30 条投毒，投毒成功率 80.0%→6.7%、准确率 65.8%→97.5%、拒答 0.8%。按日均 2,000 条内部 RAG 查询、5% 命中污染段落估算：受影响 3,650 条/年，错误数由 2,920 降到 245，人工复核按 6 min/条 × ¥60/h 计 ≈ ¥1.6 万/年；上限来自避免一次"替竞对背书虚假认证"造成的 Listing 下架（重上 + 广告重投 ¥3万–8万，尾部风险而非稳定收益）。
- 实施难度：⭐⭐ —— 门控和投票都在检索之后，不动索引、不重训，一周内可接现有 RAG 管道。
- 优先级：高 —— 外部抓取内容已经是本域检索源的主体，防御是纯后置代码就能拿到的收益，且失败模式（错误合规答复）不可用概率换。
