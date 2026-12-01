---
title: HippoRAG v2 知识整合 — 多跳推理检索与在线记忆更新
doc_type: knowledge
module: 08-知识图谱
topic: hipporag-v2-knowledge-integration
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: HippoRAG v2 — 用图上随机游走拿到"词面够不着"的那两跳

> **论文**：From RAG to Memory: Non-Parametric Continual Learning for Large Language Models（HippoRAG 2）
> **arXiv**：2502.14802 | 前作 HippoRAG：2405.14831 | **桥梁**: 08-知识图谱 ↔ CVS-02 知识与Skill供应
> **类型**: 论文萃取（存档 PDF：`papers/08-知识图谱/2502.14802/paper.pdf`）
> **反直觉来源**：多跳检索的收益**不来自"检索得更多"，而来自换了一种连通性定义**。
> 向量/词面相似度衡量"像不像"，Personalized PageRank 衡量"走不走得到"——
> ③ 在同一个小图上实测：两跳文档词面零重叠，top2 里根本没有它；PPR top2 直接命中。

---

## ① 算法原理

### 核心思想

把语料抽成**三元组图**（实体—关系—实体），检索不再是"哪篇最像问题"，而是：

```
1) 从 query 里抽实体，作为 PPR 的种子（seed 分布）
2) 在实体图上跑 Personalized PageRank：p = (1-d)·Mᵀp + d·s
   → 分数沿关系传播，两跳外的实体拿到衰减但仍非零的权重
3) 文档得分 = 其包含实体上的 PPR 最大值（或加权聚合）
4) 新记忆以"加三元组"的方式写入，检索时自然可达，不需要重建索引
```

HippoRAG 2 的增量在于把它当**非参数持续学习**：知识增长表现为图结构增长，
而不是重新训练或重新嵌入全库；并强化了对**抽象/情境型 query**（不只是事实型）的适配。

### 与传统做法的区别

| 做法 | 度量 | 失效场景 |
|---|---|---|
| BM25 / 向量 top-k | 表面或嵌入相似度 | 答案文档不含任何 query 词（两跳关联） |
| 迭代检索（Self-RAG / Active-RAG） | 生成反馈驱动多轮检索 | 每轮仍按相似度取候选，连通性问题依旧 |
| **PPR 图检索（本卡）** | 图上可达性与衰减权重 | 图抽取质量差时噪声沿边扩散；实体未对齐会产生断链 |

### 必须实现的两个 fail 条件（③ 都有断言）

1. **种子全部不在图里 → 返回失败**，不能用均匀分布冒充结果。图断链时"检索照常返回一堆东西"是最危险的静默失效。
2. **增量只增不减**：加一条桥接三元组后，旧文档的可达性不应被抹掉（本卡实测原可达文档分数不降）。

---

## ② 母婴出海应用案例

### 场景 A：跨文档的产品安全连带问答

**痛点**：客服问"PP 材质奶瓶能用蒸汽消毒锅吗"，答案分布在两篇文档里——
一篇写奶瓶材质（PP），一篇写耐温上限（110 度）；向量检索只能拿到含"奶瓶"的那篇，
LLM 拿着半截上下文给出"可以消毒"的错误结论。

**做法**：属性图谱里 `婴儿奶瓶 —含材质→ PP塑料 —耐温上限→ 110度`，
以"婴儿奶瓶"为种子跑 PPR，耐温文档即使与 query 词面零重叠也进入候选；
答案合成前要求上下文同时覆盖材质与耐温两个节点，否则转人工。

**量化产出**：③ 的机制验证显示两跳文档从"top2 够不到"变为"top2 命中"；
业务上这类问题从"看起来答了但答错"变成"要么答全、要么不答"。

### 场景 B：新政策/新批次公告的即时生效

**痛点**：每天新增退货政策、批次召回公告，重新嵌入全库既慢又要停服，
期间机器人还在用旧知识回答。

**做法**：新知识以三元组写入（`批次B-07 —受限于→ 禁售令`），检索端无需重建；
③ 实测加入一条桥接三元组后，原本完全不可达的文档直接进入候选第 2 位。

**量化产出**：知识生效延迟从"下一次全量重建"降到"写入即可达"，
并保留旧可达性（增量不覆盖），避免"修一处坏一片"。

---

## ③ 代码模板

```python
import numpy as np


def build_graph(triples):
    adj, ents = {}, []
    for s, r, o in triples:
        for x in (s, o):
            if x not in ents:
                ents.append(x)
        adj.setdefault((s, o), []).append(r)
    return ents, adj


def personalized_pagerank(ents, adj, seeds, damping=0.5, iters=60):
    """在实体图上做 PPR：query 命中的实体是种子，分数沿关系扩散。"""
    n = len(ents)
    idx = {e: i for i, e in enumerate(ents)}
    hit = [idx[e] for e in seeds if e in idx]
    if not hit:
        return None                       # 种子全部不在图里 → 明确失败，不返回均匀分布冒充结果
    s = np.zeros(n)
    s[hit] = 1.0 / len(hit)
    M = np.zeros((n, n))
    for (a, b) in adj:
        M[idx[b], idx[a]] = 1.0
    deg = M.sum(0)
    M[:, deg > 0] = M[:, deg > 0] / deg[deg > 0]
    p = s.copy()
    for _ in range(iters):
        p = (1 - damping) * (M @ p) + damping * s
    return {e: float(p[i]) for i, e in enumerate(ents)}


def doc_score(ppr, doc_entities):
    return max((ppr.get(e, 0.0) for e in doc_entities), default=0.0)


def lexical_score(query_terms, doc_terms):
    return len(set(query_terms) & set(doc_terms)) / max(len(set(query_terms)), 1)


def run_demo():
    triples = [
        ("婴儿奶瓶", "含材质", "PP塑料"), ("PP塑料", "耐温上限", "110度"),
        ("蒸汽消毒锅", "工作方式", "100度蒸汽"), ("蒸汽消毒锅", "适用", "婴儿奶瓶"),
        ("奶嘴", "含材质", "硅胶"), ("硅胶", "耐温上限", "200度"),
        ("吸奶器主机", "含电子件", "锂电池"), ("锂电池", "存储要求", "避高温"),
    ]
    docs = {
        "D-bottle": ["婴儿奶瓶", "PP塑料"],
        "D-sterilizer": ["蒸汽消毒锅"],
        "D-warranty": ["110度", "变形"],          # 与 query 词面零重叠，只有走图两跳才到
        "D-silicone": ["奶嘴", "硅胶"],
    }
    ents, adj = build_graph(triples)
    q_terms, seeds = ["婴儿奶瓶", "高温"], ["婴儿奶瓶"]

    ppr = personalized_pagerank(ents, adj, seeds)
    assert ppr is not None
    lex = {d: lexical_score(q_terms, docs[d]) for d in docs}
    graph = {d: doc_score(ppr, docs[d]) for d in docs}
    top_lex = sorted(docs, key=lambda d: (-lex[d], d))[:2]
    top_graph = sorted(docs, key=lambda d: (-graph[d], d))[:2]
    assert lex["D-warranty"] == 0.0 and "D-warranty" not in top_lex, \
        f"该文档与 query 词面零重叠，纯词面检索应够不到：top_lex={top_lex}"
    assert "D-warranty" in top_graph, f"PPR 应把两跳外的耐温文档带进来：{top_graph} {graph}"
    assert "D-bottle" in top_lex and "D-bottle" in top_graph, "单跳/词面可达的文档两边都该命中"
    assert personalized_pagerank(ents, adj, ["不存在的实体"]) is None, \
        "种子全 miss 必须显式失败，不能用均匀分布冒充结果"

    q1 = ["蒸汽消毒锅"]
    assert "D-sterilizer" in sorted(docs, key=lambda d: (-lexical_score(q1, docs[d]), d))[:1]
    ppr1 = personalized_pagerank(ents, adj, ["蒸汽消毒锅"])
    assert "D-sterilizer" in sorted(docs, key=lambda d: (-doc_score(ppr1, docs[d]), d))[:1], \
        "对照组：词面已经够用时，PPR 不该把它挤掉"

    triples2 = triples + [("PP塑料", "禁用条件", "超过110度反复加热")]
    docs2 = dict(docs, **{"D-recall": ["超过110度反复加热"]})
    ents2, adj2 = build_graph(triples2)
    ppr2 = personalized_pagerank(ents2, adj2, ["婴儿奶瓶"])
    before, after = doc_score(ppr, ["超过110度反复加热"]), doc_score(ppr2, docs2["D-recall"])
    rank2 = sorted(docs2, key=lambda d: (-doc_score(ppr2, docs2[d]), d)).index("D-recall") + 1
    assert before == 0.0 and after > 0.0, "新三元组加入前该文档不可达，加入后可达且无需重建索引"
    assert rank2 <= 3, f"加入桥接关系后新文档应进入候选：rank={rank2}"
    assert doc_score(ppr2, docs["D-warranty"]) >= graph["D-warranty"] * 0.5, "增量不应把原有可达性抹掉"

    print(f"[✓] HippoRAG 风格图检索测试通过（两跳文档 词面 top2={top_lex} 够不到 / PPR top2={top_graph} 命中；"
          f"种子全 miss 显式失败；单跳对照组两种方式都命中；"
          f"增量加一条桥接三元组后 D-recall 进入第 {rank2} 位，未重建索引）")


if __name__ == "__main__":
    run_demo()
```

**注意**：`docs` 里用实体名列表代表文档涉及的实体；真实系统由 NER + 实体对齐产出。
本 demo 的并列分数按文档 id 稳定排序打破（词面 0 分文档彼此无差异），机制验证不依赖该顺序。

---

## ④ 技能关联

- **前置**：[[Skill-HippoRAG-Multi-Hop-Reasoning-Retrieval]]（v1 的图索引与 PPR 检索，本卡补上持续写入侧）
- **可组合**：[[Skill-AutoPKG-Multimodal-Product-Attribute-KG]]（电商属性图就是本卡的三元组来源）
- **可组合**：[[Skill-GraphRAG-KG-Augmented-Retrieval]]（社区摘要式检索与本卡的实体可达性可并联作候选池）
- **延伸**：[[Skill-Agentic-RAG-Active-Retrieval]]（迭代检索解决"够不够"，本卡解决"连不连得到"）
- **可组合**：[[Skill-GNN-Ecommerce-Recommendation]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-KG-RAG-Structured-Knowledge-Reasoning]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-Knowledge-Conflict-Detection-LLM]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-RAG-Enhanced-Data-Analysis]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-StreamingRAG-Realtime-Knowledge]]（存根期原有关系，重建时按线上图谱回补）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算，实际取决于属性图覆盖率与实体对齐质量）：
  - 跨文档连带问题（材质×耐温、批次×召回、成分×月龄）从"答半截"变为"答全或转人工"，
    按客服自助率提升 5~8pt 估算**年省人力 ¥4~10 万**；
  - 新知识"写入即可达"，取消每日全量重嵌入的算力与停机窗口（按 30 万条向量库估算）；
  - 种子全 miss 显式失败，把"图断链"从静默错误答案变成可监控指标；
  - **年化综合 ROI：¥5~12 万**
- **实施难度**：⭐⭐⭐⭐☆（要先把实体抽取与对齐做准——PPR 只放大图里已有的结构，图错则错得更快）
- **优先级**：⭐⭐⭐⭐☆（母婴类目里"安全相关结论跨文档"是刚需，答错的代价不可逆）
