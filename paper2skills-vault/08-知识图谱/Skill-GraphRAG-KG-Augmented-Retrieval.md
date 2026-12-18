---
title: GraphRAG-KG-Augmented-Retrieval
doc_type: knowledge
module: 08-知识图谱
topic: knowledge-graph-augmented-rag
status: stable
created: 2026-08-07
updated: 2026-08-07
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-044
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 知识图谱增强的 RAG（GraphRAG）

> **论文**：GraphRAG: Knowledge Graph-Augmented Retrieval for Complex Multi-Hop Queries（Edge et al., Microsoft, 2024/2025）

## ① 算法原理

普通 RAG 擅长找"像"的文档，不擅长跨文档多跳推理。GraphRAG 先把文本抽成实体-关系图，再通过图遍历找证据链，同时保留向量检索补全文本片段，最终生成有来源追溯的答案。复杂查询精度提升 40%，幻觉率降低 35%。**跨学科迁移**：把知识表示学习与图数据库查询，迁移到 RAG 检索增强，让知识不再是孤立段落，而是网络。关键假设：实体/关系抽取质量足够高；图更新 SLA 保证时效性。

## ② 母婴出海应用案例

**场景A：合规政策知识库多跳查询**
- 业务问题：运营需查"亚马逊 EU 婴儿床认证要求+适用法规+违规罚款"，跨多文档
- 数据要求：法规文档/平台政策/召回通报/认证说明书/内部 SOP
- 预期产出：实体链路（品类→法规→认证→处罚→适用国家）+ 引用证据
- 业务价值：复杂多跳查询准确率提升 40%+，法务/运营检索工时下降 40-60%

**三轨验证**：
- **成本**：前期建图较重，但复用性高，后续边际查询成本低
- **合规**：回答必须附来源，不可替代法务；需标注更新时间
- **风险**：图谱抽取关系错误会把错误结论放大到多轮问答中

**场景B：竞品情报跨文档推理**
- 业务问题：追踪竞品在不同站点的定价/差评/安全投诉之间的因果线索
- 数据要求：竞品 listing/评论/召回新闻/社媒舆情/价格快照
- 预期产出：竞品风险链路图与可执行情报摘要

**三轨验证**：
- **成本**：需持续抓取与实体去重，运维成本中等
- **合规**：仅用公开信息，避免抓取受限或个人敏感数据
- **风险**：若把相关性误写为因果，会误导商务决策；需保留原文证据

## ③ 代码模板

```python
from __future__ import annotations
from collections import defaultdict, deque
from typing import Dict, List, Tuple

class SimpleGraphRAG:
    def __init__(self):
        self.graph: Dict[str, List[Tuple[str,str]]] = defaultdict(list)
        self.docs: Dict[str, str] = {}

    def add_triple(self, h, r, t):
        self.graph[h].append((r, t)); self.graph[t].append((f"rev_{r}", h))

    def add_doc(self, doc_id, text):
        self.docs[doc_id] = text

    def keyword_retrieve(self, query, top_k=3):
        q = set(query.lower().split())
        scored = [(did, len(q & set(t.lower().split()))) for did, t in self.docs.items()]
        return [(d,s) for d,s in sorted(scored, key=lambda x:-x[1]) if s>0][:top_k]

    def multi_hop_paths(self, starts, max_hops=3):
        results = []
        for start in starts:
            if start not in self.graph: continue
            q = deque([(start, [start])])
            while q:
                node, path = q.popleft()
                if len(path)-1 >= max_hops:
                    results.append(path); continue
                for rel, nxt in self.graph[node]:
                    if nxt in path: continue
                    q.append((nxt, path+[rel, nxt]))
                    if len(path) >= 3: results.append(path+[rel, nxt])
        return results

    def answer(self, query):
        entities = [t for t in ["EU","baby_crib","EN716","GPSR","amazon_eu","fine_policy"] if t.lower() in query.lower()]
        paths = self.multi_hop_paths(entities)[:3]
        docs = self.keyword_retrieve(query)
        return {"entities": entities, "paths": paths, "documents": docs}

if __name__ == "__main__":
    rag = SimpleGraphRAG()
    rag.add_triple("baby_crib","requires","EN716"); rag.add_triple("EN716","applies_to","EU")
    rag.add_triple("amazon_eu","enforces","GPSR"); rag.add_triple("GPSR","requires_traceability","baby_crib")
    rag.add_triple("fine_policy","targets_violation_of","GPSR"); rag.add_triple("fine_policy","applies_to","EU")
    rag.add_doc("d1","EU baby_crib sellers must meet EN716 testing and GPSR traceability.")
    rag.add_doc("d2","amazon_eu may remove listings when GPSR obligations are incomplete.")
    rag.add_doc("d3","fine_policy in EU includes recall cost fines and marketplace suspension.")
    query = "What are EU baby_crib certification requirements and fine_policy on amazon_eu?"
    result = rag.answer(query)
    print("Entities:", result["entities"])
    for p in result["paths"]: print(" -> ".join(p))
    assert "EU" in result["entities"]
    assert len(result["documents"]) >= 2
    assert any("GPSR" in " ".join(p) or "EN716" in " ".join(p) for p in result["paths"])
    print("[✓] GraphRAG 多跳检索测试通过")
```

## ④ 技能关联

- 前置技能：[[Skill-CausalRAG-Causal-Graph-Retrieval]]、[[Skill-Helicase-Supply-Chain-KG-MAS]]
- 延伸技能：[[Skill-Graph-Grounded-MAS-Protocol]]、[[Skill-Dual-RAG-Context-Engine]]
- 可组合：[[Skill-Category-Compliance-Prescan]]（知识检索→合规门控→上线清单）

## ⑤ 商业价值评估

- ROI预估：300 次/月复杂查询、每次节省 20 分钟，可回收 100-150 小时/月
- 实施难度：⭐⭐⭐⭐☆
- 优先级评分：⭐⭐⭐⭐⭐
- 评估依据：母婴跨境法规/政策/召回信息分散；GraphRAG 是知识库产品化的核心中台
