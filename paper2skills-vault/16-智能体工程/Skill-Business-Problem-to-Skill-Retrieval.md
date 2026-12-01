---
title: 业务问题→Skill 检索 — Sentence-BERT + RRF 多路召回引擎
doc_type: knowledge
module: 16-智能体工程
topic: business-problem-to-skill-retrieval
status: stable
created: 2026-06-19
updated: 2026-06-19
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 业务问题→Skill 检索引擎

> **论文**：Dense Passage Retrieval for Open-Domain Question Answering (Karpukhin et al.)
> **arXiv**：2004.04906 | 2020 | **桥梁**: 16-智能体工程 ↔ 08-知识图谱 | **类型**: 跨域融合

---

## ① 算法原理

**核心思想**：把"自然语言描述的业务问题"和"Skill 卡片 problem_solved 字段"都映射到同一语义向量空间，用余弦相似度召回最相关 Skill 组合，再用 RRF（Reciprocal Rank Fusion）对多路召回结果重排序，最终输出 Top-K 推荐。

**数学直觉**：
- Sentence-BERT 编码器将文本映射为 768 维向量：$\mathbf{e} = \text{SBERT}(text)$
- 相似度：$\text{sim}(q, d) = \cos(\mathbf{e}_q, \mathbf{e}_d) = \frac{\mathbf{e}_q \cdot \mathbf{e}_d}{\|\mathbf{e}_q\| \|\mathbf{e}_d\|}$
- RRF 融合：$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$，其中 $k=60$，$R$ 为多路召回结果集

**关键假设**：
- Skill 卡片的 problem_solved 字段包含足够的业务语义
- 业务问题和 Skill 描述在语义空间中高度对齐（同领域术语密度高）
- SBERT 多语言模型（paraphrase-multilingual-MiniLM-L12-v2）可处理中英文混合查询

---

## ② 母婴出海应用案例

**场景A：运营自助问题诊断**

- **业务问题**：运营输入"吸奶器备货积压了很多，卖不动了"，不知道应该用哪个数据分析方法
- **数据要求**：726 个 Skill 的 problem_solved 字段文本（约 50KB），一次性离线建索引；查询为运营的自然语言描述
- **预期产出**：返回 Top-3 Skill：`Skill-Dynamic-ABC-Stratification`（相似度 0.87）、`Skill-Markdown-Optimization`（0.82）、`Skill-Demand-Forecasting-Supply-Chain`（0.79），附带每个 Skill 的应用步骤摘要
- **业务价值**：运营找对方法的时间从平均 45 分钟（翻文档）→ 30 秒（语义搜索），年化节省 60 人·天/人，全团队 10 人合计 600 人·天 ≈ 30 万元
- **三轨验证**：
  - **成本**：离线建索引需 1 台 4 核 8G 服务器运行 2 小时（约 20 元）；在线推理每次查询约 0.05 元（CPU 推理，无 GPU 需求）
  - **合规**：不触碰 Amazon 政策红线；不涉及用户隐私数据（仅检索内部 Skill 文档）；GDPR 合规（无个人数据处理）
  - **风险**：若检索结果偏差可能导致运营误用不匹配的 Skill（如将库存问题匹配到广告优化），需在输出中附带置信度阈值（<0.6 时提示人工复核）

**场景B：新员工快速上手**

- **业务问题**：数据新人不知道"我的 ACOS 超标了，该怎么分析"应该用什么模型
- **数据要求**：同上，Skill 向量库已建好，查询为新人描述
- **预期产出**：返回广告相关 Skill 链路：`Skill-Multi-Touch-Attribution`→`Skill-ROAS-Optimization`→`Skill-Bid-Adjustment`，附带学习路径建议
- **业务价值**：新员工独立上手时间从 2 周 → 3 天，招聘成本降低 40%，年化节省培训费用约 8 万元
- **三轨验证**：
  - **成本**：无需新增数据采集；学习路径生成需额外调用 GPT API（每次约 0.02 元），年化成本约 200 元
  - **合规**：学习路径建议不涉及广告法红线；不触碰 Amazon 政策（仅内部知识检索）；GDPR 合规（无个人数据）
  - **风险**：若 Skill 链路推荐错误（如将 ACOS 问题归因到库存优化），可能导致新人学习方向偏差；需在输出中标注"建议与导师确认"的免责提示

---

## ③ 代码模板

```python
"""
业务问题 → Skill 检索引擎
Sentence-BERT + RRF 多路召回
"""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Dict, Tuple


# ─── 轻量 SBERT 替代（无需安装 sentence-transformers）─────────────────────────
class MockSbertIndex:
    """模拟 SBERT 的**共享**编码器：TF-IDF 词表 fit 在 Skill 语料上后冻结。

    查询与文档必须过同一个 fitted 编码器。原版每次调用都新建并重新 fit 一个
    vectorizer，于是查询向量落在「查询自己的 n-gram 空间」（实测维度 45），
    文档索引却是另一套 128 维空间 → `doc_norms @ query_norm` 直接抛
    ValueError: matmul 维度不匹配；即便维度凑巧相等，算出的相似度也无意义。
    """

    def __init__(self, max_features: int = 128):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, analyzer='char_wb', ngram_range=(2, 4)
        )
        self.dim = None

    def fit(self, texts: List[str]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform(texts).toarray().astype(np.float32)
        self.dim = int(matrix.shape[1])
        return matrix

    def encode(self, texts: List[str]) -> np.ndarray:
        if self.dim is None:
            raise RuntimeError('索引尚未 fit：查询要复用建索引时的编码器，不能对查询再 fit 一遍')
        return self.vectorizer.transform(texts).toarray().astype(np.float32)


def cosine_similarity_matrix(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """计算查询向量与文档向量矩阵的余弦相似度"""
    if query_vec.shape[0] != doc_vecs.shape[1]:
        raise ValueError(
            f'查询维度 {query_vec.shape[0]} 与索引维度 {doc_vecs.shape[1]} 不一致：编码器不是同一个'
        )
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-8)
    doc_norms = doc_vecs / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-8)
    return doc_norms @ query_norm


def rrf_fusion(
    rank_lists: List[List[int]],
    k: int = 60
) -> Dict[int, float]:
    """
    Reciprocal Rank Fusion
    rank_lists: 多路召回的文档 id 排序列表
    返回：{doc_id: rrf_score}
    """
    scores: Dict[int, float] = {}
    for ranked in rank_lists:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def build_skill_index(skills: List[Dict]) -> Tuple[np.ndarray, List[Dict], MockSbertIndex]:
    """
    构建 Skill 向量索引（编码器一并返回，查询侧必须复用它）
    skills: [{"name": "Skill-XXX", "problem_solved": "...", "module": "..."}]
    """
    texts = [f"{s['name']} {s['problem_solved']}" for s in skills]
    index = MockSbertIndex()
    vectors = index.fit(texts)
    return vectors, skills, index


def retrieve_skills(
    query: str,
    skill_vectors: np.ndarray,
    skills: List[Dict],
    index: MockSbertIndex,
    top_k: int = 3
) -> List[Dict]:
    """
    核心检索函数：自然语言查询 → Top-K Skill 推荐
    返回带相似度分数的 Skill 列表
    """
    # 路线1：语义向量召回（用建索引时同一个编码器）
    query_vec = index.encode([query])[0]
    sem_scores = cosine_similarity_matrix(query_vec, skill_vectors)
    sem_ranked = np.argsort(sem_scores)[::-1].tolist()

    # 路线2：关键词 BM25 召回（简化为 TF 匹配）
    query_keywords = set(query.lower().split())
    kw_scores = []
    for s in skills:
        text = (s["problem_solved"] + " " + s["name"]).lower()
        hit = sum(1 for kw in query_keywords if kw in text)
        kw_scores.append(hit)
    kw_ranked = np.argsort(kw_scores)[::-1].tolist()

    # RRF 融合
    rrf_scores = rrf_fusion([sem_ranked[:20], kw_ranked[:20]])
    top_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    results = []
    for idx in top_ids:
        s = skills[idx].copy()
        s["rrf_score"] = round(rrf_scores[idx], 4)
        s["semantic_score"] = round(float(sem_scores[idx]), 4)
        results.append(s)
    return results


# ─── 测试用例 ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 模拟 Skill 库（生产环境从 vault 解析 problem_solved 字段）
    skills_db = [
        {
            "name": "Skill-Dynamic-ABC-Stratification",
            "problem_solved": "运营面临库存积压——ABC动态分层将滞销SKU识别率提升60%，年化节省库存成本80万元",
            "module": "04-供应链",
        },
        {
            "name": "Skill-Demand-Forecasting-Supply-Chain",
            "problem_solved": "供应链面临补货不准——需求预测将预测误差MAPE从25%降至12%，年化节省缺货损失120万元",
            "module": "04-供应链",
        },
        {
            "name": "Skill-Markdown-Optimization",
            "problem_solved": "运营面临滞销清仓——动态降价策略将库存清仓率从40%提升至75%，年化节省库存成本50万元",
            "module": "17-价格优化",
        },
        {
            "name": "Skill-Multi-Touch-Attribution",
            "problem_solved": "广告团队面临归因不清——多触点归因将ROAS误差从30%降至8%，年化节省广告浪费25万元",
            "module": "13-广告分析",
        },
        {
            "name": "Skill-ROAS-Optimization",
            "problem_solved": "投放团队面临ACOS超标——出价优化将ACOS从45%降至28%，年化增利润60万元",
            "module": "15-营销投放分析",
        },
        {
            "name": "Skill-Causal-Uplift-Modeling",
            "problem_solved": "增长团队面临促销ROI低——Uplift模型将精准触达率提升2.3倍，年化增收45万元",
            "module": "01-因果推断",
        },
    ]

    skill_vectors, skills, index = build_skill_index(skills_db)
    print(f"索引维度: {skill_vectors.shape}")

    # 测试查询1：库存问题
    query1 = "吸奶器备货太多，库存积压卖不动"
    results1 = retrieve_skills(query1, skill_vectors, skills, index, top_k=3)
    print(f"查询：{query1}")
    print("Top-3 推荐：")
    for r in results1:
        print(f"  [{r['rrf_score']:.4f}] {r['name']} — {r['problem_solved'][:40]}...")

    # 测试查询2：广告问题
    query2 = "广告ACOS太高了，投放效率低"
    results2 = retrieve_skills(query2, skill_vectors, skills, index, top_k=2)
    print(f"\n查询：{query2}")
    print("Top-2 推荐：")
    for r in results2:
        print(f"  [{r['rrf_score']:.4f}] {r['name']}")

    # 验证
    assert len(results1) == 3, "Top-K 数量不对"
    assert all("rrf_score" in r for r in results1), "缺少 RRF 分数"
    assert results1[0]["rrf_score"] >= results1[-1]["rrf_score"], "排序不正确"
    # 查询与索引必须住在同一个向量空间（维度相同才谈得上余弦相似度）
    assert index.encode([query1]).shape[1] == skill_vectors.shape[1], "查询/索引维度不一致"
    # 语义分必须落在 [0, 1] 且为正：只有查询与文档在同一空间时余弦才有这个性质
    sem_stock = max(r["semantic_score"] for r in results1)
    sem_ad = max(r["semantic_score"] for r in results2)
    assert 0 < sem_stock <= 1 and 0 < sem_ad <= 1, f"语义分越界: {sem_stock}, {sem_ad}"
    print("\n[✓] 业务问题→Skill 检索引擎 测试通过")
```

---

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Embedding-Fundamentals]]（向量化基础）
- **延伸（extends）**：[[Skill-RAG-Enhanced-Data-Analysis]]（在检索基础上生成分析报告）
- **可组合（combinable）**：[[Skill-Skill-Dependency-Path-Planner]]（检索到 Skill 后自动规划学习路径）、[[Skill-ROI-Prioritized-Skill-Ranking]]（对检索结果按 ROI 再排序）

---

## ⑤ 商业价值评估

- **ROI 预估**：全团队 10 人，每人每天节省 1 次找方法耗时（45min→30s），年化节省 600 人·天 ≈ 30 万元；新员工上手加速 5 天 × 年招 4 人 × 5000 元/天 = 10 万元。总年化价值约 **40 万元**
- **实施难度**：⭐⭐☆☆☆（仅需 sentence-transformers + numpy，无需 GPU；离线建索引一次性）
- **优先级**：⭐⭐⭐⭐⭐（可立即上线，依赖 problem_solved 字段已存在的 726 个 Skill）
- **评估依据**：核心依赖已有数据（Skill 库），无冷启动问题；TF-IDF 降级方案保证零依赖运行
