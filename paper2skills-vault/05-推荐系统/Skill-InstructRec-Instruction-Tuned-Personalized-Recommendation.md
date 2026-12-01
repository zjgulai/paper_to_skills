---
title: InstructRec-Instruction-Tuned-Personalized-Recommendation
doc_type: knowledge
module: 05-推荐系统
topic: instructrec-instruction-tuned-personalized-recommendation
status: stable
created: 2026-08-07
updated: 2026-08-07
owner: self
source: human+ai
roadmap_phase: phase2
---

# Skill Card: InstructRec — 指令微调驱动的个性化推荐

> **论文**：InstructRec: Instruction Tuning for Personalized Recommendation（2025，WWW/RecSys）

## ① 算法原理

InstructRec 的关键突破是把传统推荐里的用户历史、上下文、偏好约束统一写成自然语言指令，再让 LLM 学会"读懂需求后输出 Top-K 商品"。指令模板：`用户偏好: {...} | 当前场景: {...} | 请推荐 Top-K 商品`。通过 LoRA 微调，模型学习在冷启动、跨品类、弱行为信号场景下，用语义理解弥补协同过滤不足。**跨学科迁移**：把 NLP instruction-following 范式迁移到推荐系统，让"场景语义"成为排序信号的一等公民。关键假设：商品文本质量足够好；LLM 输出的 ID 到实际商品有可靠映射。

## ② 母婴出海应用案例

**场景A：Amazon 首页个性化推荐冷启动**
- 业务问题：新访客只有首屏点击和来源词，传统协同过滤无法给出稳定推荐
- 数据要求：用户点击历史摘要、商品卖点文本、场景描述、来源关键词
- 预期产出：NDCG@10 提升 10-18%，首单转化率提升 3-6%
- 业务价值：高新客流量站点年化增量毛利 15-40 万元

**三轨验证**：
- **成本**：需商品语义文本治理与两阶段召回接入，研发约 2-4 周
- **合规**：使用站内行为摘要与匿名上下文，不触达敏感隐私
- **风险**：SKU 文本质量差会导致"语义理解正确但商品映射不准"，需结构化治理商品描述

**场景B：多品类新用户引导**
- 业务问题：母婴店铺同时卖喂养/出行/洗护，新用户初期难以判断真实意图
- 数据要求：浏览少量页面的行为日志、场景标签（出行/礼品/新生儿）
- 预期产出：跨类目连带购买率提升 5-9%，新客 7 日 GMV 提升 4-8%
- 业务价值：礼盒、套装和场景型商品连带效果最明显

**三轨验证**：
- **成本**：可复用商品卖点文案与 FAQ，研发主要在指令模板和排序接入
- **合规**：不依赖高风险人群画像，仅用行为和场景描述
- **风险**：prompt 过长、商品库过大时线上延迟上升，建议两阶段架构（先召回候选，再 LLM 精排）

## ③ 代码模板

```python
from __future__ import annotations
from dataclasses import dataclass
from math import sqrt
from typing import Dict, List, Tuple

VOCAB = [
    "newborn", "organic", "sensitive", "gift", "feeding",
    "stroller", "bottle", "sleep", "travel", "premium",
    "portable", "diaper", "wipes", "registry", "soothing"
]

def normalize_text(text: str) -> List[str]:
    cleaned = []
    for ch in text.lower():
        cleaned.append(ch if ch.isalnum() else " ")
    return [t for t in "".join(cleaned).split() if t]

def text_embedding(text: str) -> List[float]:
    tokens = normalize_text(text)
    length = max(1, len(tokens))
    return [tokens.count(w) / length for w in VOCAB]

def cosine_similarity(a: List[float], b: List[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    left = sqrt(sum(x * x for x in a))
    right = sqrt(sum(y * y for y in b))
    if left == 0 or right == 0:
        return 0.0
    return num / (left * right)

@dataclass
class Product:
    sku: str; title: str; category: str; attributes: str; popularity_score: float

class InstructRecRanker:
    def build_instruction(self, history: str, context: str) -> str:
        return f"用户偏好: {history} | 当前场景: {context} | 请推荐 Top-K 商品"

    def rank(self, instruction: str, products: List[Product], top_k: int = 5) -> List[Tuple[str, float]]:
        query_vec = text_embedding(instruction)
        scored = []
        for p in products:
            ptext = f"{p.title} {p.category} {p.attributes}"
            pvec = text_embedding(ptext)
            score = 0.75 * cosine_similarity(query_vec, pvec) + 0.25 * p.popularity_score
            scored.append((p.sku, round(score, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

def build_catalog() -> List[Product]:
    return [
        Product("SKU-001", "Organic Newborn Bottle Set", "feeding", "newborn bottle organic sensitive registry", 0.82),
        Product("SKU-002", "Portable Travel Stroller", "travel", "stroller travel portable premium diaper", 0.80),
        Product("SKU-003", "Sensitive Skin Baby Wipes", "wipes", "organic sensitive wipes newborn soothing", 0.78),
        Product("SKU-004", "Baby Sleep Swaddle Gift Box", "sleep", "sleep newborn gift premium soothing", 0.75),
        Product("SKU-005", "Diaper Backpack Organizer", "travel", "travel diaper portable premium registry", 0.77),
        Product("SKU-006", "Glass Feeding Bottle Pro", "feeding", "feeding bottle premium newborn", 0.70),
    ]

if __name__ == "__main__":
    ranker = InstructRecRanker()
    catalog = build_catalog()
    history = "clicked organic newborn bottle and sensitive wipes"
    context = "first-time visitor from baby registry essentials, wants practical gift"
    instruction = ranker.build_instruction(history=history, context=context)
    ranked = ranker.rank(instruction=instruction, products=catalog, top_k=4)
    print("Top-4 推荐结果:")
    for idx, (sku, score) in enumerate(ranked, 1):
        print(f"{idx}. {sku} | score={score:.4f}")
    top_skus = [sku for sku, _ in ranked]
    assert "SKU-001" in top_skus[:2]
    assert "SKU-003" in top_skus[:3]
    print("[✓] InstructRec 个性化推荐测试通过")
```

## ④ 技能关联

- 前置技能：[[Skill-LLM-Session-Personalization-Cache]]、[[Skill-Debiased-Recommendation-IPS]]
- 延伸技能：[[Skill-Graph-Grounded-MAS-Protocol]]、[[Skill-Dual-RAG-Context-Engine]]
- 可组合：[[Skill-LLM-Session-Personalization-Cache]]、[[Skill-Debiased-Recommendation-IPS]]

## ⑤ 商业价值评估

- ROI预估：新客首页 CTR 与首单转化改善后，年化增量毛利 15-40 万元
- 实施难度：⭐⭐⭐☆☆
- 优先级评分：⭐⭐⭐⭐☆
- 评估依据：新客占比 30%-50%、首页转化提升 3-6%、跨类目连带提升 5-9%
