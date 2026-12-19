---
doc_type: skill-card
module: 05-推荐系统
topic: 售前需求识别与引导式选购推荐
title: Skill-PreSales-Need-Discovery-Guided-Selection
domain: 05-推荐系统
expert_seats: ["AGT-036"]
tags: [conversational-rec, need-elicitation, pre-sales, guided-selling, agt-036]
source: arxiv:2305.04774
created: 2026-12-01
roadmap_phase: phase4
---

# 售前需求识别与引导式选购推荐（Pre-Sales Need Discovery & Guided Selection）

> **归属数字专家**：`AGT-036`（安心 · 售前服务与购买指导） | **画布定位**：持续经营主链 · 产品问答、需求识别与购买指导

## ① 算法原理

母婴消费者在售前咨询时往往表达模糊（如“想给刚满月宝宝买个好用的推车”或“哪个温奶器适合出门带”），直接抛出一串 SKU 列表会导致认知过载与跳失。参考电商对话推荐与需求引导基准 **U-NEED**（`arXiv:2305.04774`），本 Skill 将售前导购建模为 **信息增益驱动的多轮属性澄清 + 硬约束目录过滤**：

1. **属性熵减提问（Information-Gain Clarification）**：在候选 SKU 集合 $S$ 上，优先询问能最大程度切分候选集、且用户尚未声明的关键决策属性 $a^*$（例如：月龄阶段、出行场景、安全认证/预算上限）：
   $$a^* = \arg\max_{a \in \mathcal{A}_{\text{missing}}} \text{IG}(S; a)$$
2. **硬约束目录接地（Deterministic Catalog Grounding）**：每轮澄清后严格用真实库存、安全适用月龄与插头/电压制式过滤目录，严禁幻觉承诺未认证参数。
3. **停止提问条件**：当候选集收窄至 $\le 3$ 款且关键安全属性已确认时，立即给出结构化对比推荐。

## ② 母婴出海应用场景

1. **安全座椅与推车多轮引导选购**：通过 2~3 个高信息增益问题（宝宝体重月龄、车型 ISOFIX 接口、日常出行路面）将 20+ SKU 精准收窄至 2 款对比推荐。
2. **独立站与 Amazon 售前智能问答**：识别“新生儿/早产儿/双胞胎/航空便携”等隐含需求约束，自动排除不适用规格，降低买错退货。
3. **跨站点电压与配件适配防呆**：在欧美日多站点售前对话中自动校核供电制式与奶瓶口径兼容性，减少售前承诺偏差。

## ③ 代码模板

```python
import math
from collections import Counter
from typing import Dict, List


def entropy(items: List[Dict[str, object]], attr: str) -> float:
    """计算候选集在某属性上的香农熵."""
    n = len(items)
    if n <= 1:
        return 0.0
    counts = Counter(str(it.get(attr, "UNKNOWN")) for it in items)
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)


def select_next_clarifying_question(
    catalog: List[Dict[str, object]],
    known_constraints: Dict[str, object],
    candidate_attrs: List[str],
) -> Dict[str, object]:
    """根据已知硬约束过滤商品，并选择信息区分度最高的下一澄清属性."""
    filtered = [
        sku for sku in catalog
        if all(sku.get(k) == v for k, v in known_constraints.items())
    ]
    missing_attrs = [a for a in candidate_attrs if a not in known_constraints]

    if len(filtered) <= 2 or not missing_attrs:
        return {
            "action": "RECOMMEND",
            "candidates": [sku["sku_id"] for sku in filtered],
            "next_question_attr": None,
        }

    best_attr = max(missing_attrs, key=lambda a: (entropy(filtered, a), -missing_attrs.index(a)))
    return {
        "action": "ASK_CLARIFY",
        "candidates": [sku["sku_id"] for sku in filtered],
        "next_question_attr": best_attr,
    }


if __name__ == "__main__":
    skus = [
        {"sku_id": "ST-LITE-01", "fold_type": "one_hand", "cabin_fit": True, "stage": "0_36m"},
        {"sku_id": "ST-PRO-02", "fold_type": "one_hand", "cabin_fit": False, "stage": "0_36m"},
        {"sku_id": "ST-TWIN-03", "fold_type": "two_hand", "cabin_fit": False, "stage": "0_48m"},
        {"sku_id": "ST-MINI-04", "fold_type": "two_hand", "cabin_fit": True, "stage": "6_36m"},
    ]
    step1 = select_next_clarifying_question(skus, {}, ["stage", "fold_type", "cabin_fit"])
    assert step1["action"] == "ASK_CLARIFY" and step1["next_question_attr"] == "stage"
    step2 = select_next_clarifying_question(skus, {"stage": "0_36m"}, ["stage", "fold_type", "cabin_fit"])
    assert step2["action"] == "RECOMMEND" and step2["candidates"] == ["ST-LITE-01", "ST-PRO-02"]
    print(f"[✓] 售前需求识别与引导选购测试通过: q1={step1['next_question_attr']} final={step2['candidates']}")
```

## ④ 技能关联

- **上游 VOC 洞察**：[Skill-Industrial-Design-Ergonomic-Usability-Validation](../07-NLP-VOC/Skill-Industrial-Design-Ergonomic-Usability-Validation.md)
- **合规红线约束**：产品宣称审查与隐私合规（`21-合规决策`）
- **同族协同（combinable）**：[[Skill-Baby-Age-Aware-Recommendation]] — 月龄阶段正是澄清提问的首选属性

## ⑤ 商业价值评估

- **提升售前询单转化率**：用最少回合锁定真实育儿场景与安全硬约束，减少顾客在多变体页面中的犹豫流失。
- **压降“买错尺寸/不适配”退货**：把适用月龄与接口兼容性前置到推荐逻辑，从源头减少非质量原因退货。
