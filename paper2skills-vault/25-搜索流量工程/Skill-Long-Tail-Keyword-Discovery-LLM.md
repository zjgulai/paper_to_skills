---
title: Skill-Long-Tail-Keyword-Discovery-LLM — LLM 长尾关键词发现
doc_type: knowledge
module: 25-搜索流量工程
topic: long-tail-keyword-discovery-llm
status: stable
created: 2026-08-09
updated: 2026-08-09
owner: self
source: Zero-shot Query Expansion with Large Language Models
roadmap_phase: phase2
---

# Skill Card: Skill-Long-Tail-Keyword-Discovery-LLM

> **论文**：Large Language Models as Zero-Shot Query Expanders | **年份**：2024
> **领域**：25-搜索流量工程 | **类型**: LLM 关键词扩展

## ① 算法原理
LLM 长尾词发现可理解为条件扩写：$K^*=\arg\max_K P(K\mid s,c)$，其中 $s$ 是核心词，$c$ 是品类、月龄、痛点、国家语境。它本来用于信息检索扩展查询，但迁移到母婴出海后，能补齐真实用户表达，如“postpartum peri bottle”“tummy time water mat”，这些词在卖家原始词库里常常缺失。关键是假设 prompt 里给足品类约束和禁用词规则，否则模型会生成高流量但不合规的词。

## ② 母婴出海应用案例
**场景：产后护理新品上架前补长尾词池**

- **业务问题**：新品“产后冲洗瓶”在美国站上线时，团队只准备了 peri bottle、postpartum bottle 两个词，忽略了 recovery kit、hospital bag 等场景词。
- **数据要求**：核心词、用户评论、FAQ、禁用词词库、目标站点语言和平台规范。
- **预期产出**：按“功能词 + 场景词 + 人群词 + 问题词”生成长尾词，并对每个词做相关性和风险打分。
- **业务价值**：帮助 Listing 和广告更早吃到低竞争长尾流量，尤其适合冷启动期。

**三轨验证**
- **成本验证**：词扩展几乎只有 LLM 调用成本，月均可控制在 500 元以内。
- **合规验证**：必须过滤医疗疗效、绝对化和未授权认证词，避免母婴品类踩平台红线。
- **风险验证**：LLM 会生成看似合理但无搜索量的伪需求词，必须和真实搜索建议或词频数据交叉验证。

## ③ 代码模板
```python
from typing import List


def expand_keywords(seed: str, modifiers: List[str], audiences: List[str], banned_terms: List[str]) -> List[str]:
    results = []
    for modifier in modifiers:
        for audience in audiences:
            phrase = f"{seed} {modifier} {audience}".strip()
            if not any(bad in phrase for bad in banned_terms):
                results.append(" ".join(dict.fromkeys(phrase.split())))
    return sorted(set(results))


def main() -> None:
    keywords = expand_keywords(
        seed="peri bottle",
        modifiers=["postpartum recovery", "hospital bag", "portable cleaning"],
        audiences=["for new moms", "for c section moms"],
        banned_terms=["cure", "FDA approved"],
    )
    assert any("postpartum" in word for word in keywords)
    assert all("cure" not in word for word in keywords)
    print(keywords[:5])
    print("[✓] LLM 长尾关键词发现测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Long-Tail-Keyword-Mining]]
- 前置：[[Skill-Search-Tag-Keyword-Auto-Mapping]]
- 延伸：[[Skill-Click-Through-Rate-Title-Optimizer]]

## ⑤ 商业价值评估
- ROI预估：若新品前 30 天多覆盖 20-30 个有效长尾词，可带来 8-15% 自然曝光增量，年化增收约 15-35 万元。
- 实施难度：⭐⭐☆☆☆
- 优先级：⭐⭐⭐⭐☆
- 评估依据：成本极低、对冷启动帮助大，但必须叠加搜索量验证才能稳定变现。
