---
title: Causal VOC Sentiment Attribution — DiD+情感分析识别评论情绪变化真实因果驱动
doc_type: knowledge
module: 01-因果推断
topic: causal-voc-sentiment-attribution
status: deprecated
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Causal-VOC-Sentiment-Attribution

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Causal-Sentiment-Attribution]] 实测覆盖（同域，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。

## ① 算法原理

核心思想：将差分中差（DiD）与方面级情感分析（ABSA）结合，识别评论情绪变化的真实因果驱动因子，而非简单的相关关系。传统 VOC 分析只能告诉你&quot;差评增加了&quot;，而本方法能回答&quot;是因为换了包装还是物流变差导致的&quot;。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Causal-VOC-Sentiment-Attribution.html
print("[✓] Skill-Causal-VOC-Sentiment-Attribution 已从生产站点同步")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-DiD-Difference-in-Differences]] — DiD 是本卡差分内核，需先满足平行趋势假设
- **可组合（combinable）**：[[Skill-VOC-Aspect-Sentiment-Extraction]] — ABSA 输出的方面级情绪正是本卡的结果变量

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Causal-VOC-Sentiment-Attribution.html
