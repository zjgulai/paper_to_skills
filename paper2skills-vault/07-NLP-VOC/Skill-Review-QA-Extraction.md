---
title: Review QA Extraction — 评论问答抽取（从评论隐含Q&amp;A生成FAQ）
doc_type: knowledge
module: 07-NLP-VOC
topic: review-qa-extraction
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
---

# Skill-Review-QA-Extraction

## ① 算法原理

买家在评论中隐含大量问答对：&#x27;我家宝宝6个月能用吗？用了3个月效果很好&#x27;→Q:6个月宝宝适用? A:适用。从海量评论中自动抽取这类隐含Q&amp;A，构建产品FAQ，提升Listing问答区质量和买家转化。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Review-QA-Extraction.html
print("[✓] Skill-Review-QA-Extraction 已从生产站点同步")
```

## ④ 技能关联

- [[Skill-LLM-Review-Structured-Extraction]] — 前置：同走评论结构化拆解，复用其 JSON 抽取管线
- [[Skill-InstructUIE-Unified-Information-Extraction]] — 可组合：统一指令抽取框架直接承载 Q/A 槽位抽取

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Review-QA-Extraction.html
