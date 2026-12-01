---
title: 搜索词合规预扫描 — Amazon TOS + FDA 双轨违禁词实时过滤
doc_type: knowledge
module: 25-搜索流量工程
topic: search-compliance-guard
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
---

# Skill-Search-Compliance-Guard

## ① 算法原理

核心思想：母婴类产品关键词存在两类合规风险：Amazon ToS 违禁词（刷单词汇、竞品品牌词滥用、虚假宣称）和 FDA 监管词汇（医疗声明、疗效宣称）。本 Skill 构建双轨合规扫描器：Track 1 使用 AhoCorasick 多模式匹配算法进行字符串层面的高速扫描；Track 2 使用语义嵌入（embedding 相似度）捕捉未被字典收录的同义变体（如&quot;帮助消化&quot;≈&quot;改善肠胃&quot;）。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Search-Compliance-Guard.html
print("[✓] Skill-Search-Compliance-Guard 已从生产站点同步")
```

## ④ 技能关联

- 可组合：[[Skill-Amazon-ToS-Compliance-Guardrail]]、[[Skill-Category-Compliance-Prescan]]、[[Skill-Keyword-Competition-Scoring]]、[[Skill-Long-Tail-Search-Embedding-SEO]]

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Search-Compliance-Guard.html
