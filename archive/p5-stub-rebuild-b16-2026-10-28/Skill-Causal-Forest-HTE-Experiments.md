---
title: Causal Forest for HTE in Experiments — 实验数据的异质处理效应估计
doc_type: knowledge
module: 02-A_B实验
topic: causal-forest-hte-experiments
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
---

# Skill-Causal-Forest-HTE-Experiments

## ① 算法原理

标准 AB 实验只能估计平均处理效应（ATE），但真实商业问题中，不同用户群体对同一策略的响应差异显著——新手妈妈 vs 二胎妈妈对同一促销的转化率可能相差 3 倍。因果森林（Causal Forest，Wager &amp; Athey 2018） 能估计每个用户的条件平均处理效应（CATE, Conditional Average Treatment Effect）。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Causal-Forest-HTE-Experiments.html
print("[✓] Skill-Causal-Forest-HTE-Experiments 已从生产站点同步")
```

## ④ 技能关联


## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Causal-Forest-HTE-Experiments.html
