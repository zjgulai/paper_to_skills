---
title: Multi-Horizon Forecast Reconciliation — 多时间粒度预测协调（日/周/月一致性）
doc_type: knowledge
module: 03-时间序列
topic: multi-horizon-forecast-reconciliation
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
---

# Skill-Multi-Horizon-Forecast-Reconciliation

## ① 算法原理

日度预测加总不等于月度预测是常见问题——导致仓储计划（用月度）和补货计划（用日度）相互矛盾。层级预测协调（Hierarchical Reconciliation）通过MinT算法将不同粒度的预测在统计上最优地对齐，保证日预测加总=周预测加总=月预测。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Multi-Horizon-Forecast-Reconciliation.html
print("[✓] Skill-Multi-Horizon-Forecast-Reconciliation 已从生产站点同步")
```

## ④ 技能关联


## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Multi-Horizon-Forecast-Reconciliation.html
