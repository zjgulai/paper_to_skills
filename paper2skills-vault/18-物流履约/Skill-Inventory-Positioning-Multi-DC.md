---
title: Inventory Positioning Multi-DC — 多仓库存定位优化（FBA+海外仓+自营仓协同）
doc_type: knowledge
module: 18-物流履约
topic: inventory-positioning-multi-dc
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-Inventory-Positioning-Multi-DC

## ① 算法原理

母婴卖家同时运营FBA/海外仓/自营仓，库存定位优化问题：在总预算约束下最小化断货成本+持仓成本。随机库存定位模型（Stochastic Inventory Location），按断货成本/持有成本比率动态分配各仓库存。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Inventory-Positioning-Multi-DC.html
print("[✓] Skill-Inventory-Positioning-Multi-DC 已从生产站点同步")
```

## ④ 技能关联

- [[Skill-Warehouse-Location-Optimization]] — 前置：仓网选址决定库存可定位的节点集合
- [[Skill-Inventory-Demand-Sensing]] — 提供各仓需求分布，是定位模型的输入


## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Inventory-Positioning-Multi-DC.html
