---
title: Warehouse Slotting Optimization — 仓库货位智能分配（拣货路径最短化）
doc_type: knowledge
module: 18-物流履约
topic: warehouse-slotting-optimization
status: deprecated
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
expert_seats:
  - AGT-020
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Warehouse-Slotting-Optimization

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Warehouse-Slotting-Optimization-Tag]] 实测覆盖（→24-标签工程，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。

## ① 算法原理

货位分配（Slotting）直接影响拣货员行走距离。最优策略：高频SKU放最近区，常一起拣的商品相邻存放。聚类分析订单共现频率，求解Pmedian设施选址问题，输出最优货位分配方案。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Warehouse-Slotting-Optimization.html
print("[✓] Skill-Warehouse-Slotting-Optimization 已从生产站点同步")
```

## ④ 技能关联

- [[Skill-Warehouse-Location-Optimization]] — 同为 P-median 选址建模，求解器可直接复用
- [[Skill-JointPicking-OrderBatching-Picking-Heuristics]] — 下游拣货批次，货位收益靠拣货距离验证


## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Warehouse-Slotting-Optimization.html
