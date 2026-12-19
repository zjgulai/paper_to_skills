---
title: 仓库货位AI优化 — 婴儿产品拣货效率最大化
doc_type: knowledge
module: 18-物流履约
topic: warehouse-slotting-ai-optimization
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

# Skill-Warehouse-Slotting-AI-Optimization

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Warehouse-Slotting-Optimization-Tag]] 实测覆盖（→24-标签工程，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。

## ① 算法原理

仓库货位优化（Warehouse Slotting）是将 SKU 分配到最优存储位置以最小化拣货行走距离的组合优化问题。核心数学模型为带约束的二次分配问题（QAP），目标函数为：

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Warehouse-Slotting-AI-Optimization.html
print("[✓] Skill-Warehouse-Slotting-AI-Optimization 已从生产站点同步")
```

## ④ 技能关联

- [[Skill-Warehouse-Slotting-Optimization]] — 同题启发式版本，可作 QAP 精确解的基线对照
- [[Skill-RMFS-OrderRack-Joint-Optimization]] — 货架与订单联合优化，可与货位模型串联


## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Warehouse-Slotting-AI-Optimization.html
