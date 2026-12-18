---
title: Network Interference Causal — 网络干扰下的因果推断（peer effects）
doc_type: knowledge
module: 01-因果推断
topic: network-interference-causal
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-Network-Interference-Causal

## ① 算法原理

标准因果推断假设 SUTVA（稳定单元处理值假设）：个体 i 的结果只受自身处理影响，不受他人处理影响。但在社交平台、家庭购物、KOL 带货场景中，网络干扰（interference）普遍存在——用户 A 的购买决策会影响关联用户 B。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Network-Interference-Causal.html
print("[✓] Skill-Network-Interference-Causal 已从生产站点同步")
```

## ④ 技能关联

- **延伸（extends）**：[[Skill-Interference-Spillover-Correction]] — 聚类随机与溢出校正是落地纠偏手段
- **可组合（combinable）**：[[Skill-KOL-ROI-Causal-Attribution]] — KOL 带货需先扣 peer effect 再估增量 ROI

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Network-Interference-Causal.html
