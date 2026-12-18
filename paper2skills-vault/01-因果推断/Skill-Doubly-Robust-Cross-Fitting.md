---
title: Doubly Robust + Cross-fitting — 双重稳健估计与交叉拟合
doc_type: knowledge
module: 01-因果推断
topic: doubly-robust-cross-fitting
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-Doubly-Robust-Cross-Fitting

## ① 算法原理

双重稳健估计（Doubly Robust, DR） 是因果推断中最重要的鲁棒性工具：同时建模结果函数 μ(x) 和倾向得分 e(x)，只要其中一个正确，ATE 估计就一致（双重保险）。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Doubly-Robust-Cross-Fitting.html
print("[✓] Skill-Doubly-Robust-Cross-Fitting 已从生产站点同步")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Propensity-Score-Matching-QuasiExp]] — 倾向得分 e(x) 是 DR 估计的半个模型
- **可组合（combinable）**：[[Skill-DML-Cohort-Causal-Effect]] — 共用交叉拟合与正交化，DR 再加结果模型保险

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Doubly-Robust-Cross-Fitting.html
