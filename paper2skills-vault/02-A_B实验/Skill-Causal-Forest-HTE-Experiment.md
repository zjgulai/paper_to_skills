---
title: 因果森林异质处理效应 — 实验数据挖掘个体级 CATE
doc_type: knowledge
module: 02-A_B实验
topic: causal-forest-hte-experiment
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

# Skill-Causal-Forest-HTE-Experiment

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Causal-Forest-HTE-Experiments]] 实测覆盖（同域，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。

## ① 算法原理

异质处理效应（Heterogeneous Treatment Effects, HTE） 指不同用户群体对同一处理的响应程度不同。传统 A/B 测试只报告平均处理效应（ATE），而因果森林（Causal Forest, Wager &amp; Athey 2018）估计每个用户的条件平均处理效应 $\tau(x) = E[Y(1)  Y(0) | X = x]$。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Causal-Forest-HTE-Experiment.html
print("[✓] Skill-Causal-Forest-HTE-Experiment 已从生产站点同步")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-AB-Experimental-Design]] — 随机化与样本量达标是挖 HTE 的前提
- **可组合（combinable）**：[[Skill-Heterogeneous-Treatment-Effect-XLearner]] — 与 X-Learner 交叉校验 CATE 排序一致性

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Causal-Forest-HTE-Experiment.html
