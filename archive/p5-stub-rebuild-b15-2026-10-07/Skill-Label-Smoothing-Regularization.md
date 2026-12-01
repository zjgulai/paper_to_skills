---
title: 标签平滑正则化 — 改善过拟合与模型置信度校准
doc_type: knowledge
module: 12-ML基础
topic: label-smoothing-regularization
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
---

# Skill-Label-Smoothing-Regularization

## ① 算法原理

标签平滑（Label Smoothing）将硬标签（onehot）替换为软标签：对真实类别分配概率 1−ε，对其余 K−1 类均分 ε/(K−1)，从而防止模型以极端 logit 差距拟合训练集。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Label-Smoothing-Regularization.html
print("[✓] Skill-Label-Smoothing-Regularization 已从生产站点同步")
```

## ④ 技能关联


## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Label-Smoothing-Regularization.html
