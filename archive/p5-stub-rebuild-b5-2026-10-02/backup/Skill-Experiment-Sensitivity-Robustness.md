---
title: Experiment Sensitivity &amp; Robustness — 实验结果鲁棒性检验（Winsorization/截尾）
doc_type: knowledge
module: 02-A_B实验
topic: experiment-sensitivity-robustness
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
---

# Skill-Experiment-Sensitivity-Robustness

## ① 算法原理

电商 AB 实验中，收入/客单价等指标往往服从重尾分布（HeavyTailed Distribution）——少数超高客单订单能显著拉高均值，导致实验结论对极端值高度敏感。Winsorization（截尾处理） 和 Trimmed Mean（截断均值） 是解决该问题的主流工业方法。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Experiment-Sensitivity-Robustness.html
print("[✓] Skill-Experiment-Sensitivity-Robustness 已从生产站点同步")
```

## ④ 技能关联


## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Experiment-Sensitivity-Robustness.html
