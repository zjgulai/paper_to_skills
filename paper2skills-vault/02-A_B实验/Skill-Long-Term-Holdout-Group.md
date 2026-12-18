---
title: 长期保留组设计 — 防止新奇效应污染实验结论
doc_type: knowledge
module: 02-A_B实验
topic: long-term-holdout-group
status: deprecated
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Long-Term-Holdout-Group

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Long-Term-Holdout-Group-Design]] 实测覆盖（同域，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。

## ① 算法原理

新奇效应（Novelty Effect） 指用户对新功能/设计的短期过度反应，导致实验前期指标虚高，而长期指标回归基线甚至低于基线（习惯化效应）。学习效应（Learning Effect）则相反：有些功能（如推荐算法）随使用时间延长效果递增，短期实验严重低估长期收益。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Long-Term-Holdout-Group.html
print("[✓] Skill-Long-Term-Holdout-Group 已从生产站点同步")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Long-Horizon-Experiment-Effect]] — 新奇/学习效应即遗留效应，先量化才设保留组
- **可组合（combinable）**：[[Skill-Interference-Spillover-Correction]] — 长期共存组放大组间外溢，需干扰校正

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Long-Term-Holdout-Group.html
