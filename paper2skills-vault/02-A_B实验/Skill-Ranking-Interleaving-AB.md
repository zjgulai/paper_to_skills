---
title: 排序交叉实验 — 比传统 AB 更灵敏的排序系统评估
doc_type: knowledge
module: 02-A_B实验
topic: ranking-interleaving-ab
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
---

# Skill-Ranking-Interleaving-AB

## ① 算法原理

交叉实验（Interleaving Experiment） 是评估排序系统的高灵敏度方法，由 Netflix/Spotify 等推荐场景广泛使用。核心思想：在同一次会话中，将两个排序算法（A 和 B）的结果交叉混合展示给用户，通过用户点击哪个算法的结果来判断偏好，而非传统 AB 测试的&quot;分组对比&quot;。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Ranking-Interleaving-AB.html
print("[✓] Skill-Ranking-Interleaving-AB 已从生产站点同步")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Power-Analysis-Sample-Size]] — 混排的灵敏度优势要用样本量对比说明
- **可组合（combinable）**：[[Skill-Position-Bias-Debiasing-Rec]] — 靠点击判优必须先消除位次偏差

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Ranking-Interleaving-AB.html
