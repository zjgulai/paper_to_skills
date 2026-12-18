---
title: Interleaving for Ranking AB Test — 排序系统的交叉实验（比传统 AB 更灵敏）
doc_type: knowledge
module: 02-A_B实验
topic: interleaving-ranking-ab-test
status: stable
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
---

# Skill-Interleaving-Ranking-AB-Test

## ① 算法原理

交叉实验（Interleaving） 是评估排序/推荐系统优劣的高灵敏度在线实验方法，由 Netflix、Amazon、Spotify 等广泛应用。核心思想：将两个候选排序列表合并展示给同一用户，通过用户点击行为直接推断哪个列表更好，而非比较两组不同用户的平均行为。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Interleaving-Ranking-AB-Test.html
print("[✓] Skill-Interleaving-Ranking-AB-Test 已从生产站点同步")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-AB-Experimental-Design]] — 懂分组 AB 才知混排为何省流量
- **延伸（extends）**：[[Skill-NeuralNDCG-Learning-to-Rank]] — 混排比较的正是 LTR 产出的排序

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Interleaving-Ranking-AB-Test.html
