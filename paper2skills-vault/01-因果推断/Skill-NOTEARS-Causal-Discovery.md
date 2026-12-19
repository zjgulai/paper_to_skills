---
title: NOTEARS/DAGMA — 连续优化因果图结构学习
doc_type: knowledge
module: 01-因果推断
topic: notears-causal-discovery
status: deprecated
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-NOTEARS-Causal-Discovery

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Automated-Causal-Discovery]] 实测覆盖（同域，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。

## ① 算法原理

传统因果图学习（PC 算法、GES）依赖组合搜索，时间复杂度随变量数指数爆炸。NOTEARS（Zheng et al., NeurIPS 2018）的核心突破：将 DAG 约束转化为连续等式约束 h(W) = tr(e^{W⊙W})  d = 0（矩阵指数迹等式），使无环条件可被梯度下降优化。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-NOTEARS-Causal-Discovery.html
print("[✓] Skill-NOTEARS-Causal-Discovery 已从生产站点同步")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Causal-Discovery-PC-Algorithm]] — PC 的离散搜索是被连续化替代的基线
- **延伸（extends）**：[[Skill-LLM-Causal-Graph-Prior]] — LLM 先验可作 NOTEARS 的边约束与初始化

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-NOTEARS-Causal-Discovery.html
