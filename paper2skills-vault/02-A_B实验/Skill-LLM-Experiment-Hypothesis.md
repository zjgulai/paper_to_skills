---
title: LLM 辅助实验假设生成 — AI 驱动的 A/B 测试优先级排序
doc_type: knowledge
module: 02-A_B实验
topic: llm-experiment-hypothesis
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

# Skill-LLM-Experiment-Hypothesis

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-LLM-Experiment-Hypothesis-Generation]] 实测覆盖（同域，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。

## ① 算法原理

传统 A/B 测试假设生成依赖人工经验，存在认知偏差（确认偏误、可得性启发）和覆盖盲区。LLM 辅助假设生成通过结构化 Prompt 框架，让大语言模型基于业务数据、用户行为洞察和学术研究，系统生成实验假设并进行多维度优先级评分。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-LLM-Experiment-Hypothesis.html
print("[✓] Skill-LLM-Experiment-Hypothesis 已从生产站点同步")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-AB-Experimental-Design]] — 假设须落成可执行实验设计才能排期
- **可组合（combinable）**：[[Skill-LLM-Assisted-CUPED-Covariate-Selection]] — 同属 LLM 辅助实验链路，假设生成后接协变量选择

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-LLM-Experiment-Hypothesis.html
