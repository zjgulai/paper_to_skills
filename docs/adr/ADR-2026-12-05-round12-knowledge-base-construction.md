---
title: ADR-2026-12-05 Round 12 知识库构建与知识演化
doc_type: architecture
module: orgmap
topic: knowledge-base-construction-evolution
status: accepted
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# ADR-2026-12-05-round12：补齐知识库构建上游

- **状态**：已采纳（2026-12-05）
- **背景**：Round 11 补的是画布核心机制深度，但库存审计显示知识类能力仍偏检索和运维侧，缺少“知识库如何被构建、验证、扩展并演化”的上游方法。用户明确要求 Round 12 必须包含知识库构建，并使用更新的研究依据。
- **决策**：Round 12 以“知识库构建与知识演化”为单一主题萃取 10 张卡，覆盖 LLM 原生消歧构建、ontology-grounded 构建、财务时序 KG、企业语料到 Skill、ontology 反馈分析、构建 benchmark、专家扩展、实验反哺、记忆完整性和语义边界记忆演化。
- **证据边界**：论文结果只作为公开证据；本地代码只证明模板可复现；业务 ROI 全部保持 L0 假设，不能写成生产事实。
- **后果**：站点 Skill 页数预计 `1470 -> 1480`；本轮会与 Round 11 共同处于同一未发布工作区，发布前必须一次性审查两轮 diff。
