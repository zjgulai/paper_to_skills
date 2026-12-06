---
title: Round 11 三宝画布核心机制深化萃取方案
doc_type: analysis
module: orgmap
topic: canvas-mechanism-depth
status: approved
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 11：三宝画布核心机制深化萃取方案

- **基线**：Round 10 后 `skill_pages = 1460`，`53 / 53` 席位按数量口径职责满配。
- **问题**：满配口径只比较 `len(prim) >= len(duties)`，不代表画布机制有足够显性证据。实测卡片正文显式引用：`C-017` 1 张、`C-054` 1 张、`C-055/056` 1 张、`C-016` 2 张、`C-050` 2 张、`C-007/008` 1 张。
- **目标**：新增 10 张非重复 Skill 卡（`1460 -> 1470`），从“席位数量满配”推进到“画布核心机制有专属可执行能力”。

## 选题清单

| Skill ID | 域目录 | 机制 | 席位 | 主文献 |
|---|---|---|---|---|
| `Skill-Agent-Tool-Scope-Policy-Decision-Gate` | `16-智能体工程` | `C-016` | `AGT-050` | `arxiv:2606.20023` |
| `Skill-Agent-Open-Privilege-Exposure-Audit` | `19-风控反欺诈` | `C-016` | `AGT-050` | `arxiv:2609.26900` |
| `Skill-Agent-Human-Handoff-Competency-Eligibility-Gate` | `10-MAS` | `C-017` | `AGT-004`, `AGT-002` | `arxiv:2506.03102` |
| `Skill-Experience-Candidate-Isolation-Quarantine-Workflow` | `08-知识图谱` | `C-050` | `AGT-048`, `MGT-002` | `arxiv:2308.10144` |
| `Skill-Experience-Memory-Reuse-Transfer-Risk-Calibration` | `08-知识图谱` | `C-050` | `AGT-048`, `MGT-002` | `arxiv:2604.27003` |
| `Skill-Stage-Gate-Requirement-Traceability-Completeness` | `04-供应链` | `C-054` | `AGT-013` | `arxiv:2602.01253` |
| `Skill-Context-Aware-Capability-Drift-Detection` | `12-ML基础` | `C-055` | `AGT-048`, `MGT-003` | `arxiv:2203.08644` |
| `Skill-Requirement-Change-Impact-Propagation-Review` | `08-知识图谱` | `C-056` | `AGT-048`, `MGT-003` | `arxiv:1608.02757` |
| `Skill-Hash-Chained-Source-Document-Audit-Trail` | `22-数据采集工程` | `C-007/008` | `AGT-005`, `AGT-040` | `arxiv:2605.13109` |
| `Skill-Financial-Evidence-Graph-Reconciliation-Trace` | `23-运营财务` | `C-007/008` | `AGT-040`, `MGT-003` | `arxiv:2608.18534` |

## 决策

- 不扩充 `biz_nodes_catalog.yaml` 59 节点，不改变 HR-5。
- 机制卡以 `expert_seats` 显性绑定席位；分类真值表按 `lane=cvs` 或可证明的业务节点归属裁决。
- 每张卡保留真实论文 PDF、摘要元数据、萃取说明、claim ledger 与 reproducibility 验证报告。
- 本轮只做本地闭环；提交、推送、部署与线上核验另行授权。
