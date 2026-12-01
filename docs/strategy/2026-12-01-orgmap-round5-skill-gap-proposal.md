---
title: native.sagegogo.com 3+50 第五轮 Skill 选题查漏补缺方案（1,410 卡）
date: 2026-12-01
status: approved
scope: 将 10 个 3 卡 P2 节点同步抬升至 4 卡（Batch I + Batch J）
evidence_sources:
  - artifacts/taxonomy-baseline-2026-12-01.json
  - paper2skills-skills/playbook-generator/scripts/p4_quota.py
---

# native.sagegogo.com 3+50 第五轮 Skill 选题查漏补缺方案

## 1. 本轮起点与目标
- **起点基线**：全库 **1,400** 卡，`in_scope` 节点 P0/P1 已双清零，仅余 11 个处于 3 卡起点的 `P2` 节点。
- **本轮目标**：将其中 10 个 3 卡 `P2` 节点（`CO-01/08/10`、`OL-05/09`、`SP-02/03`、`TP-01/02/03`）全部抬升至 4 卡。

## 2. 本轮 10 个新选题（Batch I + Batch J）

### Batch I：渠道、B2B 拼柜、独立站与售后防滥用（5 张）
1. `CO-01` / `AGT-024`：`Skill-Omnichannel-Catalog-Attribute-Mapping`
2. `CO-08` / `AGT-025`：`Skill-B2B-MOQ-Pallet-Load-Optimizer`
3. `CO-10` / `AGT-023`：`Skill-DTC-Post-Purchase-Upsell-Timing`
4. `OL-05` / `AGT-037`：`Skill-Returnless-Refund-Abuse-Threshold`
5. `OL-09` / `AGT-040`：`Skill-Chargeback-Alert-Preemption-Router`

### Batch J：战略预警、保证金、催收节奏与防重复请款（5 张）
6. `SP-02` / `AGT-001`：`Skill-New-Product-Launch-Cannibalization-Gate`
7. `SP-03` / `AGT-001`：`Skill-Quarterly-OKR-Leading-Indicator-Early-Warn`
8. `TP-01` / `AGT-040`：`Skill-Rolling-Reserve-Cash-Release-Tracker`
9. `TP-02` / `AGT-040`：`Skill-B2B-Dunning-Sequence-Escalation-Cadence`
10. `TP-03` / `AGT-040`：`Skill-Vendor-Duplicate-Invoice-Anomaly-Guard`

## 3. 关联文档
- 规格说明：`docs/superpowers/specs/2026-12-01-orgmap-round5-skill-topics-to-spec.md`
- 实施工单：`docs/superpowers/plans/2026-12-01-orgmap-round5-skill-topics-to-ticket.md`
- 架构决策记录：`docs/adr/ADR-2026-12-01-round5-p2-reinforcement.md`
