---
title: native.sagegogo.com 3+50 第四轮 Skill 选题查漏补缺方案（1,400 卡里程碑）
date: 2026-12-01
status: approved
scope: 清零剩余 5 个 in_scope P1 节点 + 补强供应链/履约/财税 P2 节点
evidence_sources:
  - artifacts/taxonomy-baseline-2026-12-01.json
  - paper2skills-skills/playbook-generator/scripts/p4_quota.py
  - native.sagegogo.com:/opt/sanbao-orgmap/src/orgmap/sources/source-snapshot.json
---

# native.sagegogo.com 3+50 第四轮 Skill 选题查漏补缺方案

## 1. 本轮起点与目标
- **起点基线**：全库 **1,390** 张 Skill 卡，`57 / 59` `in_scope` 节点全部非空，仅余 **5 个 `P1` 节点**（`CO-01`、`CO-08`、`SP-02`、`SP-03`、`TP-07`，主卡均为 2）。
- **本轮目标**：
  1. Batch G（5 张）：将全部 5 个剩余 `P1` 节点升至 ≥3 卡，实现 **全库 `in_scope` 节点 P0/P1 双清零**。
  2. Batch H（5 张）：补强供应链/履约/财税 `P2` 薄节点（`SA-05`、`SA-06`、`OL-02`、`TP-08`、`TP-04`），并覆盖 `AGT-015`、`AGT-020`、`AGT-042` 等此前未覆盖岗位。

## 2. 本轮 10 个新选题（Batch G + Batch H）

### Batch G：`P1` 全面脱薄（5 张）
1. `SP-02` / `AGT-001`：`Skill-Brand-Portfolio-Halo-Effect-Attribution`
2. `SP-03` / `AGT-001`：`Skill-Strategic-Scenario-War-Gaming-Simulator`
3. `CO-01` / `AGT-024`：`Skill-Cross-Border-Storefront-Compliance-Readiness`
4. `CO-08` / `AGT-025`：`Skill-B2B-Key-Account-Margin-Wallet-Share`
5. `TP-07` / `AGT-040`：`Skill-Audit-Trail-Variance-Narrative-Generator`

### Batch H：供应链、履约与财税合规（5 张）
6. `SA-05` / `AGT-015`：`Skill-Supplier-OTIF-Leadtime-Drift-Predictor`
7. `SA-06` / `AGT-018`：`Skill-BOM-Component-Allocation-Bottleneck-Solver`
8. `OL-02` / `AGT-020`：`Skill-Split-Shipment-Fulfillment-Node-Router`
9. `TP-08` / `AGT-005` & `AGT-045`：`Skill-SOX-Duty-Segregation-Access-Matrix`
10. `TP-04` / `AGT-042`：`Skill-E-Invoicing-Cross-Border-Tax-Schema-Validator`

## 3. 关联文档
- 规格说明：`docs/superpowers/specs/2026-12-01-orgmap-round4-skill-topics-to-spec.md`
- 实施工单：`docs/superpowers/plans/2026-12-01-orgmap-round4-skill-topics-to-ticket.md`
- 架构决策记录：`docs/adr/ADR-2026-12-01-round4-p1-zero-and-supplychain-tax.md`
