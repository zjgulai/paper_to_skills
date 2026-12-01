---
title: native.sagegogo.com 3+50 第二轮 Skill 选题查漏补缺与辅卡收拢方案
date: 2026-12-01
status: approved
scope: CO-10/TP-07 辅卡收拢 + 10 个新 Skill 选题（Batch C + Batch D）
evidence_sources:
  - artifacts/taxonomy-baseline-2026-12-01.json
  - paper2skills-skills/playbook-generator/scripts/p4_quota.py
  - native.sagegogo.com:/opt/sanbao-orgmap/src/orgmap/sources/source-snapshot.json
---

# native.sagegogo.com 3+50 第二轮 Skill 选题查漏补缺与辅卡收拢方案

## 1. 本轮起点基线（第一轮上线后实测）
- **线上资产**：`https://skill.sagegogo.com` 已同步至 **1,370** 张 Skill 卡（有效 **1,322** / 空壳 **48**），`55 / 59` 业务节点已有主归属。
- **剩余 `in_scope` 空节点**：仅剩 `CO-10`（`AGT-023` 自航，主 0 / 辅 38）与 `TP-07`（`AGT-040` 清账，主 0 / 辅 16）。
- **重点薄节点与 3+50 契约缺口**：`TP-02`（主 2）、`OL-05`（主 2）、`SA-07`（`AGT-018` `cr_ao_001_overlay` 批次召回证据包）、`AD-01`（`AGT-031`）、`SP-04`（`AGT-001`）、`CVS-02`（`AGT-047/048` 知识证据漂移检测）。

## 2. 本轮 10 个新选题（Batch C + Batch D）+ 辅卡收拢

### Batch C：独立站、关账合并与动态授信（5 张）
1. `CO-10` / `AGT-023`：`Skill-DTC-Checkout-Funnel-Friction-Optimization`（结账漏斗摩擦诊断与转化优化）
2. `CO-10` / `AGT-023`：`Skill-DTC-Subscription-Retention-Cohort-Engine`（母婴耗材订阅制复购与流失干预）
3. `TP-07` / `AGT-040`：`Skill-Automated-Month-End-Close-Accrual-Engine`（月末关账预提/摊销自动校验与对账）
4. `TP-07` / `AGT-040`：`Skill-Intercompany-Transfer-Pricing-Elimination`（跨境多主体关联交易内部抵消与转移定价核对）
5. `TP-02` / `AGT-040`：`Skill-B2B-Credit-Limit-Dynamic-Adjustment`（B2B 客户动态授信额度调整与预期坏账拨备）

### Batch D：争议前止损、批次召回与知识自检（5 张）
6. `OL-05` / `AGT-037`：`Skill-Pre-Dispute-Refund-Goodwill-Optimizer`（争议前取消/退款与部分补偿最优止损）
7. `SA-07` / `AGT-018`：`Skill-Batch-Lot-Recall-Traceability-Isolation`（母婴批次质量追溯、隔离范围界定与召回证据包）
8. `AD-01` / `AGT-031`：`Skill-Brand-Voice-Consistency-Compliance-Scorer`（跨市场品牌调性与母婴宣称合规一致性评分）
9. `SP-04` / `AGT-001`：`Skill-Capital-Allocation-Payback-Stress-Test`（新品/新市场资本开支回收期与现金流压力测试）
10. `CVS-02` / `AGT-047/048`：`Skill-Knowledge-Card-Evidence-Drift-Detector`（Skill 知识卡实测证据漂移检测与版本过期告警）

### `CO-10` / `TP-07` 辅卡收拢策略
- 在同步阶段从 `CO-10`（38 张辅卡）与 `TP-07`（16 张辅卡）中各自筛选 1–2 张主题最直接归属独立站运营或关账审计的现有有效卡，评估将其主归属升级至 `CO-10`/`TP-07`（同时把原主归属降为辅归属），确保不因收拢造成原节点变空。

## 3. 关联文档
- 规格说明：`docs/superpowers/specs/2026-12-01-orgmap-round2-skill-topics-to-spec.md`
- 实施工单：`docs/superpowers/plans/2026-12-01-orgmap-round2-skill-topics-to-ticket.md`
- 架构决策记录：`docs/adr/ADR-2026-12-01-round2-consolidation-and-gap-fill.md`
