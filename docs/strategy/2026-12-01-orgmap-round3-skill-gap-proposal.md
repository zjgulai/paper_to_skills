---
title: native.sagegogo.com 3+50 第三轮 Skill 选题查漏补缺方案
date: 2026-12-01
status: approved
scope: 加固 4 个单卡 P1 节点 + 补厚 P1 财务/拒付 + 关闭 AGT-010/011 partial 与 TP-04 资金池
evidence_sources:
  - artifacts/taxonomy-baseline-2026-12-01.json
  - paper2skills-skills/playbook-generator/scripts/p4_quota.py
  - native.sagegogo.com:/opt/sanbao-orgmap/src/orgmap/sources/source-snapshot.json
---

# native.sagegogo.com 3+50 第三轮 Skill 选题查漏补缺方案

## 1. 本轮起点基线
- 前两轮上线后，`https://skill.sagegogo.com` 已达 **1,380** 张 Skill 卡，**57 / 59 个 `in_scope` 业务节点 100% 非空**。
- 剩余高优结构性薄弱点：
  1. **4 个仅 1 张主卡的 `P1` 节点**：`SP-02`、`SP-03`、`CO-01`、`CO-08`。
  2. **4 个仅 2 张主卡的 `P1` 节点**：`TP-01`、`TP-03`、`TP-07`、`OL-09`。
  3. **3+50 研发工程 `partial` 空白**：`AGT-011`（3 项全 `partial`）与 `AGT-010`（可用性验证 `partial`），以及 `TP-04`（跨境资金池，仅 3 卡）。

## 2. 本轮 10 个新选题（Batch E + Batch F）

### Batch E：加固单卡 `P1` 与支付对账（5 张）
1. `SP-02` / `AGT-001`：`Skill-Cannibalization-Aware-SKU-Line-Pruning`（产品线与渠道组合防自相残杀精简优化）
2. `SP-03` / `AGT-001`：`Skill-Quarterly-Rolling-Forecast-Rebalancing`（季度滚动经营预测与预算动态再平衡）
3. `CO-01` / `AGT-024`：`Skill-Marketplace-Onboarding-Fee-Margin-Simulator`（新平台入驻佣金结构、履约模式与盈亏平衡仿真）
4. `CO-08` / `AGT-025`：`Skill-Distributor-Rebate-Volume-Tier-Design`（B2B 经销商阶梯返利与年度目标回扣合约设计）
5. `TP-01` / `AGT-040`：`Skill-Payment-Gateway-Fee-Leakage-Audit`（多支付通道手续费隐性加价、汇损与错扣审计）

### Batch F：应付优化、拒付聚类、研发工程与跨境资金池（5 张）
6. `TP-03` / `AGT-040`：`Skill-Dynamic-Early-Payment-Discount-AP`（采购应付动态早付折扣 vs 现金机会成本优化）
7. `OL-09` / `AGT-040`：`Skill-Friendly-Fraud-Pattern-Cluster-Detector`（恶意拒付“友好欺诈”团伙模式聚类与风控协同）
8. `IO-06` / `AGT-011`：`Skill-Design-For-Manufacturability-Tolerance-Check`（母婴结构件 DFM 可制造性与公差良率风险审查）
9. `IO-06` / `AGT-010`：`Skill-Baby-Product-Ergonomic-Usability-Eval`（母婴产品人因可用性验证与单手操作误用检测）
10. `TP-04` / `AGT-040`：`Skill-Cross-Currency-Liquidity-Sweep-Optimizer`（跨境多币种资金池归集、头寸调拨与汇率敞口对冲）

## 3. 关联文档
- 规格说明：`docs/superpowers/specs/2026-12-01-orgmap-round3-skill-topics-to-spec.md`
- 实施工单：`docs/superpowers/plans/2026-12-01-orgmap-round3-skill-topics-to-ticket.md`
- 架构决策记录：`docs/adr/ADR-2026-12-01-round3-p1-reinforcement-and-rd-gaps.md`
