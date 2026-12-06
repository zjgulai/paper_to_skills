---
title: Round 23 运营场景细分 III — 规格
doc_type: architecture
module: paper2skills
topic: round23-ops-scenario3-spec
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# Round 23 规格：运营场景细分 III

## 范围

10 卡，运营细分第三波：退货凭证打假、卖家 agent 诚信机制、定价因果治理、搭配组合、商品证据冲突、仿真-OR 计划分工、合成店铺、持续训练治理、千级工具基准、卖家洞察分解。

## 卡清单与席位

| arXiv | 卡 | 域 | 席位 |
|---|---|---|---|
| 2605.08820 | Skill-FraudBench-Refund-Evidence-Fake-Detection | 18-物流履约 | AGT-020 |
| 2607.28330 | Skill-HonestyMechanism-Marketplace-Agent-Reputation | 10-MAS | AGT-022 |
| 2609.10615 | Skill-CausalPricingGov-ActWaitExperiment | 17-价格优化 | AGT-026 |
| 2612.01323 | Skill-BasketCompletion-Product-Interaction | 17-价格优化 | AGT-026 |
| 2611.39498 | Skill-EviBench-Missing-Conflicting-Evidence | 22-数据采集工程 | AGT-021 |
| 2607.21354 | Skill-SPORD-Simulation-Propose-OR-Dispose | 04-供应链 | AGT-016 |
| 2610.30909 | Skill-TwinStore-Synthetic-Consumer-Platform | 16-智能体工程 | AGT-023 |
| 2611.17814 | Skill-GCAST-Governed-Continual-SelfTraining | 16-智能体工程 | AGT-022 |
| 2611.03982 | Skill-SLATE-LongHorizon-ToolSelection-Benchmark | 16-智能体工程 | AGT-047 |
| 2601.20048 | Skill-InsightAgents-Seller-Ops-Granularity | 14-用户分析 | AGT-021 |

## 验收门禁

1. 代码实跑 10/10；2. 引用零缺失；3. 证据包七件套 10/10；4. repro 10/10；
5. bizmap+ps_override 同步+逐字核验+回读；6. build 1580→1590 / validate rc=0 / lint Links OK；
7. 合同测试 396+135 全绿。
