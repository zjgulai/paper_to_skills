---
title: ADR Round 15 席位业务场景纵深萃取 II
doc_type: architecture
module: orgmap
topic: adr-round15-seat-scenario-depth2
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# ADR：Round 15 席位业务场景纵深萃取 II

## 状态

已接受（本地闭环，未发布）。

## 背景

Round 14 完成首轮席位纵深后，双口径实测显示仍有结构性薄席：AGT-008 新品孵化 13 命中 0 绑定、AGT-018 生产质量 17/0、AGT-037 售后、AGT-033 达人、AGT-034 CRM 命中虚高但绑定 0；Round 14 递延 AGT-042 税务、AGT-007 竞争情报、AGT-025 B2B 三席待清偿。

## 决策

1. **薄席清零优先于重复加固**：8 个薄席 10 张卡，制造质量/新品孵化/B2B 三组双卡成链，清偿全部 3 席递延账。
2. **物理工程席诚实放弃**：AGT-010/011/012（工业设计/硬件/软件算法）命中全场最低但无合格 agent 论文，不硬凑——席位覆盖不是计数游戏。
3. **证据门槛不放松**：VAT decomposition 选 pre-registered 对照实验而非更大样本的弱设计；SPAR 因有 1688 平台 20 万商户真实 A/B 而优先于仿真类证据。
4. **达人/CRM/法务证据入备选池**：InfluMatch、CRM 纵向 RCT、PatentAgentBench 证据合格但席位优先级靠后，递延 Round 16。

## 后果

- 业务运营 35 席中，制造质量/新品/渠道/售后/经营分析五条断点链首次成卡。
- 名实不符问题未根除：泛词命中虚高的席位仍需逐席专项核验，不能只靠关键词计数判断覆盖。
- 备选池证据充足，Round 16 可直接进入执行。

## 备选方案（已拒绝）

- 全覆盖广撒网（每席 1 卡）：拒绝，纵深链价值已验证高于单点贴标签。
- 先做 AGT-010/011/012：拒绝，无合格论文证据，硬凑违反真实性红线。
