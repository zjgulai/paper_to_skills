---
title: Round 18 零绑定席破零 III Spec
doc_type: architecture
module: strategy
topic: orgmap-round18-spec
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: human+ai
---

# Round 18 Spec：运营核心链破零（定价/库存/物流/搜索/合规/VOC）

## 目标

- Skill 卡片 1530 → 1540（10 张 2026 论文卡）
- 8 席破零：AGT-026/017/019/020/022/044/006/038（AGT-029 沾边覆盖）
- biz_map 1528、ps_override 1523 同步，evidence_refs 逐字锚定
- 门禁全绿：reproducibility 10/10、build PASS、validate rc=0、lint Links OK、合同测试 396+135

## 十卡契约

| Skill | 域 | 席位 | arXiv |
|---|---|---|---|
| Skill-AIGP-LongTerm-Value-Pricing-Alignment | 06-增长模型 | AGT-026 | 2606.26787 |
| Skill-Auction-Pricing-Competence-Benchmark | 06-增长模型 | AGT-026/035 | 2608.00102 |
| Skill-Stocktake-Knowing-Doing-Inventory-Audit | 04-供应链 | AGT-017 | 2607.13618 |
| Skill-SabreAgent-DesignTime-Inventory-Control | 04-供应链 | AGT-017 | 2609.19760 |
| Skill-SupChain-SOP-Orchestration-Fidelity-Gate | 18-物流履约 | AGT-019/020 | 2602.07342 |
| Skill-Globe-Listing-Behavior-Handbook-Evolution | 06-增长模型 | AGT-022 | 2610.23709 |
| Skill-GEO-Manipulation-Persuasion-Defense | 19-风控反欺诈 | AGT-022/029 | 2605.21948 |
| Skill-CTrace-Runtime-GDPR-Conformance | 21-合规决策 | AGT-044 | 2606.19242 |
| Skill-LadderTeam-JTBD-Demand-Elicitation | 07-NLP-VOC | AGT-006 | 2608.17029 |
| Skill-VOC-Context-Graph-Analysis | 07-NLP-VOC | AGT-038/006 | 2610.09375 |

## 纵深链

- 定价链：AIGP 执行 + Bazaar 评估（获客/利润分裂+冲击适应悖论）
- 库存链：STOCKTAKE knowing-doing 测量 + SabreAgent design-time 反直觉架构
- 搜索攻防对：Globe 优化进化 + SCI-Defense 反操纵
- VOC 链：LadderTeam 主动深挖 + Context Graph 被动分析

## 排除与认知修正

- 2601.12024 Beyond Sentiment 已在库存（Skill-MAA-Review-to-Action）不重复
- R17 汇报「零绑定清零」不准确：实测 R18 起点 18 席零绑定，本轮覆盖 8 席，AGT-001/023/030 递进 R19
