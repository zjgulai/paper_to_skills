---
title: ADR Round 24 运营场景细分 IV
doc_type: architecture
module: paper2skills
topic: round24-ops-scenario4-adr
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# ADR: Round 24 运营场景细分 IV

## 决策

1. **AGT-032 广告投放席首次定向加深**：biz_nodes_catalog 确认 AGT-032 为媒体投放席（C-037），此前卡片经由 AGT-026 定价联动间接覆盖——本轮 FlexibleBudget+MediaTrading 双卡直绑。
2. **退货链三角闭环**：FraudBench（R23 防假凭证）+ReturnCostSharing（政策经济学）+PhoneValueBench（残值双真值）构成退货处置「防-价-值」全链。
3. **引用纪律再次验证**：Markdown-Perishable 真实归属 17-价格优化（凭记忆写成 04-供应链被扫描拦截）——fd 实测前置纪律必须延伸到写作期而非仅写后扫描。
4. **运营细分四轮主题图谱**：R21 搜索/售后/定价、R22 仓内/库存/直播、R23 退货/诚信/证据/工具、R24 履约成本/竞争经济学/广告采买/复购理由/组织验收——运营动作层覆盖趋近完整。

## 风险

工作区叠加 R20-R24 五批未提交变更（1560→1600 共 40 卡）。
