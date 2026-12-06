---
title: ADR Round 16 广告投放·归因纵深萃取
doc_type: architecture
module: adr
topic: round16-ads-delivery-attribution
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---
# ADR：Round 16 广告投放·归因纵深 + 备选池薄席清偿

## 决策
按用户点名萃取广告投放/归因 agentic 纵深 5 卡 + 备选池薄席 5 卡（达人/CRM/法务/税务/新市场）。

## 理由
1. 库存 100 张广告卡全是 2026-06 前 human+ai 方法萃取、无论文证据、AGT-032 显式绑定 0——L1 厚 L2 空，用户点名精准命中库存结构性缺口。
2. 2026H2 agentic advertising 证据成熟且含稀有线上 A/B（AgenticGen TikTok +9.61% Advv）与真实部署（食人修正 TikTok 多市场 -15pp）——萃取窗口正确。
3. 弃用 AdPilot（无 arXiv 全文）维持证据规范一致性，不为论文影响力破例。

## 替代方案
- 广告 7 卡+薄席 3 卡：薄席欠债（AGT-033/034/043 自上轮起）继续累积，拒绝。
- AdPilot 以 ACM 摘要为证据：违反全文核验规范，拒绝。

## 后果
AGT-032 获 5 卡端到端链（执行→评估→归因×2→创意）；备选池薄席清偿完毕，下轮选题空间重新打开。
