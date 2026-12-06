---
title: ADR Round 29——合规簇收官的技术决策记录
doc_type: architecture
module: orgmap
topic: round29-adr
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# ADR Round 29

## 决策 1：三席域归属沿用既有卡
- AGT-042/043 既有卡均在 `21-合规决策`（VAT-Agent、Patent-Agent 等），004 在 `11-AI人文`（Oversight-Timing）。
- 新卡沿用同域，不另开目录。理由：席位-域映射一致性优先于主题细分。

## 决策 2：biz map 沿用 cvs/C-026 验证流口径
- R27/R28 全部新卡均用 `lane: cvs, role_node: C-026, deliverable: 带证据和适用范围的产品验证结论`。
- R29 同口径。理由：论文萃取卡的验证流定位一致，adjudicated_by 标注轮次。

## 决策 3：质性/工作论文证据口径
- 2608.12236 系 NBER 工作论文（自标 results subject to change）——卡内明示按方向性结论使用不引点估计。
- 2611.38336 配对实验因果证据等级高，数字可直接引用。

## 决策 4：引用路径 fd 前置实测
- 写后扫描拦截 4 处凭记忆错误（RelevanceAdjudicate 在 25-搜索流量工程非 16-搜索、SyntheticUsersFail 在 04 非 09、AlgorithmicManager 在 10 非 14、TaskWeave 在 16 非 10）。
- 教训：R26 零修复是侥幸，fd 前置纪律不能松懈。
