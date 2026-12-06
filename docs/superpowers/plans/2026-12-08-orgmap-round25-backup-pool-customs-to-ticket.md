---
title: Round 25 Ticket——执行清单
doc_type: workflow
module: orgmap
topic: round25-ticket
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# Round 25 Ticket

| # | 卡 | 写卡 | 代码 | 引用 | 证据包 | repro | 同步 |
|---|---|---|---|---|---|---|---|
| 1 | HSCode-TrieHierarchy | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 2 | FreightSupplier-Staged | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 3 | SupplierRelief-ExAnte | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 4 | OneQuery-Multilingual | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 5 | RelevanceAdjudicate | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 6 | TaskWeave | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 7 | VISTA | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 8 | CrisisBench | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 9 | CSHallucination | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| 10 | FirstPriceBidding | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

门禁：build 1610/25/10615 PASS、validate rc=0、lint Links OK、合同测试 396+135 全绿。过程修复：2 处代码断言（边界键缺失/高风险词不匹配）+2 处引用路径（CatalogAgent 在 22、GeoExperiment 卡名）。
