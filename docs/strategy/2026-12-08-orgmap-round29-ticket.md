---
title: Round 29 勾稽 ticket——合规簇收官
doc_type: workflow
module: orgmap
topic: round29-ticket
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# Round 29 勾稽 ticket

## 数量勾稽
| 项 | 前 | 后 | Δ |
|---|---|---|---|
| Skills | 1640（R28 本地） | 1650 | +10 |
| biz_map | 1628 | 1638 | +10 |
| ps_override | 1623 | 1633 | +10 |
| Domains | 25 | 25 | 0 |
| Edges | 10621 | 10621 | 0 |

## 席位勾稽（frontmatter 显式绑定口径）
| 席位 | 前 | 后 | 新卡 |
|---|---|---|---|
| AGT-042 合账 | 2 | 6 | VATSplitPayment/TaxCode-SLM/InvoiceCategorise/FiscalFeedback |
| AGT-043 律衡 | 2 | 5 | PriorArtSearch/PatentClaim/CrossLingualPatent |
| AGT-004 知人 | 2 | 5 | ResumeIdentityCues/PromotionPipeline/OrgAIUsage |

## 里程碑
全图谱 50 席首次实现全员 ≥3 卡（1 卡席 R27 清零、2 卡席 R28+R29 清零）。

## 验证门禁
- 代码实跑 10/10（一次通过）
- 引用零缺失（修 4 处 fd 凭记忆错误）
- REPRO 10/10、证据包七件套 10/10
- 同步回读 10/10

## 状态
- [x] 全部本地门禁
- [ ] commit/push/deploy（待授权，与 R28 一批叠加）

## 门禁实测（终态）
| 门禁 | 结果 |
|---|---|
| make build | PASS 1650/25/10621 |
| make lint | PASS Links OK |
| 合同测试 | 396 passed + 135 subtests（117.13s，.venv python） |
- ticket closed
