---
title: Round 21 Spec——运营场景细分纵深
doc_type: analysis
module: paper-to-skills
topic: orgmap-round21-ops-scenario-spec
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# Round 21 Spec：运营场景细分纵深（10 卡跨 7 席）

## 验收门禁

| 门禁 | 标准 |
|---|---|
| 卡片结构 | 五段式+frontmatter expert_seats |
| 代码实跑 | 10/10 PASS |
| reproducibility | 三 hash seed 跨进程一致 10/10 |
| 证据包 | 七件套齐备 |
| biz_map/ps_override | evidence_refs 逐字核验+回读 10/10 |
| build | 1570 Skills |
| validate/lint/合同测试 | 全绿 |

## 选题矩阵

| arXiv | 卡 | 席 | 场景 |
|---|---|---|---|
| 2609.04961 | SAM-D2Q | AGT-022 | listing-搜索需求对齐 |
| 2511.20867 | E-GEO | AGT-022 | GEO 可见性测量 |
| 2610.28454 | Toolflation | AGT-022 | GEO 操纵风险 |
| 2607.14396 | CatalogAgent | AGT-021 | 目录属性治理 |
| 2610.09985 | PricingAds | AGT-026 | 定价×话术联合 |
| 2604.23993 | EPM-RL | AGT-026 | 价格监控同款识别 |
| 2603.29888 | AlibabaCS | AGT-037 | 售后 AI 实地证据 |
| 2611.16778 | InvAdsReturns | AGT-016 | 退货耦合补货 |
| 2611.22921 | OfflineRLAudit | AGT-017 | 数字化投资前审计 |
| 2610.30932 | UserArena | AGT-006 | 购物用户仿真 |
