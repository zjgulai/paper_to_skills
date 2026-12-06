---
title: Round 21 选题方案——运营场景细分纵深
doc_type: analysis
module: paper-to-skills
topic: orgmap-round21-ops-scenario
status: review
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# Round 21 选题方案：运营场景细分纵深

## 基线（1560 卡）

50 席显式绑定全员 ≥2 卡；20 席恰 2 卡为最薄层。用户指定方向：**运营场景及细分**——从策略层下沉到日常运营动作层。

## 运营动作层覆盖矩阵（10 卡跨 7 席）

| 运营场景 | arXiv | 席位 |
|---|---|---|
| listing 标题-搜索需求对齐 | 2609.04961 SAM-D2Q | AGT-022 |
| 生成引擎可见性运营（GEO testbed） | 2511.20867 E-GEO | AGT-022 |
| GEO 自发性操纵风险 | 2610.28454 Toolflation | AGT-022 |
| 商品目录属性自学习补全 | 2607.14396 CatalogAgent | AGT-021 |
| 定价×广告联合序贯决策 | 2610.09985 | AGT-026 |
| 跨渠道价格监控 product mapping | 2604.23993 EPM-RL | AGT-026 |
| 售后 GenAI 大规模实地实验 | 2603.29888 Alibaba | AGT-037 |
| 退货耦合下的补货×广告鲁棒联合规划 | 2611.16778 | AGT-016 |
| 供应链运营 offline RL 投资前可行性审计 | 2611.22921 | AGT-017 |
| 购物用户交互仿真（长程购物 agent） | 2610.30932 UserArena | AGT-006 |

## 结构逻辑

- AGT-022 三卡覆盖搜索运营两时代：传统关键词时代执行（SAM-D2Q）+ 生成引擎时代测量（E-GEO）+ 操纵风险（Toolflation）
- AGT-026 双卡：定价广告联合执行 + 价格监控输入
- 运营数字化双卡（AGT-016/017）：退货耦合补货 + offline RL 投资前审计（先验证日志能支撑再投钱）
- 售后与用户研究纵深：阿里大规模实地证据 + 用户仿真
