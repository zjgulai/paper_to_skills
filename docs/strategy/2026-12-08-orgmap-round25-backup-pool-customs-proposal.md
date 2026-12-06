---
title: Round 25 方案——备选池清偿+关务真空攻坚+纵深补链
doc_type: analysis
module: orgmap
topic: round25-backup-pool-customs
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# Round 25 方案：备选池清偿+关务真空攻坚+纵深补链

## 背景

R20-24 五轮已上线（commit a5bac08，1600/25/10615）。本轮三重目标：
1. **备选池清偿**：VISTA/CrisisBench/TaskWeave 三篇积压多轮，逐篇核验萃取
2. **关务/HS-code 证据真空攻坚**：连续五轮检索真空，本轮换词族（HS code prediction/harmonized system）破冰
3. **纵深补链**：AGT-032 广告席第三卡完成「节奏-采买-出价」三角

## 选题（10 篇，去重 CLEAN）

| arXiv | 卡 | 席位 | 域 |
|---|---|---|---|
| 2608.04464 | HSCode-TrieHierarchy-SLM | AGT-019 | 18-物流履约 |
| 2612.02654 | FreightSupplier-Staged-Nearshoring | AGT-019 | 18-物流履约 |
| 2609.07293 | SupplierRelief-ExAnte-Timing | AGT-016 | 04-供应链 |
| 2611.33653 | OneQuery-Multilingual | AGT-022 | 25-搜索流量工程 |
| 2611.02758 | RelevanceAdjudicate-Verifier | AGT-022 | 25-搜索流量工程 |
| 2606.01199 | TaskWeave-LongHorizon-Org | AGT-001 | 16-智能体工程 |
| 2606.11079 | VISTA-User-Simulation-Toolkit | AGT-023 | 16-智能体工程 |
| 2601.05570 | CrisisBench-Strategic-Ambiguity | AGT-030 | 15-营销投放分析 |
| 2507.01446 | CSHallucination-MultiAgent | AGT-037 | 16-智能体工程 |
| 2605.09448 | FirstPriceBidding-BudgetRoS | AGT-032 | 15-营销投放分析 |

## 关键反直觉锚点

- HS 编码：<10B 小模型+结构约束超零样本大模型，HS6 +49.96%——归类错误主因是生成结构上不存在的编码
- 供应商救济：93.5% 救济由持续关系承载、89-91% 在 7 天内——可恢复性是供应商选择隐藏维度
- Crisis-Bench：一律诚实的「童子军道德」对专业场景强加透明度税
- 客服幻觉：加航判例——chatbot 错误建议公司负法律责任
- 一价拍卖：二元反馈 Õ(T²ᐟ³)，shading 必需，HoB 日志值得付溢价
- VISTA：保真度≠行为覆盖度，高保真低覆盖=舒适区高分上线即崩

## 检索决策记录

- 关务词族突破：`tariff` 词族五轮无果，换 `HS code prediction` 命中 2608.04464——词族选择是检索攻坚关键
- size recommendation 词族全是统计/云计算噪音，弃用
- 备选池三篇核验后全部值得萃取（VISTA 与 UserArena/TwinStore 差异化定位为通用覆盖导向）

## 预期

1600→1610 卡；AGT-032 三角闭环；关务真空清零。
