---
title: ADR Round 21——运营场景细分纵深
doc_type: analysis
module: paper-to-skills
topic: adr-round21-ops-scenario
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# ADR：Round 21 运营场景细分纵深

## 决策

1. **方向由用户指定**：运营场景及细分——选题从策略层下沉到日常运营动作层（listing 优化、GEO 测量、目录治理、定价话术联合、价格监控、售后分层、退货耦合补货、数字化投资审计、用户行为仿真）。
2. **AGT-022 一席吃三卡**：搜索运营正经历 SEO→GEO 时代切换，SAM-D2Q（传统执行）+E-GEO（新代测量）+Toolflation（操纵风险）构成不可分割的三角，集中投放而非摊薄。
3. **CatalogAgent 归 AGT-021 而非 AGT-022**：目录属性是经营增长地基，北辰（Amazon 业务经营 owner）承担资产责任，觅位（运营执行）消费其产出——权责分离。
4. **退货耦合补货优先于纯补货优化**：2611.16778 的广告-退货内生耦合是运营细分最强的反直觉证据，直接改写大促备货公式。
5. **offline RL 审计归入运营数字化**：投资前可行性审计是运营自动化准入的第一道闸，避免「供应商说能就能」的百万级错误投资。

## 证据真空记录

- 达人/联盟运营（AGT-033）：连续两轮检索无强命中，证据真空仍存
- 关务/HS-code：第三轮确认真空
- 促销运营具体动作层：部分覆盖（定价×话术联合），纯促销节奏编排仍缺

## 过程教训

- evidence_refs 逐字核验再次拦截 2 处记忆性错误（「操纵」vs「市场失真」、「高价」vs「低价」）——程序核验不可替代
- 引用路径 11 处凭记忆写错（跨域引用真实归属：Globe 在 06、GEO-Defense 在 19、AIGP/Auction 在 06、EndtoEnd 在 13、Ladder/VOC 在 07-NLP-VOC）——fd 实测前置已四轮重复验证其必要性
