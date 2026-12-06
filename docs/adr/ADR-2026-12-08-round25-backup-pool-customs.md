---
title: ADR Round 25——备选池清偿+关务真空攻坚+纵深补链
doc_type: knowledge
module: orgmap
topic: round25-adr
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# ADR: Round 25 选题与结构决策

## 决策 1：关务真空攻坚用词族轮换而非继续加词

五轮 `tariff/customs declaration` 无果后，换 `HS code prediction/harmonized system` 词族当轮命中 2608.04464。**检索攻坚的杠杆在词族选择不在查询次数**。

## 决策 2：备选池全部萃取而非淘汰

VISTA/CrisisBench/TaskWeave 核验摘要后确认均有差异化定位：VISTA=通用覆盖导向（vs UserArena 购物专精/TwinStore 店铺级）；CrisisBench=战略模糊能力（vs BrandEval 效果测量）；TaskWeave=组织衰减机理（vs ORGWorld 静态评测）。备选池不是残次品池而是待核验池。

## 决策 3：AGT-032 第三卡走一价出价补链

广告席前两卡（节奏/采买）缺出价学习层。2605.09448 一价拍卖 Õ(T²ᐟ³) 遗憾界+shading 必需性补全三角。纵深第三卡优先级高于新席开垦。

## 决策 4：HS 编码归入 18-物流履约而非 21-合规决策

归类是履约链实操环节（清关），与 AGT-019 通途席位一致；21-合规决策保留给法规架构类（EULaw）。

## 决策 5：2507.01446 为 2025 年论文仍采纳

加航判例的法律分量+多智能体幻觉抑制架构价值不受年份影响；质量优先于新鲜度。
