---
title: ADR Round 20——五单薄席加固清零的决策记录
doc_type: architecture
module: paper-to-skills
topic: orgmap-round20-thin-seat-reinforce-adr
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# ADR: Round 20 五单薄席加固清零

## 状态

已接受（2026-12-08，本地闭环）

## 背景

Round 19 达成 50 席显式绑定零绑定清零后，绑定深度不均：5 席（AGT-007/019/024/034/047）仅 1 张显式卡，多数席位 2 张。单卡席位无法形成「评估+执行」链式纵深，席位能力画像单薄。

## 决策

1. **每席 +2 卡成链而非 +1 卡补缺**：单薄席问题的本质不是「缺一张卡」而是「无法成链」——单卡席位只有点没有链。10 卡配额正好覆盖 5 席×2 卡，全员 ≥2 显式卡。
2. **AGT-019 关务方向放弃直行**：三轮检索（customs/HS code/declaration）arXiv 2026 零命中。改走「运输中断不确定性」主线（早期预警+中断评测双卡）。关务侧写继续空缺——这是证据驱动的放弃而非选题失误，记入待解池。
3. **2604.08621 弃用**：查重发现其即 AGT-034 现有卡源论文。选题期查重（arXiv id grep）再次证明必要——这已是连续第三轮在选题期拦截重复萃取。
4. **CRM 双卡生成-测量强制配对**：CRMAgent（生成）+ MessagingRetention（效应测量）不是随意搭配——生成侧涨分≠用户侧受益，伤害指标（退订）恶化一票否决是母婴高骚扰敏感场景的结构性刚需。

## 过程教训复验

- write 工具写卡零截断（R19 教训落地）
- 引用路径 find 实测抓获 1 处错误（GeoExperiment 实际在 15-营销投放分析而非 13-广告分析）
- biz_map 同步先备份+逐字核验+回读验证，零事故
- arXiv 抓取 UA header + 串行，2610.34679 一次 502 重试后成功

## 后果

- 50 席显式绑定全员 ≥2 卡（待线上确认）
- 备选池余量：UserArena 2610.30932、EGI-BENCH 2610.27234、Agent A/B 2504.09723、Crisis-Bench 2601.05570、MindFuse 2512.04112、TaskWeave 2606.01199、E-GEO 2511.20867、pricing+advertising 2610.09985
- 待解池新增：关务/HS-code 方向 arXiv 证据真空（或非 arXiv 数据源）
