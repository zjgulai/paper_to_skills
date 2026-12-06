---
title: Round 17 零绑定席破零 + 弱席加固 萃取方案
doc_type: analysis
module: strategy
topic: orgmap-round17-zero-bind-seat
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 17：零绑定席破零 + 弱席加固（备选池清偿）

## 选题依据

显式 `expert_seats` 绑定实测（1520 卡）：AGT-028 本地化、AGT-039 用户社区**零绑定**；AGT-013/024/033/034/037/043 单卡薄弱。Round 16 备选池 5 篇已验证证据直接清偿。

## 10 卡清单

| # | arXiv | 方向 | 域 | expert_seats |
|---|---|---|---|---|
| 1 | 2608.21128 | geo-experiment 结构估计 MMM 参数 | 15-营销投放分析 | AGT-035, AGT-032 |
| 2 | 2611.22418 | CutAgent 创意基因驱动广告视频双 agent | 13-广告分析 | AGT-032, AGT-031 |
| 3 | 2606.01897 | CASTER/MEDEA UGC 社区共鸣评估 | 14-用户分析 | AGT-039 |
| 4 | 2611.06989 | Two-Ledger 交易粒度 AI 成本核算对账 | 21-合规决策 | AGT-040, AGT-041 |
| 5 | 2605.28369 | CyberJurors 电商纠纷裁决多 agent | 07-NLP-VOC | AGT-037 |
| 6 | 2611.07203 | τ-bench-LILT 多语言客服工具使用 | 07-NLP-VOC | AGT-028, AGT-037 |
| 7 | 2603.11333 | 短视频平台数字孪生政策评估 | 15-营销投放分析 | AGT-033 |
| 8 | 2601.02752 | EComStage 阶段化电商推理评估 | 07-NLP-VOC | AGT-036, AGT-037 |
| 9 | 2602.20684 | Agile V 产品验证（执行时核验，不合格则换 Mix-ECom） | 16-智能体工程 | AGT-013 |
| 10 | 2611.31466 | AdProducer 端到端 agentic 广告视频 | 13-广告分析 | AGT-032, AGT-031 |

## 备选池
2604.24929（LILT）、Mix-ECom（ICLR'26 混合型电商对话）、ECom-Bench 2507.05639。

## 关键设计
- 广告创意链双卡成链：CutAgent（基因驱动规划）+ AdProducer（端到端框架），与 R16 AgenticGen 构成创意三角。
- 售后席三卡纵深：CyberJurors（纠纷裁决）+ τ-bench-LILT（多语言工具使用）+ EComStage（阶段化诊断），与 R15 ServiceBench 互补。
- 双破零：AGT-028（多语言本地化）、AGT-039（社区共鸣）。
