---
title: Round 17 零绑定席破零+弱席加固 Spec
doc_type: architecture
module: strategy
topic: orgmap-round17-spec
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: human+ai
---

# Round 17 Spec：零绑定席破零 + 弱席加固

## 目标

- Skill 卡片 1520 → 1530（10 张 2026 论文卡，五段式+可跑 python 模板）
- AGT-028 本地化、AGT-039 用户社区双破零；AGT-013/033/037/036/035/040/041 弱席加固
- biz_map 1518 条、ps_override 1513 条同步，evidence_refs 逐字锚定
- 门禁全绿：reproducibility 10/10、build PASS、validate rc=0、lint Links OK、合同测试 396+135

## 十卡契约

| Skill | 域 | 席位 | arXiv |
|---|---|---|---|
| Skill-GeoExperiment-Structural-MMM-Calibration | 15-营销投放分析 | AGT-035/032 | 2608.21128 |
| Skill-Creative-Gene-Experience-Memory-Ad-Video | 13-广告分析 | AGT-032/031 | 2611.22418 |
| Skill-UGC-Community-Resonance-Social-CoT | 14-用户分析 | AGT-039 | 2606.01897 |
| Skill-TwoLedger-Agentic-Cost-Reconciliation | 21-合规决策 | AGT-040/041 | 2611.06989 |
| Skill-Dispute-MultiJuror-Deliberation-Verdict | 07-NLP-VOC | AGT-037 | 2605.28369 |
| Skill-Multilingual-ToolUse-Decay-Launch-Gate | 07-NLP-VOC | AGT-028/037 | 2611.07203 |
| Skill-Platform-Policy-DigitalTwin-Simulation | 15-营销投放分析 | AGT-033 | 2603.11333 |
| Skill-EComStage-TriPhase-Agent-Eval | 16-智能体工程 | AGT-036/037 | 2601.02752 |
| Skill-TaskLevel-Verification-Audit-Ready-Pipeline | 16-智能体工程 | AGT-013 | 2602.20684 |
| Skill-EndtoEnd-Agentic-Ad-Production-Consistency | 13-广告分析 | AGT-031/032 | 2611.31466 |

## 卡片规约

五段式：①算法原理（关键数字织入正文，CARD-ANCHORS 门禁）②母婴出海应用案例（含席位红线）③代码模板（实跑出 `[✓]`）④技能关联（跨域引用必须 find 核实实际路径）⑤商业价值评估。
frontmatter 含 expert_seats、source: arxiv:<id>。

## 证据包规约

papers/<域>/<id>/ 八件套：paper.pdf、paper-text.txt、arxiv-meta.txt、extract.md、notes.md、claim-ledger.json、bundle-manifest.json、verification_report.md（reproducibility 后补）。

## 风险与约束

- biz_map 任何批量修改前必须 cp 备份（R16 事故教训）
- 跨域引用域路径必须 find 实测（R14-16 卡散在 06/09/10/19 域）
- 未授权 commit/push/deploy
