---
title: Round 14 席位业务场景纵深萃取执行清单
doc_type: workflow
module: orgmap
topic: seat-scenario-depth-extraction
status: review
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 14 Ticket：执行清单

- [x] T1: 读取 Career_map 3+50 名册与 seat-node crosswalk，按席位业务场景实测库存覆盖（AGT-009 仅 4 卡等薄席证据）
- [x] T2: 检索并确认 10 篇 2026 论文证据（谈判×4/导购×2/市场治理×2/经营仿真×1/需求派生×1），税务与竞争情报因证据不足诚实递延
- [x] T3: 下载 10 篇 PDF+全文+元数据至 papers/<域>/<arxiv>/ 规范路径
- [x] T4: 撰写 10 张五段式 Skill 卡并通过 verify_reproducibility.py（实测 10/10，三种 PYTHONHASHSEED 逐字节一致）
- [x] T5: 补齐每篇 notes/extract/claim-ledger/bundle-manifest/verification-report（ledger 结构校验 10/10 PASS）
- [x] T6: 同步 skill_biz_map.yaml（+10 至 1488）与 skill_ps_override.yaml（+10），evidence_refs 全部逐字锚定正文
- [x] T7: build_taxonomy_baseline --force、make build（1500/25/10595）、validate_taxonomy_assets（PASS）、make lint（PASS Links OK）、合同测试 396 passed+135 subtests；修复 CARD-ANCHORS 回归 2 卡
- [x] T8: 汇总本地核验结果完成；提交、推送、部署、线上核验待用户另行授权
