---
title: Round 13 Agent 评估验证与人机监督执行清单
doc_type: workflow
module: orgmap
topic: agentic-evaluation-verification-oversight
status: review
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 13 Ticket：执行清单

- [x] T1: 盘点评估/验证/监督库存真空（oversight 0、rubric 0、verifier 1、judge 1、handoff 1）并锁定 C-017/C-054 靶点
- [x] T2: 检索 2026 最新论文、查重并完成 10 篇主选论文全文下载与关键证据核验
- [x] T3: 完成 Round 13 方案、Spec、Ticket、ADR 四份治理文档
- [x] T4: 撰写 10 张 Skill 卡片并通过 `verify_reproducibility.py`（实测 10/10，三种 PYTHONHASHSEED 输出一致）
- [x] T5: 补齐每篇文献 notes/extract/claim-ledger/bundle-manifest 并运行证据 validator（实测 10/10 PASS）
- [x] T6: 同步 `skill_biz_map.yaml`（1468→1478）与 `skill_ps_override.yaml`（+10）；evidence_refs 全部改为卡片正文逐字锚点
- [x] T7: 执行 `make build`（1490/25/10575）、`build_taxonomy_baseline.py --force`、`validate_taxonomy_assets.py`（PASS）；`make lint` PASS（Links OK）；修复 CARD-ANCHORS 回归（6 张卡关键数字织入正文）
- [x] T8: 汇总本地核验结果（合同测试全量通过）；提交、推送、部署、线上核验待用户另行授权
