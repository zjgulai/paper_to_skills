---
title: Round 15 席位业务场景纵深萃取 II Ticket
doc_type: workflow
module: orgmap
topic: seat-scenario-depth2-ticket
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 15 Ticket

## 任务勾稽

- [x] T1: 53 席覆盖实测（全文关键词+显式绑定双口径）与选题冻结；方案蓝图落盘
- [x] T2: 10 篇论文 PDF/全文/元数据下载核验，关键数字 grep 验证，无备选替换
- [x] T3: 10 张五段式卡片写入，③ python 逐卡实跑 PASS（修复 4 处代码缺陷：评分公式/归因门语义/留痕/匹配）
- [x] T4: 证据包 10 套（notes/extract/claim-ledger/bundle-manifest）
- [x] T5: verify_reproducibility 10/10 通过 + verification_report；claim ledger 10/10 PASS
- [x] T6: biz_map 1488->1498 / ps_override +10；evidence_refs 逐字校验 10/10
- [x] T7: baseline --force、make build（1510/25/10615）、validate PASS（CARD-ANCHORS 零新增）、lint PASS Links OK、合同测试 396 passed+135 subtests
- [x] T8: 汇总本地核验结果完成；提交、推送、部署、线上核验待用户另行授权

## 执行记录

- 执行方式：选项 4 本会话直接执行（无 board）。
- 域归属：04-供应链×2 / 10-MAS×1 / 06-增长模型×2 / 19-风控反欺诈×1 / 07-NLP-VOC×1 / 09-DataAgent-LLM×2 / 21-合规决策×1。
- 跨域引用修复 3 处（Hash-Chained 在 22-数据采集工程、Corpus-Skill 在 16-智能体工程、Ontology-Guided 在 12-ML基础）。
