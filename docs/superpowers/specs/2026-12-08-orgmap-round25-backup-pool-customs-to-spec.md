---
title: Round 25 Spec——备选池清偿+关务真空攻坚+纵深补链
doc_type: architecture
module: orgmap
topic: round25-spec
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# Round 25 Spec

## 输入

10 篇论文 PDF+全文（papers/<域>/<id>/），选题冻结见 strategy 文档。

## 产出契约

- 10 张 Skill 卡（vault 各域目录，frontmatter 含 expert_seats 显式绑定）
- 10 套证据包七件套（paper.pdf/paper-text.txt/arxiv-meta.txt/evidence.md/claim-ledger.json/repro.log/manifest.json）
- reproducibility：三进程 stdout hash 一致
- skill_biz_map/skill_ps_override 各 +10（evidence_refs 卡内中文逐字+yaml.dump）
- build 1610/25/edges 达标；validate rc=0；lint Links OK；合同测试 396+135

## 门禁顺序

代码实跑 → 引用 fd 实测+写后扫描 → 证据包 → repro → 同步回读 → build → validate → lint → 合同测试

## 教训固化

- evidence_refs 锚卡内中文非论文原文（MAP-HR4）
- YAML 用 yaml.dump 序列化（冒号陷阱）
- 引用写后扫描（连续多轮修复后清零）
