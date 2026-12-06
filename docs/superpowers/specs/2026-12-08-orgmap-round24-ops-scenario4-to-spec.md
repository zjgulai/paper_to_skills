---
title: Round 24 运营场景细分 IV — 规格
doc_type: architecture
module: paper2skills
topic: round24-ops-scenario4-spec
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# Round 24 规格

范围：10 卡（提案清单）。验收门禁沿用 R23 固化口径：

1. 代码实跑 10/10；2. 引用零缺失（fd 实测前置+写后扫描）；3. 证据包七件套 10/10；
4. repro 10/10；5. bizmap/ps_override 同步——**evidence_refs 锚卡片正文逐字、yaml.dump 序列化写入**（R23 教训）；6. build 1590→1600 / validate rc=0 / lint Links OK；7. 合同测试 396+135 全绿。
