---
title: Round 28 spec——2 卡席升 3 卡执行规格
doc_type: architecture
module: orgmap
topic: round28-two-to-three-spec
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# Round 28 Spec

## 输入
- 提案：docs/strategy/2026-12-08-orgmap-round28-two-to-three-proposal.md
- 基线：1630 卡（线上 live，commit 558cd0b）

## 交付物
1. 10 张卡（04-供应链×3、07/15/06/09/23/22/21 各一）
2. 10 套证据包七件套
3. skill_biz_map 1618→1628、skill_ps_override 1613→1623
4. 治理四件套

## 门禁
- 代码 10/10、引用零缺失、repro 10/10、build PASS（预期 1640）
- validate rc=0、lint Links OK、合同 396+135

## 方法约束（继承 R23-27 全部教训）
- arXiv 检索必须 XML per-entry 解析、下载后核对标题（本轮新教训）
- curl 抓元数据、pdftotext 验证、卡内逐字证据、yaml.dump、python3 -u
