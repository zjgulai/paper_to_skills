---
title: Round 27 spec——长尾席位加固执行规格
doc_type: architecture
module: orgmap
topic: round27-longtail-seats-spec
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# Round 27 Spec：长尾席位加固

## 输入

- 提案：docs/strategy/2026-12-08-orgmap-round27-longtail-seats-proposal.md
- 基线：1620 卡 / 25 域 / 10615 边（commit 1e14b62 已上线）

## 交付物

1. 10 张 Skill 卡（07-NLP-VOC ×5、14-用户分析 ×3、10-MAS ×2）
2. 10 套证据包七件套
3. skill_biz_map 1598→1608→1618、skill_ps_override 1593→1603→1613（实际 1608+10=1618 / 1603+10=1613）
4. 治理四件套（本文件族）

## 门禁

- 代码实跑 10/10、引用零缺失、repro 10/10
- make build PASS（预期 1630 卡）
- validate_taxonomy_assets rc=0
- make lint Links OK
- 合同测试 396 passed + 135 subtests

## 方法约束（继承 R23-26 教训）

- evidence_refs 从卡片正文逐字提取（中文），yaml.dump 序列化写入
- fd 实测前置所有跨卡引用
- 流水线 python3 -u 前台执行（后台 heredoc 缓冲假死教训）
- PDF 下载后必须 pdftotext 验证（2612.00684 截断损坏重下教训）
