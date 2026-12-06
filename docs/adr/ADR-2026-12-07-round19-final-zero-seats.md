---
title: ADR Round 19——幻影席纠正与清零口径
doc_type: architecture
module: paper-to-skills
topic: adr-round19
status: review
created: 2026-12-07
updated: 2026-12-07
owner: self
source: human+ai
---

# ADR：Round 19 幻影席纠正与「清零」口径

## 决策
1. 席位测量口径修正为 range(1,51)——画布实为 AGT-001..050+MGT-001..003，R18 汇报的 AGT-051/052/053 是脚本幻影。
2. 「清零」定义：50 席每席至少 1 张 frontmatter `expert_seats` 显式绑定卡。
3. 写卡工具从 shell heredoc 改为 write 工具——heredoc 超 6KB 存在截断风险（本轮实锤 2 次）。

## 理由
- 幻影席导致 R18 汇报偏差——测量脚本必须对齐画布真实范围。
- heredoc 截断是静默失败——write 工具原子写入无此风险。

## 后果
- 后续轮次测量口径统一；汇报数字可复算。
