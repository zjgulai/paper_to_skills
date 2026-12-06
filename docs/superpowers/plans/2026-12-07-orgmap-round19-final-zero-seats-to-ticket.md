---
title: Round 19 Ticket——执行勾稽
doc_type: workflow
module: paper-to-skills
topic: orgmap-round19-ticket
status: review
created: 2026-12-07
updated: 2026-12-07
owner: self
source: human+ai
---

# Round 19 Ticket

| # | 事项 | 状态 |
|---|---|---|
| 1 | 选题冻结+去重 CLEAN（SimPersona/EComBench 已有卡弃用） | ✅ |
| 2 | PDF 10/10+全文转换+元数据 10/10+关键数字核验 | ✅ |
| 3 | 10 卡落盘+逐卡实跑 PASS+引用零缺失 | ✅ |
| 4 | 证据包八件套 10/10 | ✅ |
| 5 | reproducibility 三 seed 10/10 | ✅ |
| 6 | biz_map 1528→1538+ps_override 1523→1533（备份 /tmp/r19-*） | ✅ |
| 7 | build 1550/25/10615 PASS | ✅ |
| 8 | validate+lint+合同测试 | ✅ validate rc=0、lint Links OK、396 passed+135 subtests |

## 过程修复
- shell heredoc 超长截断 2 卡尾部（EnterpriseBench/BWM）——python 补全+write 工具替代
- SimGym 卡 `sim uplift` 参数名空格语法错误+函数体内引用未同步——修复
- ArrivalBench assert 算术错误（0.097≠0.07）——修正
- 4 处引用路径错误（Creative-Gene/UGC/Platform-Policy/Tax）——find 实测修复
