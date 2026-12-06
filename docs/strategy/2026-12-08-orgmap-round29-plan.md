---
title: Round 29 执行计划与勾稽
doc_type: workflow
module: orgmap
topic: round29-plan
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# Round 29 执行计划

## 流水线
1. [x] 检索冻结 10 篇（去重 CLEAN）
2. [x] 下载+pdftotext 转换+标题核对（10/10 正确）
3. [x] 关键数字提取
4. [x] 写卡 10/10
5. [x] 代码实跑 10/10（一次通过）
6. [x] 引用零缺失（修 4 处后清零）
7. [x] curl 并行元数据 10/10
8. [x] 证据包七件套+REPRO 10/10
9. [x] biz/ps 同步（1638/1633、回读 10/10）
10. [ ] build + validate + lint + 合同测试
11. [ ] 汇报+落袋

## 勾稽基准
- 构建前：1630 Skills / 25 Domains / 10621 Edges
- 预期：1640/25/10621+（042 +4、043 +3、004 +3）
- biz 1628→1638、ps 1623→1633
