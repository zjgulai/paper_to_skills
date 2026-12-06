---
title: ADR Round 23 运营场景细分 III
doc_type: architecture
module: paper2skills
topic: round23-ops-scenario3-adr
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# ADR: Round 23 运营场景细分 III

## 决策

1. **选题期查重连续第四轮拦截**：2602.12941 JARVIS 已是 22-数据采集工程 Fake-Review-Detection 卡源论文——选题期 grep 源 arXiv 号而非卡名，替换为 2607.28330 诚信机制设计（与 R21 Toolflation 构成操纵-天敌配对）。
2. **2601.20048 证据包域迁移**：下载脚本按内容 auto-classify 到 09-DataAgent-LLM，但卡落 14-用户分析——迁移证据包保持卡域=证据域一致口径。
3. **arXiv 检索用单词查询**：多词 AND 构造返回量子物理等噪声——单词查询（退货/促销/转化）命中率显著更高，记入检索 SOP。
4. **下载用 curl 并行而非 python 串行**：python urllib 脚本卡死无输出，curl 并行+xargs 稳定——网络批量操作首选 curl。
5. **运营细分三连轮主题延续**：R21（搜索/GEO/目录/定价/售后/补货/仿真）→R22（仓内/库存/清仓/直播/销售/工具韧性）→R23（退货凭证/诚信/因果定价/搭配/证据冲突/计划分工/合成店铺/持续训练/工具规模/卖家洞察）——运营动作层证据链密度已覆盖「进销存退+人机协同+工具治理」三环。

## 风险

- 工作区叠加 R20+R21+R22+R23 四批未提交变更，越积越多——建议用户尽快授权 commit/push/deploy。
