---
title: Round 16 广告投放·归因纵深萃取 Spec
doc_type: architecture
module: superpowers
topic: orgmap-round16-spec
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---
# Round 16 Spec：广告投放·归因纵深 + 备选池薄席清偿

## 目标
1500 → 1510 卡；AGT-032 广告投放席显式绑定破零（+5），AGT-035/031/033/034/043/042/024/021 纵深补强。

## 范围
10 卡五段式（①原理织入关键数字 ②母婴出海应用案例 ③可实跑 python 模板 ④技能关联 ⑤商业价值），frontmatter 含 expert_seats；证据包八件套于 `papers/<域>/<arxiv-id>/`；biz_map/ps_override 各 10 条（evidence_refs 逐字锚定）。

## 门禁
reproducibility 10/10（三种 PYTHONHASHSEED 逐字节一致）；claim ledger 10/10；make build；validate_taxonomy_assets PASS 且 CARD-ANCHORS 零新增；make lint Links OK；合同测试 396+ 全绿。

## 关键设计决策
1. 广告五卡成链：投放执行（AdCoEvo）→投放评估（AD-Bench）→归因校准（食人修正）→归因方法论红线（fit-misleads）→创意优化（AgenticGen），覆盖 AGT-032 端到端判断闭环。
2. AdPilot 因无 arXiv 全文（ACM 付费墙）按证据规范弃用，以 AdCoEvo+AD-Bench 双卡替代其生态位。
3. 食人修正与 MMM 选型构成「归因校准链」：前者修数据、后者修方法论，相互引用成对。
4. 薄席 5 卡清一色 2026 实证：CRM 用 11 个月纵向 RCT 的策展-自治两期设计；法务/税务按实证分数分级授权（38.4 分/Bloom 剖面塌陷→草稿级+人工终审）。
