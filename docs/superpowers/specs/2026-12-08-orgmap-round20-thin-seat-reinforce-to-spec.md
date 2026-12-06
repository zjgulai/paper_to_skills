---
title: Round 20 spec——五单薄席加固清零（AGT-007/019/024/034/047）
doc_type: architecture
module: paper-to-skills
topic: orgmap-round20-thin-seat-reinforce-spec
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# Round 20 Spec：五单薄席加固清零

## 输入

- 方案：docs/strategy/2026-12-08-orgmap-round20-thin-seat-reinforce-proposal.md
- 基线：1550 卡 / 50 席显式绑定无零席 / 5 席仅 1 卡

## 输出契约

| 项 | 契约 |
|---|---|
| Skill 卡 | 10 张五段式卡，expert_seats frontmatter 显式绑定，python 代码 assert 全过 |
| 证据包 | 八件套 ×10（pdf/paper-text/arxiv-meta/extract/notes/claim-ledger/verification_report/bundle-manifest） |
| reproducibility | 三 PYTHONHASHSEED 跨进程输出一致 10/10 |
| skill_biz_map | +10 条，evidence_refs 卡片正文逐字切片（程序核验），role_node ∈ 20 确认节点 |
| skill_ps_override | +10 条，「昵称面临痛点——方案」格式 |
| 构建 | 1560 Skills / 25 Domains，validate rc=0，lint Links OK，合同测试全绿 |

## 席位→卡映射

| 席位 | 双卡 | 链逻辑 |
|---|---|---|
| AGT-007 望野 | MarketingSynth（测量）+ OranSim（执行） | 先证明受众能信，再用仿真做决策 |
| AGT-019 通途 | SupplyChainEW（执行）+ MANGOArena（评估） | 中断预警机制 + agent 上岗评测纪律 |
| AGT-024 拓域 | StoreBench（评估）+ MAS4BE（执行） | 经营准入门 + B2B 生态沙盘 |
| AGT-034 续缘 | CRMAgent（执行）+ MessagingRetention（测量） | 生成产线 + 效应闸门，伤害指标一票否决 |
| AGT-047 接桥 | AT-AT（执行）+ BRIA（架构） | 选对工具 + 磨利工具，审计日志闭环 |

## 关键纠偏决策

1. 2604.08621 查重命中（即 AGT-034 现有卡源论文）→ 替换 2512.17462
2. 关务/HS-code 三轮检索零命中 → AGT-019 改走「运输中断不确定性」主线，关务空缺记 ADR
3. role_node 语义映射：C-018 需求洞察（MarketingSynth）、C-027 上市策划（OranSim）、C-029 供给交付（物流双卡）、C-038 经营实验（StoreBench/MessagingRetention）、C-021 商业论证（MAS4BE）、C-033 内容策划（CRMAgent）、C-051 知识维护（AGT-047 双卡）
