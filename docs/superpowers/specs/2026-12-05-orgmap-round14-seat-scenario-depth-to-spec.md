---
title: Round 14 席位业务场景纵深萃取 Spec
doc_type: workflow
module: orgmap
topic: seat-scenario-depth-extraction
status: review
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 14 Spec：席位业务场景纵深萃取

## 输入

- 方案：docs/strategy/2026-12-05-orgmap-round14-seat-scenario-depth-proposal.md
- Career_map 3+50 名册与 seat-node-crosswalk（外部参照，zjgulai/Career_map）
- 覆盖实测：AGT-009 产品定义仅 4 卡、AGT-014 OEM 25、AGT-036 售前 30、AGT-027 账号健康 62；fallback 归属均为 0

## 规格

1. 10 张五段式 Skill 卡，全部进入既有域目录；frontmatter 含 expert_seats 块列表。
2. 每卡必须有真实 2026 论文证据（PDF+全文+元数据落地 papers/<域>/<arxiv>/）；无证据不立项——AGT-042 税务、AGT-007 竞争情报因证据不足递延，不硬凑。
3. 卡内容做 L2 纵深：编码席位端到端专业判断闭环，带 L4 红线；关键实验数字写入 ① 正文而非仅 blockquote（CARD-ANCHORS 口径）。
4. ③ 代码模板：标准库、确定性、无内建 hash()，末行打印 [✓]；verify_reproducibility.py 三种 PYTHONHASHSEED 逐字节一致。
5. 证据包四件套（notes/extract/claim-ledger/bundle-manifest）+ verification_report；ledger 三 claim（paper-problem/paper-method/local-repro）。
6. 映射：role_node C-026（评估验收类）、lane cvs、value_stream CVS-02；evidence_refs 必须逐字摘自卡片正文（HR4）。
7. ps_override 句式「<角色>面临「<问题>」——<方案>」，不编造收益百分比。

## 验收

- verify_reproducibility 10/10；ledger 结构校验 10/10
- make build 1500 Skills；validate_taxonomy_assets PASS；make lint PASS（Links OK）
- 合同测试三目录全量通过；/experts/ 53/53
- ticket 勾稽 8/8；不 commit/push/deploy
