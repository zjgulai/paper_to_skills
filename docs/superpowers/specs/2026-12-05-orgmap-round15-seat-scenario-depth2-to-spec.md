---
title: Round 15 席位业务场景纵深萃取 II Spec
doc_type: architecture
module: orgmap
topic: seat-scenario-depth2-spec
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 15 Spec：席位业务场景纵深萃取 II（薄席清零）

## 目标

Skill 卡片 1500 -> 1510；skill_biz_map 1488 -> 1498；覆盖 8 个薄席（AGT-018/008/025/037/003/042/007 + 跨席 AGT-009/027），清偿 Round 14 递延账 3 席（AGT-025/042/007）。

## 范围

- 10 张五段式 Skill 卡，按 Round 14 模板：frontmatter（含 expert_seats YAML 块）+ blockquote（论文/arXiv/桥梁/机制/席位/反直觉来源/业务桥）+ ①算法原理 ②母婴出海应用案例 ③代码模板 ④技能关联 ⑤商业价值评估。
- 证据包 10 套：papers/<域>/<arxiv-id>/{paper.pdf, paper-text.txt, arxiv-meta.txt, notes.md, extract.md, claim-ledger.json, bundle-manifest.json, verification_report.md}。
- 映射：biz_map +10（lane cvs / role_node C-026 / label_source llm / confidence 0.9），ps_override +10。
- 治理文档：proposal/spec/ticket/ADR 四份。

## 非目标

- 不 commit、不 push、不 deploy、不做线上核验。
- 不创建独立 paper2skills-code 包；代码内嵌卡片 ③（沿用 Round 11 起口径）。
- 不覆盖 AGT-010/011/012 物理工程席（无合格 agent 论文证据，诚实放弃）。

## 验收标准

| 门禁 | 标准 |
|---|---|
| 卡片结构 | 五模块齐全；③ python 标准库可运行、输出 [✓]、无 hash() 内置函数、确定性 |
| reproducibility | verify_reproducibility.py 10/10，PYTHONHASHSEED=1/7/42 逐字节一致 |
| claim ledger | schema v1 结构校验 10/10 PASS |
| 映射完整性 | evidence_refs 为卡片正文逐字子串（HR4）；关键实验数字写入 ① 正文（CARD-ANCHORS） |
| 构建 | make build 1510 Skills / 25 Domains；validate_taxonomy_assets PASS；make lint PASS Links OK |
| 合同测试 | mas+services+generator 三目录全量通过 |

## 风险与缓解

- .DS_Store 竞态导致 rmtree(playbook) 失败：构建前预清理。
- 卡片数字误引：所有关键数字先在 paper-text.txt grep 核验出现，再写入卡片。
- 跨域引用路径错误：写完即核对目标卡实际域路径。
