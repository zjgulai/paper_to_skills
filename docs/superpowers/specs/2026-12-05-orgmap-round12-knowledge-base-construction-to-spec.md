---
title: Round 12 知识库构建与知识演化 Spec
doc_type: architecture
module: orgmap
topic: knowledge-base-construction-evolution
status: approved
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 12 Spec：知识库构建与知识演化萃取规范

- **对应方案**：`docs/strategy/2026-12-05-orgmap-round12-knowledge-base-construction-proposal.md`

## 卡片规范

- 10 张新卡均有完整 frontmatter：`title`, `doc_type`, `module`, `topic`, `status`, `created`, `updated`, `owner`, `source`, `roadmap_phase`, `expert_seats`。
- 正文使用二级标题 `## ①` 至 `## ⑤`，③ 标题必须为 `## ③ 代码模板`。
- ② 必须落到母婴出海具体场景，并写入成本、合规、风险三轨约束；④ 至少关联 2 张已有 Skill。
- ③ 只使用标准库和 deterministic fixture，不调用内建 `hash()`；跨 3 个 `PYTHONHASHSEED` 输出逐字节一致并打印 `[✓]`。

## 证据规范

- 每篇主文献保留 `paper.pdf`、`paper-text.txt`、`arxiv-meta.txt`、`notes.md`、`extract.md`、`claim-ledger.json`、`bundle-manifest.json`、`verification_report.md`。
- `claim-ledger.json` 使用 `paper2skills.claim-ledger.v1`；论文声明标 `PAPER_RESULT`，本地运行标 `LOCAL_REPRO`，业务 ROI 只标 `BUSINESS_ASSUMPTION`。
- `validate_evidence_ledger.py --target-state extracted` 必须 PASS。
- 卡片不得把论文 benchmark 数值写成母婴业务收益；业务数字必须显式标注为假设。

## 分类与站点规范

- `skill_biz_map.yaml` 逐卡补齐 `lane`、`role_node`、`role_fallback_agt`、`value_stream`、`deliverable`、`evidence_refs`。
- `skill_ps_override.yaml` 只写可核验的问题解决陈述，不编造收益百分比。
- `validate_taxonomy_assets.py` 必须 PASS；`make build` 后 `skill_pages=1480`。
