---
title: 3+50 第四轮 10 项新 Skill 实施工单 (Round 4 to-ticket)
date: 2026-12-01
status: ready_for_execution
spec_ref: docs/superpowers/specs/2026-12-01-orgmap-round4-skill-topics-to-spec.md
proposal_ref: docs/strategy/2026-12-01-orgmap-round4-skill-gap-proposal.md
---

# 3+50 第四轮 10 项新 Skill 实施工单 (Round 4 to-ticket)

- **TKT-R4-01**：通过 arXiv API 检索 Batch G & Batch H 10 题论文并完成去重核验。
- **TKT-R4-02**：萃取 Batch G（#1–#5 `P1` 脱薄）并跑通 `verify_reproducibility.py`。
- **TKT-R4-03**：萃取 Batch H（#6–#10 供应链/履约/财税）并跑通 `verify_reproducibility.py`。
- **TKT-R4-04**：同步 `skill_biz_map.yaml`（严格匹配目录派生 `role_node`）与 `skill_ps_override.yaml`。
- **TKT-R4-05**：`make build` → `build_taxonomy_baseline.py --force` → `validate_taxonomy_assets.py` (PASS) → 提交推送 `origin/main` → 同步部署 `81.68.192.59` 并验收 `https://skill.sagegogo.com/build-report.json`（达成 **1,400** 页）。
