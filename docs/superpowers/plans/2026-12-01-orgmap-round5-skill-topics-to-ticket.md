---
title: 3+50 第五轮 10 项新 Skill 实施工单 (Round 5 to-ticket)
date: 2026-12-01
status: ready_for_execution
spec_ref: docs/superpowers/specs/2026-12-01-orgmap-round5-skill-topics-to-spec.md
proposal_ref: docs/strategy/2026-12-01-orgmap-round5-skill-gap-proposal.md
---

# 3+50 第五轮 10 项新 Skill 实施工单 (Round 5 to-ticket)

- **TKT-R5-01**：通过 `search_web` 检索 Batch I & Batch J 10 题文献来源。
- **TKT-R5-02**：萃取 Batch I（#1–#5）并跑通 `verify_reproducibility.py`。
- **TKT-R5-03**：萃取 Batch J（#6–#10）并跑通 `verify_reproducibility.py`。
- **TKT-R5-04**：同步 `skill_biz_map.yaml` 与 `skill_ps_override.yaml`。
- **TKT-R5-05**：`make build` → `build_taxonomy_baseline.py --force` → `validate_taxonomy_assets.py` (PASS) → 提交推送 `origin/main` → 同步部署 `81.68.192.59` 并验收 `https://skill.sagegogo.com/build-report.json`（达成 **1,410** 页）。
