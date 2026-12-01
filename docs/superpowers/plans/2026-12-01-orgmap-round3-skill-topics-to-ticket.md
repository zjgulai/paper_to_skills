---
title: 3+50 第三轮 10 项新 Skill 实施工单 (Round 3 to-ticket)
date: 2026-12-01
status: ready_for_execution
spec_ref: docs/superpowers/specs/2026-12-01-orgmap-round3-skill-topics-to-spec.md
proposal_ref: docs/strategy/2026-12-01-orgmap-round3-skill-gap-proposal.md
---

# 3+50 第三轮 10 项新 Skill 实施工单 (Round 3 to-ticket)

- **TKT-R3-01**：通过 arXiv API 检索 Batch E & Batch F 10 题论文并完成 `papers/` 去重核验。
- **TKT-R3-02**：萃取 Batch E（#1–#5）并跑通 `verify_reproducibility.py`。
- **TKT-R3-03**：萃取 Batch F（#6–#10）并跑通 `verify_reproducibility.py`。
- **TKT-R3-04**：同步 `skill_biz_map.yaml`（严格匹配目录派生 `role_node`）与 `skill_ps_override.yaml`。
- **TKT-R3-05**：`make build` → `build_taxonomy_baseline.py --force` → `validate_taxonomy_assets.py` (PASS) → 提交推送 `origin/main` → 同步部署 `81.68.192.59` 并验收 `https://skill.sagegogo.com/build-report.json`（目标 `1,390` 页）。
