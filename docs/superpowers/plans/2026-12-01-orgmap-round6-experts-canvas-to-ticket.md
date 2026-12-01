---
title: 3+50 数字专家画布全景落地工单 (Round 6 to-ticket)
date: 2026-12-01
status: ready_for_execution
spec_ref: docs/superpowers/specs/2026-12-01-orgmap-round6-experts-canvas-to-spec.md
proposal_ref: docs/strategy/2026-12-01-orgmap-round6-experts-canvas-proposal.md
---

# 3+50 数字专家画布全景落地工单 (Round 6 to-ticket)

- **TKT-R6-01**：通过 `search_web` 检索 10 位零覆盖数字专家对应课题论文来源。
- **TKT-R6-02**：萃取并验证 10 张专家专属 Skill 卡（`verify_reproducibility.py` 10/10 通过）。
- **TKT-R6-03**：固化 `orgmap_experts_3plus50.json` 53 席位元数据并在 `build_playbook.py` 新增 `/experts/index.html` 全景分类页（顶部导航可达）。
- **TKT-R6-04**：同步 `skill_biz_map.yaml` 与 `skill_ps_override.yaml` 并跑通 `validate_taxonomy_assets.py` (PASS)。
- **TKT-R6-05**：`make build` → `build_taxonomy_baseline.py --force` → 提交推送 `origin/main` → 部署 `81.68.192.59` 并验收 `https://skill.sagegogo.com/experts/` 与 `build-report.json`（`1,420` 页）。
