---
title: 3+50 第二轮 10 项新 Skill 实施工单 (Round 2 to-ticket)
date: 2026-12-01
status: ready_for_execution
spec_ref: docs/superpowers/specs/2026-12-01-orgmap-round2-skill-topics-to-spec.md
proposal_ref: docs/strategy/2026-12-01-orgmap-round2-skill-gap-proposal.md
---

# 3+50 第二轮 10 项新 Skill 实施工单 (Round 2 to-ticket)

## TKT-R2-01：Round 2 论文检索与去重（10 题）
- **动作**：通过 arXiv API 检索 10 题候选论文并核对 `paper2skills-vault/papers/` 去重，记录真实 `source: arxiv:<id>`。
- **DoD**：10 题均有真实可核验来源且无重复。

## TKT-R2-02：Batch C 卡片萃取与可复现验证（#1–#5）
- **动作**：编写 `CO-10` (×2)、`TP-07` (×2)、`TP-02` (×1) 共 5 张卡片，跑通 `verify_reproducibility.py`。
- **DoD**：5/5 通过 3×`PYTHONHASHSEED` 逐字节一致与 `[✓]`。

## TKT-R2-03：Batch D 卡片萃取与可复现验证（#6–#10）
- **动作**：编写 `OL-05`、`SA-07`、`AD-01`、`SP-04`、`CVS-02` 共 5 张卡片，跑通 `verify_reproducibility.py`。
- **DoD**：5/5 通过 3×`PYTHONHASHSEED` 逐字节一致与 `[✓]`。

## TKT-R2-04：`CO-10`/`TP-07` 辅卡收拢与业务轴同步
- **动作**：从 `CO-10` 辅卡与 `TP-07` 辅卡中各收拢 1–2 张高匹配卡升级为主归属（确保原主节点不降薄），并写入 10 张新卡的 `skill_biz_map.yaml` 与 `skill_ps_override.yaml`。
- **DoD**：`validate_taxonomy_assets.py` 准备就绪，`evidence_refs` 全部锚回卡片正文。

## TKT-R2-05：全站重建、门禁验收与线上部署（`skill.sagegogo.com`）
- **动作**：`make build` → `build_taxonomy_baseline.py --force` → `validate_taxonomy_assets.py` (PASS) → 提交并推送 `origin/main` → 同步 `81.68.192.59` 并验收 `https://skill.sagegogo.com/build-report.json`。
- **DoD**：`skill_pages = 1380`，`nodes_empty` 仅剩 HR-5 域外节点（`IO-05`, `OL-07`），线上接口返回 `200 OK`。
