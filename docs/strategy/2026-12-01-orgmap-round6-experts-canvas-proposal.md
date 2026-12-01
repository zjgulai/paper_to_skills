---
title: sanbao-identity-boundaries 画布 3+50 数字专家全景分类与 Round 6 查漏补缺方案
date: 2026-12-01
status: approved
scope: MGT-001..003 + 7 零覆盖 AGT 专家落地 + /experts/ 3+50 全景分类页
evidence_sources:
  - https://native.sagegogo.com/deliverables/canvas/sanbao-identity-boundaries.html
  - artifacts/taxonomy-baseline-2026-12-01.json
---

# sanbao-identity-boundaries 画布 3+50 数字专家全景分类与 Round 6 方案

## 1. 画布结构与 3+50 盲区
- 画布将企业经营拆解为 **三条跨域主链**（新品经营 / 持续经营 / 新市场经营）与 **共同治理与能力**（`C-010` 经营治理、`C-011` 共同能力、`C-050` 经验候选、`C-051` 经营知识、`C-053` 共用制作支持）。
- 以 `3+50` 每位数字专家作为分类维度统计，`MGT-001..003` 与 9 位 `AGT`（`AGT-010/011/012/013/021/028/031/038/039`）尚无专属主归属/兜底 Skill 卡。

## 2. Round 6 的 10 个数字专家专属选题（`1,410 → 1,420`）
1. `MGT-001` 天時（`C-010`）：`Skill-Strategic-Stop-And-Reallocation-Gate`
2. `MGT-002` 地利（`C-010`）：`Skill-Growth-Portfolio-Counterfactual-Rule-Sink`
3. `MGT-003` 人和（`C-010/011`）：`Skill-Governance-Boundary-Cadence-Audit`
4. `AGT-012` 灵枢（软件生态）：`Skill-Connected-Baby-App-Privacy-Telemetry`
5. `AGT-013` 求证（研发阶段验收）：`Skill-Stage-Gate-RD-Evidence-Verification`
6. `AGT-021` 北辰（Amazon 经营）：`Skill-Amazon-Catalog-Action-Portfolio-Review`
7. `AGT-028` 译境（本地化）：`Skill-Multilingual-Terminology-Context-Guard`
8. `AGT-031` 绘影（`C-053` 制作支持）：`Skill-Visual-Brief-Asset-Version-Control`
9. `AGT-038` 回声（`C-050` 经验闭环）：`Skill-Post-Fix-Experience-Retest-Verifier`
10. `AGT-039` 同行（用户教育）：`Skill-Stage-Aware-Parenting-Education-Loop`

## 3. 全景落地机制：`/experts/` 3+50 数字专家分类视图
- 在 `build_playbook.py` 中新增 `/experts/` 静态页面，以 `MGT-001..003` + `AGT-001..050` 共 53 位数字专家为一级分类，直接聚合每位专家关联的 Skill 卡片（含 `lead_agt`、`contrib_agt`、`role_fallback_agt` 及卡片显式声明席位），实现画布业务全景图在工作台站点的一站式可浏览落地。

## 4. 关联文档
- 规格说明：`docs/superpowers/specs/2026-12-01-orgmap-round6-experts-canvas-to-spec.md`
- 实施工单：`docs/superpowers/plans/2026-12-01-orgmap-round6-experts-canvas-to-ticket.md`
- 架构决策记录：`docs/adr/ADR-2026-12-01-round6-3plus50-experts-panorama.md`
