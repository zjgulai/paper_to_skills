---
title: 3+50 数字专家画布全景落地规格说明 (Round 6 to-spec)
date: 2026-12-01
status: design_approved
scope: 10 项数字专家专属 Skill + /experts/ 全景分类页规格
---

# 3+50 数字专家画布全景落地规格说明 (Round 6 to-spec)

## 1. 10 项新 Skill 契约矩阵

| # | Skill ID | Vault 域目录 | `biz_primary` / `value_stream` | `lane` | 归属数字专家 |
|---|---|---|---|---|---|
| 1 | `Skill-Strategic-Stop-And-Reallocation-Gate` | `21-合规决策/` | `CVS-03` | `cvs` | `MGT-001` (天時) |
| 2 | `Skill-Growth-Portfolio-Counterfactual-Rule-Sink` | `01-因果推断/` | `CVS-03` | `cvs` | `MGT-002` (地利) |
| 3 | `Skill-Governance-Boundary-Cadence-Audit` | `21-合规决策/` | `CVS-04` | `cvs` | `MGT-003` (人和) |
| 4 | `Skill-Connected-Baby-App-Privacy-Telemetry` | `16-智能体工程/` | `IO-06` | `bvs` | `AGT-012` (灵枢) |
| 5 | `Skill-Stage-Gate-RD-Evidence-Verification` | `21-合规决策/` | `CVS-01` | `cvs` | `AGT-013` (求证) |
| 6 | `Skill-Amazon-Catalog-Action-Portfolio-Review` | `06-增长模型/` | `CO-03` | `bvs` | `AGT-021` (北辰) |
| 7 | `Skill-Multilingual-Terminology-Context-Guard` | `07-NLP-VOC/` | `CO-02` | `bvs` | `AGT-028` (译境) |
| 8 | `Skill-Visual-Brief-Asset-Version-Control` | `20-AI视频生成/` | `AD-04` | `bvs` | `AGT-031` (绘影) |
| 9 | `Skill-Post-Fix-Experience-Retest-Verifier` | `02-A_B实验/` | `IO-02` | `bvs` | `AGT-038` (回声) |
| 10 | `Skill-Stage-Aware-Parenting-Education-Loop` | `11-AI人文/` | `AD-06` | `bvs` | `AGT-039` (同行) |

## 2. `/experts/` 3+50 全景分类页规格
- **数据源**：读取 `config/orgmap_experts_3plus50.json`（由 `orgmap_snapshot.json` 提取的 53 席位 `seat_id`、花名、岗位、使命与核心技能清单，已纳入仓库受控配置）+ `skill_biz_map.yaml` + Vault 卡片内显式 `AGT-XXX`/`MGT-XXX` 绑定。
- **输出路径**：`playbook/experts/index.html`（不破坏原有 `/business/`、`/roles/`、`/value-stream/` 与 `validate_taxonomy_assets.py`）。
- **页面内容**：按 `MGT` 管理层（3 席）与 `AGT` 专业数字专家（50 席）分组展示每位专家的使命、画布边界及已落地的 Skill 链接矩阵。
