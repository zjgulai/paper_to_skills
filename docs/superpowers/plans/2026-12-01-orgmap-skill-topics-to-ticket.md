---
title: 3+50 岗位查漏补缺 10 项新 Skill 实施工单 (to-ticket)
date: 2026-12-01
status: ready_for_execution
spec_ref: docs/superpowers/specs/2026-12-01-orgmap-skill-topics-to-spec.md
proposal_ref: docs/strategy/2026-12-01-orgmap-3plus50-skill-gap-proposal.md
---

# 3+50 岗位查漏补缺 10 项新 Skill 实施工单 (to-ticket)

按已批准的两批（Batch A 5 张 `bvs` + Batch B 5 张 `cvs`/客服/治理）推进执行。每张工单完成前不得跳过前置门禁。

---

## TKT-01：Batch A 选题检索与源头归档（#1–#5）
- **范围**：`Skill-Portfolio-Channel-Resource-Allocation` (`SP-02`)、`Skill-Strategic-OKR-Causal-Decomposition` (`SP-03`)、`Skill-Cross-Channel-Assortment-Localization` (`CO-01`)、`Skill-B2B-Tiered-Contract-Quote-Optimization` (`CO-08`)、`Skill-Three-Way-Invoice-Settlement-Matching` (`TP-03`/`TP-01`)。
- **执行动作**：
  1. 按 Track 1（#1, #2）与 Track 2（#3, #4, #5）检索候选论文/规范。
  2. 运行 `paper-选题` 查重检查与 10 分制评分，淘汰 `< 7` 分候选。
  3. 归档选定论文/参考源至 `paper2skills-vault/papers/` 或登记真实 DOI/URL。
- **验收标准（DoD）**：5 题均产出明确 `source:` 标识、评分记录与无重名确认。

## TKT-02：Batch A 卡片萃取（①–⑤）与 ③ 可复现审核
- **依赖**：`TKT-01`
- **执行动作**：
  1. 按 `MasterPrompt.md` 编写 5 张 Markdown Skill 卡至对应域目录（`23-运营财务/`、`01-因果推断/`、`06-增长模型/`、`17-价格优化/`）。
  2. 在每张卡 ② 与 ④ 显式写入对应 `AGT-001/024/025/040` 职责边界与 L4 人工审批红线。
  3. 为每张卡编写自包含、确定性 ③ Python 代码块（纯标准库 / 已装 `numpy`/`pandas`/`scikit-learn`），打印 `[✓]`。
- **验收标准（DoD）**：
  - 5 张卡全部通过 `python3 paper2skills-skills/playbook-generator/scripts/verify_reproducibility.py <card>`（3×`PYTHONHASHSEED` 一致 + `[✓]`）。
  - `card_integrity` 扫描全部为 `ok`。

## TKT-03：Batch A 业务轴同步与校验门禁
- **依赖**：`TKT-02`
- **执行动作**：
  1. 在 `skill_biz_map.yaml` 为 5 张卡追加裁决记录，`evidence_refs` 锚定卡片正文（不锚 `ps`）。
  2. 在 `skill_ps_override.yaml` 手写 5 条准确 `problem_solved` 描述（无虚假百分比）。
  3. 运行 `python3 paper2skills-skills/playbook-generator/scripts/validate_taxonomy_assets.py`。
- **验收标准（DoD）**：`validate_taxonomy_assets.py` 输出 **PASS**（0 FAIL）。

---

## TKT-04：Batch B 选题检索与源头归档（#6–#10）
- **范围**：`Skill-Chargeback-Dispute-Evidence-Scoring` (`OL-09`)、`Skill-Multi-Agent-Dependency-Freeze-Recovery` (`CVS-03`/`AGT-002`)、`Skill-Risk-Based-Internal-Audit-Sampling` (`CVS-05`/`AGT-005`)、`Skill-PreSales-Consultative-Fit-Guidance` (`SA-06`/`AGT-036/038`)、`Skill-Agent-Runtime-Guardrail-Least-Privilege` (`CVS-04/05`/`AGT-049/050`)。
- **执行动作**：按 Track 2（#6）与 Track 1（#7–#10）检索、查重、评分并归档真实来源。
- **验收标准（DoD）**：5 题均产出真实 `source:`、>=7 分评分记录且与现有卡不重复。

## TKT-05：Batch B 卡片萃取（①–⑤）与 ③ 可复现审核
- **依赖**：`TKT-04`
- **执行动作**：
  1. 编写 5 张卡片至 `19-风控反欺诈/`、`10-MAS/`、`21-合规决策/`、`05-推荐系统/`、`16-智能体工程/`。
  2. 显式写入 `AGT-040`、`AGT-002`、`AGT-005`、`AGT-036/038`、`AGT-049/050` 边界与 L4 人工/医疗/安全门控红线。
  3. 跑通 `verify_reproducibility.py`。
- **验收标准（DoD）**：5 张卡 3×`PYTHONHASHSEED` 输出一致、`[✓]` 命中且 `card_integrity` 为 `ok`。

## TKT-06：Batch B 业务轴同步与 `CO-10`/`TP-07` 辅卡收拢检查
- **依赖**：`TKT-05`
- **执行动作**：
  1. 追加 Batch B 5 条 `skill_biz_map.yaml` 与 `skill_ps_override.yaml` 记录。
  2. 顺带复核 `CO-10`（辅 38）与 `TP-07`（辅 15）中可升级为主归属的现有卡，形成收拢清单（不盲目新建重复卡）。
  3. 运行 `validate_taxonomy_assets.py`。
- **验收标准（DoD）**：`validate_taxonomy_assets.py` 输出 **PASS**。

---

## TKT-07：全站重建、基线刷新与生产上线验收
- **依赖**：`TKT-03`, `TKT-06`
- **执行动作**：
  1. 运行 `make build` 重建 `playbook/`。
  2. 运行 `build_taxonomy_baseline.py` 生成最新日期基线快照。
  3. 提交并推送 GitHub，部署至 `81.68.192.59` 容器并验收 `https://skill.sagegogo.com` 新页面与图谱边数。
- **验收标准（DoD）**：
  - `playbook/build-report.json` 展示 `skill_pages` 由 1,360 增至 **1,370**，零新零度孤岛。
  - `https://skill.sagegogo.com` 线上抽检 10 张新卡页面均返回 `200 OK` 且代码块完整渲染。
