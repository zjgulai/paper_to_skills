---
title: Sage 53 席三波能力补齐执行方案
doc_type: workflow
module: orgmap
topic: sage53-3wave-plan
status: stable
created: 2026-12-17
updated: 2026-12-18
owner: self
source: ai
---

# Sage 53 席三波能力补齐执行方案（R32 起）

## 1. 背景与依据

- 需求侧：Sage PRD Part D 的 3+50（53 席）行业标准专家规格册 + D-59 职责槽基线 + D-60 基线处置（含 MGT 9 个 P0 治理证据缺口）。
- 供给侧盘点：2026-12-17 两轮 workflow 审查（首轮 9 平面 19 agent + PLN-MGT 补审 2 agent），证据在 `drafts/analysis/sage-53-seats-capability-gap-paper2skill-selection-draft-20261217.md` 与 `tmp/scratch/sage-53-audit-result.json`、`tmp/scratch/sage-53-pln-mgt-audit-result.json`。
- 核验结论：12 covered / 41 partial / 0 gap；选题总量 **新卡 64（波1 33 / 波2 21 / 波3 10）+ 补强既有卡 15 项**。
- 衔接历史：本程序是 orgmap R1–R31 的延续。R30/R31 遗留优先级（AGT-010 零绑定、AGT-012/MGT-002/MGT-003 低卡数）已并入本方案票内。

## 2. 目标与完成定义

把 53 席中 41 个 partial 席位的核心断点补齐到「每条核心交付有卡片正文级支撑」：

1. R32–R34：波 1 全部 33 张 P0 卡落地（其中 R34 为 D-60 补证型，交付方法半件卡，卡内明示 fixture 前置未解除，不得写成治理闭环）。
2. R35–R36：波 2 全部 21 张扩面卡。
3. R37：波 3 全部 10 张储备卡。
4. R38：15 项补强（U-1～U-15，走原卡扩写 + fixture 样例，不新立卡）。
5. 每轮同步 `skill_biz_map.yaml` / `skill_ps_override.yaml` / `expert_seats` 绑定，使 playbook 席位视图可回查每张卡的席位归属。

**程序完成判定**：每轮满足 §5 全部门禁；席位覆盖率以 `skills_graph_analyzer.py` / `build_asset_inventory.py` 重建产物为准（不手填计数）。

## 3. 轮次打包（10 张/轮，house 口径）

| 轮次 | 内容 | 张数 | 说明 |
|---|---|---:|---|
| R32 | 波1 非补证型 P0 第一批（最卡主链）：W1-11/16/27/21/13/22/10/17/18/28 | 10 | 本轮立即执行 |
| R33 | 波1 非补证型 P0 第二批：W1-14/15/19/20/23/24/25/26/29/30/31/32 | 12 | R32 收口后 |
| R34 | 波1 D-60 补证型：W1-01/02/03/04/05/06/07/08/09/12/33 | 11 | 只交付方法半件；卡内标 `evidence_status: method_only_pending_fixture` |
| R35 | 波2：W2-01～W2-11 | 11 | |
| R36 | 波2：W2-12～W2-21 | 10 | |
| R37 | 波3：W3-01～W3-10 | 10 | |
| R38 | 补强批：U-1～U-15 | 15 项 | 原卡扩写 + 复跑，不新增文件 |

选题明细（标题/方法族/席位/域/业务理由）以盘点报告 §3–§6 表格为准，本方案不复制第二真源。

## 4. 单卡流水线（沿用 R29 勾稽口径）

1. 检索冻结：按 spec 的 arXiv 检索串选题（选题 skill / `build_candidate_queue.py`），去重 CLEAN，许可核查。
2. 下载 + pdftotext + 标题核对。
3. 关键数字提取（论文实测值，非模型记忆）。
4. 写卡（5 模块结构；frontmatter 含 `expert_seats`）。
5. 代码模板实跑（`PYTHONHASHSEED=1/7/42` 三跑复现）。
6. 引用路径 fd 前置实测（防凭记忆路径）。
7. 证据包七件套 + REPRO（papers/<slug>/ 目录）。
8. biz/ps 同步（新增裁决带 `role_fallback_agt`）。
9. build + validate + lint + 合同测试。
10. 汇报 + 落袋（taxonomy baseline 更新）。

## 5. 门禁与红线

- 轮前：`python3 -m paper2skills_common.doctor --json` 零失败（本轮实测已通过）。
- 轮后：`make build` / `validate_taxonomy_assets.py` / `make lint` / 合同测试 / `git diff --check` 全绿；AST/UTF-8 检查由 doctor 覆盖。
- 审核门：总分 ≥7/10 且代码维度 ≥7/10（paper-审核 skill）。
- 红线（ADR 记录）：
  1. D-60 补证型卡不声明闭环；fixture 与证据包不在萃取范围。
  2. 真人签署类交付（发票/申报/诉讼/审批签字）只做"该不该签、有无资格签、签了什么"的可审计判定。
  3. 覆盖/缺口判定必须引用卡片正文证据（`expert_seats` + 机制段），禁止按卡名判断。
  4. 无文献族的主题（五契约包等）不立论文选题，转模板/补强清单。
  5. 概念卡不占位：不得以卡片数量冒充 P0 缺口补证。
  6. 复现口径以 `verify_reproducibility.py` 为准：定盐只能 `PYTHONHASHSEED=n python3 -S -W error`（`-X hashseed=N` 与 `-X hash_seed=N` 都不被 CPython 3.12 识别，`-I` 又隐含 `-E` 屏蔽该环境变量）；卡内"三跑逐字节一致"应表述为"输出与哈希盐无关"。

## 6. 节奏与依赖

- R32 立即可开跑（doctor 已过、无在飞卡片冲突、标题与现有卡零碰撞——已实测 grep）。
- R34 依赖 Sage 侧 fixture 供给排期（外部前置）：卡可先落方法半件，闭环等待。
- R38 补强批可与 R35/R36 并行（触旧卡文件，不与新卡文件冲突；串行提交避免 diff 交叠）。
- 每轮约 10–12 卡，按 R29/R31 实测节奏推进；轮间以重建产物核对席位增量。
