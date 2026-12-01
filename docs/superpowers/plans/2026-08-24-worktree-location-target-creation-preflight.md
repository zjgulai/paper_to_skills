# Worktree Location and Target Creation Final Preflight Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不创建 branch/worktree/ref 的前提下，重新验证 isolated Git target 的容量、canonical Git、目标路径与引用碰撞条件，形成可直接裁决的工作树位置建议、执行 TODO 和脱敏回执。

**Architecture:** 以上一轮容量修复回执、B1/B2 delta 决策与 isolated target readiness 为冻结输入，使用同一组只读探针验证功能树、canonical、容量、父目录、目标路径、branch/ref 和来源绑定。候选与 determinism-verify 两份证据必须字节一致；只有全部技术 guard 通过时才推荐 repository-external sibling。位置 owner decision 与 target creation authorization 分开记录，缺一即 fail closed。

**Tech Stack:** Python 3 标准库、Apple Git `2.50.1`、`df`/`du`、Markdown/JSON/CSV；不安装依赖、不访问网络。

**Specs:**
- `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`
- `docs/superpowers/plans/2026-08-23-isolated-git-target-readiness.md`
- `docs/superpowers/plans/2026-08-24-primary-npm-cache-capacity-remediation.md`
- `artifacts/p0-8e-primary-npm-cache-capacity-remediation-2026-08-24/receipt.md`

## Global Constraints

- 本批只执行 L2 local read-only preflight 与仓库内治理文档/证据写入；不得把当前通用“继续执行”解释为 worktree location owner decision 或 target creation authorization。
- 不执行 `git worktree add`、`git branch`、`git update-ref`、forward-port、commit、push、PR、build、deploy、生产访问、数据库修改或 secrets 读取。
- Canonical 必须保持 `main`、HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`、tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`、clean、单一 worktree。
- Proposed branch 固定为 `codex/p0-8e-b1-forward-port-91ac6c77`；proposed target basename 固定为 `paper_to_skills-p0-8e-b1-forward-port-91ac6c77`。
- Capacity guard 固定为 `9320754996` bytes；连续 5 个 free-space 样本必须全部不低于 guard。
- 任一 canonical、capacity、parent、target、ref、source binding 或 evidence determinism 检查失败，推荐状态即为 NO-GO；不得通过改路径或放宽 guard 猜测修复。
- Evidence grade 最高为 L2 local read-only；仓库内证据写入不等于 Git target side effect，更不等于 production evidence。

## 事实、推断与未验证项

### 已确认事实

- 上一轮已用实际 postcheck 证明 5 个容量样本全部达到 guard，最小 free `10700648448` bytes、最小 margin `1379893452` bytes。
- 当前功能树不是 Git repository；canonical 当前为 clean `main`，HEAD/tree exact，`git worktree list` 仅一个条目。
- 上一轮 proposed local/remote ref 与 target path 均不存在；B1/B2/B3 tracked subset 为 `58/73/70`，delta `4/0/0`。
- 13 个 P2S generated-output cleanup candidates 尚未获删除授权，但容量通过后不再是 target creation 的前置条件。
- 本轮两组 fresh capacity samples 均为 `0/5`；最低值从 `6627848192` 继续降至 `4536696832` bytes，最新 shortfall `4784058164` bytes。
- `.npm/_cacache` allocated bytes 仍为 `0`；canonical/path/ref/source bindings 两轮均保持 exact。

### 合理推断

- repository-external sibling 比 canonical 直接切 branch 或功能树内嵌 `.worktrees` 更符合隔离、可回滚和不修改 canonical 的约束。
- 如果本轮技术 guard 全部通过，剩余阻塞应只剩工作树位置 owner decision 与 target creation authorization，而不是容量或 Git provenance。

### 未验证项

- 至少 `6163951616` byte postcheck-to-latest free-space 回退的具体来源。
- 是否存在新的 volume writer、APFS allocation 变化或重生成的 bounded cache/temp output。
- 用户是否同意 external sibling 位置，以及是否授权执行唯一的 `git worktree add -b ...` side effect。

## 单一假设与稳定复现

**假设：** 容量修复后，isolated target establishment 的技术前置条件仍全部满足，唯一剩余 blocker 是明确的位置 owner decision 与 target creation authorization。

**预测：** 功能树仍为 non-Git；canonical exact/clean/one-worktree；local/remote proposed ref 和 target path 均不存在；parent 安全可写；5 个容量样本全部通过；B1/B2/B3 与冻结绑定一致；authorization 字段保持 false，Git side effect 为 0。

**相同复现步骤：** 每轮依次检查 functional Git 状态、canonical branch/HEAD/tree/status/worktree count、proposed local/remote refs、target/parent/symlink/device、5 个 free-space 样本、B1/B2/B3 tracked manifest 与冻结 evidence hashes。候选与 verify 使用相同输入、相同排序和相同序列化方式。

**结果分类：** 全部技术 guard 通过、授权仍缺失且 Git side effect 为 0，分类为“改善：已隔离剩余 blocker”；技术 guard 漂移为“无变化：仍 NO-GO”；任何未授权 target/ref 创建为“变差”。本批不允许第二个实现假设或任何 Git 修改轮次。

**实际结果：** 技术 guard 中 capacity 连续两轮失败且继续下降，假设被证伪，分类为 `worse_stop_loss_after_two_readonly_reproductions`。两轮容量/Git 修改均为 `0`；不执行第三次 probe/修改。

## 执行清单

### Task 1: 冻结权限边界与 baseline

**Files:**
- Read only: canonical Git checkout、功能树、既有 receipts/plans
- Create: this plan

- [x] **Step 1:** 记录当前用户指令的窄解释，明确 target creation authorization 为 false。
- [x] **Step 2:** 定义同一复现步骤、单一根因假设、预测与结果分类。
- [x] **Step 3:** 复核功能树 non-Git、canonical exact/clean/one-worktree，确认本批证据路径此前不存在。

### Task 2: 运行只读新鲜度探针

**Files:**
- Read only: `/Users/pray/project/Github/repos/paper_to_skills`
- Read only: proposed parent/target metadata、filesystem capacity、B1/B2/B3 source subset

- [x] **Step 1:** 采集 canonical、worktree、ref、parent、target、symlink/device guards。
- [x] **Step 2:** 采集连续 5 个 capacity samples，全部与固定 guard 比较。
- [x] **Step 3:** 重算 B1/B2/B3 tracked manifest、delta/count/SHA 与冻结 source evidence hashes。

Evidence: canonical exact/clean/one-worktree，target/ref absent，external parent guards pass；Round 1 capacity `0/5`、minimum `6627848192`；B1/B2/B3 `58/73/70`、delta `4/0/0`、tracked SHA exact。

### Task 3: 生成方案、TODO 与候选证据

**Files:**
- Create: `artifacts/p0-8e-worktree-location-target-creation-preflight-2026-08-24/candidate/worktree-location-target-creation-preflight.json`
- Create: `artifacts/p0-8e-worktree-location-target-creation-preflight-2026-08-24/candidate/worktree-location-target-creation-todo.csv`
- Create: `artifacts/p0-8e-worktree-location-target-creation-preflight-2026-08-24/candidate/worktree-location-target-creation-summary.md`

- [x] **Step 1:** 把事实、推断、未验证项、技术 verdict 与 authorization verdict 分字段记录。
- [x] **Step 2:** 比较 external sibling、canonical direct、project-local `.worktrees` 三个选项并给出可维护性理由。
- [x] **Step 3:** 输出 target creation、B1 forward-port、验证、B2/B3 reconciliation 的后续独立 TODO；本批仅将 preflight 项标为完成。

Evidence: external sibling 为条件性推荐；TODO `7/7`，仅 preflight completed，capacity inventory 等待 stop-loss owner confirmation，所有 mutation_allowed 为 false。

### Task 4: 确定性复验与治理同步

**Files:**
- Create: `artifacts/p0-8e-worktree-location-target-creation-preflight-2026-08-24/determinism-verify/*`
- Update: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`

- [x] **Step 1:** 用相同输入生成 verify artifacts，逐文件 SHA-256 必须与 candidate 一致。
- [x] **Step 2:** 复跑 canonical/capacity/ref/target guards，确认 Git side effect 为 0。
- [x] **Step 3:** 在剩余风险总记录追加本 gate 的事实、边界、结果与唯一下一授权门禁。

Evidence: candidate/verify `3/3` byte-identical；Round 2 capacity 仍 `0/5`、minimum `4536696832`，较 Round 1 再回退 `2091151360`；canonical/ref/target/source exact，Git side effect `0`。两轮止损后未运行第三次探针。

### Task 5: 回执与收尾自审

**Files:**
- Create: `artifacts/p0-8e-worktree-location-target-creation-preflight-2026-08-24/receipt.md`
- Update: this plan

- [x] **Step 1:** 校验 JSON/CSV/Markdown contract、candidate/verify determinism、文档链接和敏感信息边界。
- [x] **Step 2:** Review 本批 diff，确认没有 branch/worktree/ref/forward-port/build/deploy/production side effect。
- [x] **Step 3:** 记录最终状态与下一步最小授权文本；停在 target creation 前。

Evidence: JSON/CSV contract pass；SHA-256 分别为 `5ab7cf541d5306be3909ccebf3739b861897e994d182130a68fc07a45160ccc5` / `4e2bc3d55e23b47e7c10b98e5619ac5f2030931062090490b6d93e6438bb128f` / `edd90cae8e3e7be2cbe8a48622ccbab31522cb08576942e7244d172ad9794f67`；forbidden secret patterns `0`；Markdown unittest `1` pass。系统 Python pytest 缺失，未安装依赖；回执已记录该失败和替代验证。

## 本门禁明确不做

- 不代替 owner 选择 external sibling，不把推荐当成已批准决策。
- 不创建或删除任何 Git branch/worktree/ref，不复制 B1/B2 delta 文件。
- 不清理 npm cache、P2S temp roots、用户项目、secondary caches 或其他可重建缓存。
- 不安装依赖、不联网、不读取 `.env`/SSH/private key，不访问生产、不修改数据库。
- 不把 L2 preflight、local docs 或理论命令当成 L4 side effect 或生产完成证据。
