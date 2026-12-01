# Isolated Git Target Readiness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不创建 branch/worktree、不复制源码的前提下，为固定 canonical HEAD 评估一个可回滚 isolated Git target，并对磁盘、路径、ref、ignore 与授权条件 fail closed。

**Architecture:** 以上一门禁的四路径 owner-decision 工件为不可变输入，对 canonical checkout 执行只读 Git 探针，并用 canonical 工作树实际大小推导磁盘门槛。输出只包含聚合指标、hash、布尔检查和未来命令计划；所有 source/Git/remote/production mutation 保持 false。为避免重新打开 B1/B2 delta，本门禁只修改 B4/B5 文档与工件。

**Tech Stack:** Apple Git `2.50.1`、Python 3 标准库、Markdown/JSON/CSV；不安装依赖。

**Spec:** `artifacts/p0-8e-b1-b2-delta-provenance-decisions-2026-08-23/receipt.md`

## Global Constraints

- 当前授权仅为 `isolated Git target planning/readiness`；target creation、branch/worktree mutation、source copy、forward-port、dependency install、build/deploy、production access 全部为 false。
- canonical base 必须保持 HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`、tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`、clean status。
- 不修改刚裁决的四个 B1/B2 文件；不修改 `.gitignore`、`.git/info/exclude` 或任何 Git ref。
- 不读取或输出 remote URL、credentials、environment secrets 或源码内容。
- 同一 readiness 问题连续两轮无改善时停止第三次修改；本门禁的正常 NO-GO 是证据结果，不通过创建 target 来试错。

---

## 事实、推断与未验证项

### 已确认事实

- 功能树 `/Users/pray/project/paper_to_skills` 没有 `.git`。
- canonical checkout `/Users/pray/project/Github/repos/paper_to_skills` 是普通非 submodule checkout，位于 `main`，clean，upstream 为 `origin/main`，固定 HEAD/tree 与上一门禁一致。
- 当前只有 `1` 个正常 worktree；detached/locked/prunable 和 `git worktree prune --dry-run` findings 均为 `0`。
- 建议 branch `codex/p0-8e-b1-forward-port-91ac6c77` 的 local/remote tracking ref 均不存在。
- 建议 repository-external target `/Users/pray/project/Github/repos/paper_to_skills-p0-8e-b1-forward-port-91ac6c77` 不存在；其 parent 已存在，本门禁未创建。
- canonical 含 `6086` 个 tracked files，logical bytes `2488044931`；现有 canonical worktree 约 `2502873088` bytes。
- 以 `max(logical, actual) × 1.15` 估算新 checkout 为 `2878304052` bytes；预留 `6 GiB` 测试/回滚空间后，创建前最低 free-space guard 为 `9320754996` bytes（约 `8.68 GiB`）。
- 初次 read-only probe 可用空间约 `4486840320` bytes；最终 readiness 工件快照降至 `3992190976` bytes（约 `3.72 GiB`），相对门槛短缺 `5328564020` bytes（约 `4.96 GiB`）；volume UI 显示接近/达到 `100%`。
- 项目内 `.worktrees` 不存在且 `git check-ignore .worktrees` 未命中；没有可调用的 native worktree tool；没有 free space ≥ `10 GiB` 的其他已挂载 volume。

### 合理推断

- Git ref、base HEAD 和现有 worktree registry 不是当前 blocker；disk capacity 是首要 blocker。
- 直接在 canonical `main` checkout 切 branch 可减少磁盘占用，但不满足 isolated workspace 目标，且会改变用户的 canonical working state，因此不推荐。
- 项目内 `.worktrees` 需要先修改并提交 `.gitignore`，会改变 exact base；repository-external sibling worktree 可避免该变更，但其位置和创建仍需用户单独授权。
- `--no-checkout` 或未经验证的 sparse checkout 只能隐藏完整测试所需空间，不能证明 B1/B2/B3 迁移可验证，因此本批不采用。

### 未验证项

- 磁盘释放后 free-space guard 是否持续满足；磁盘读数会随其他进程变化，目标创建前必须重新采样。
- repository-external worktree 位置尚未获得 owner choice/authorization。
- target 创建后的 canonical baseline tests、forward-port 冲突和 rollback 行为尚未执行。

## 单一根因假设与稳定复现

**根因假设：** isolated Git target 当前无法安全建立的直接原因是可用空间低于完整 checkout + 测试/回滚 reserve，且 worktree location 尚未授权；canonical Git hygiene 与 ref/path collision 并非 blocker。

**相同复现步骤：**

1. 在功能树确认 `.git` absent。
2. 对 canonical 执行 `rev-parse HEAD/HEAD^{tree}`、`status --porcelain=v1 -uall`、branch/upstream 和 worktree registry 只读检查。
3. 对 branch `codex/p0-8e-b1-forward-port-91ac6c77` 与 external target 做 collision check。
4. 用 `git ls-tree -r -l HEAD` 与 `du -sk` 计算 checkout estimate；用 `shutil.disk_usage('/System/Volumes/Data')` 采集 free bytes。
5. 断言 `free_bytes >= 9320754996`、location authorized、creation authorized；任一为 false 即保持 NO-GO。
6. 生成 candidate/determinism JSON、CSV、Markdown，逐字节比较并再次执行相同只读探针。

结果分类：准确识别 canonical-ready 与 capacity/location blockers，并保持 mutation `false` 为“改善”；遗漏 blocker 或声称 target ready 为“变差”；没有新证据为“无变化”。

## 执行清单

### Task 1: 冻结 scope 与上一门禁证据

**Files:**
- Read only: `artifacts/p0-8e-b1-b2-delta-provenance-decisions-2026-08-23/candidate/b1-b2-delta-owner-decisions.json`
- Read only: `artifacts/p0-8e-b1-b2-delta-provenance-decisions-2026-08-23/receipt.md`

**Interfaces:**
- Consumes: decision set `p2s-git-b1-b2-delta-decisions-91ac6c777d8295d5` and content SHA `515327714b868ac58b61f71395890cdd59376b9474cd63397888aebced8c51e0`.
- Produces: scope SHA and immutable source-binding fields for readiness artifacts.

- [x] **Step 1:** 校验 decision JSON rendered/internal SHA、四路径 `4/4` 和 mutation flags `16/16 false`。
- [x] **Step 2:** 记录本次 confirmation SHA `8efd2bd13c9b52b40e98facb0c63c7f1104e5ab0acb52c8fa43015dc841a398b` 与 scope SHA `623b7e06ef8d3d267f57d2a88b628a11fc1b37d85e1a34efaf06e9fa0179c65b`。

### Task 2: 只读 Git/worktree hygiene probe

**Files:**
- Read only: `/Users/pray/project/Github/repos/paper_to_skills`

**Interfaces:**
- Consumes: exact canonical HEAD/tree and proposed branch/path.
- Produces: aggregate booleans for clean, ref collision, worktree registry, ignore and location.

- [x] **Step 1:** 运行 exact HEAD/tree/branch/upstream/status/submodule probe；不得读取 remote URL。
- [x] **Step 2:** 运行 `git worktree list --porcelain` 与 `git worktree prune --dry-run --verbose`，只记录 aggregate counts。
- [x] **Step 3:** 验证 proposed local/remote ref、project-local/external path collision；全部不存在。
- [x] **Step 4:** 验证 `.worktrees` absent/unignored 与 native tool absent，保留 location authorization blocker。

### Task 3: 磁盘预算与 readiness verdict

**Files:**
- Read only: canonical tracked tree and `/System/Volumes/Data` capacity metadata

**Interfaces:**
- Consumes: tracked logical bytes, canonical worktree bytes and fresh volume free bytes.
- Produces: `estimated_checkout_bytes`, `required_free_before_bytes`, `shortfall_bytes`, blocker codes and overall status.

- [x] **Step 1:** 计算 `estimated_checkout_bytes = ceil(max(2488044931, 2502873088) × 1.15) = 2878304052`。
- [x] **Step 2:** 固定 reserve `6442450944` bytes，得到 guard `9320754996` bytes。
- [x] **Step 3:** 工件快照 free bytes `3992190976` 低于 guard，记录 `DISK_FREE_BELOW_TARGET_ESTABLISHMENT_GUARD`；不创建目录验证猜测。
- [x] **Step 4:** readiness 判定为 `NO_GO_PENDING_DISK_CAPACITY_AND_WORKTREE_LOCATION_AUTHORIZATION`。

### Task 4: 生成确定性 readiness 工件

**Files:**
- Create: `artifacts/p0-8e-isolated-git-target-readiness-2026-08-23/candidate/isolated-git-target-readiness.json`
- Create: `artifacts/p0-8e-isolated-git-target-readiness-2026-08-23/candidate/isolated-git-target-todo.csv`
- Create: `artifacts/p0-8e-isolated-git-target-readiness-2026-08-23/candidate/isolated-git-target-summary.md`
- Create: identical set under `determinism-verify/`

**Interfaces:**
- Consumes: frozen probe snapshot and source bindings from Tasks 1-3.
- Produces: deterministic metadata-only readiness evidence; no executable side effect.

- [x] **Step 1:** 固定 timezone-aware timestamp、probe inputs、scope and source SHA，构造 internal content digest。
- [x] **Step 2:** 写 candidate/verify 两份并要求 `3/3` byte-identical、CSV blockers reconciliation 和 forbidden scan `0`。
- [x] **Step 3:** 输出 future exact command plan，但所有命令状态为 `not_executed_not_authorized`。

Evidence: readiness ID `p2s-git-target-readiness-7eb2e215687e9e56`；content SHA-256 `214b2b46d9587decb010c62a4a844734453099ed17c16a0a94136f8ee8df6427`；`3 pass / 3 blocked`；candidate/verify `3/3` byte-identical；CSV `6/6`；forbidden scan `0`；mutation flags `17/17 false`。

### Task 5: 终检、回执与停止边界

**Files:**
- Create: `artifacts/p0-8e-isolated-git-target-readiness-2026-08-23/receipt.md`
- Update: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`
- Update: this plan
- Update: `AGENTS.md`

**Interfaces:**
- Consumes: candidate/verify artifacts and a fresh repeated probe.
- Produces: final L2 readiness receipt and the next independent gate.

- [x] **Step 1:** 重跑 exact-delta self-stability、Markdown link contract 和 candidate/verify structural checks。
- [x] **Step 2:** 确认 canonical 仍 clean/exact、target/ref/path 仍 absent、mutation flags 全 false。
- [x] **Step 3:** 只声明 `PASS_L2_LOCAL_ISOLATED_GIT_TARGET_READINESS_ASSESSED`；整体保持 NO-GO。
- [x] **Step 4:** 项目范围盘点已证明安全候选不足；下一独立门禁改为 broader read-only storage capacity inventory，并同时取得 owner 对 external sibling worktree 位置的裁决；不得自动删除或进入 target creation。

Evidence: fresh exact-delta 为 B1/B2/B3 `58/73/70`，新增 `4`、删除 `0`、变化 `0`，tracked-subset SHA-256 保持 `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`；上一 decision binding `4/4` 有效、mutation `16/16 false`。Readiness internal digest 有效，candidate/verify `3/3`、CSV `6/6`、blocked `3`、forbidden `0`、mutation `17/17 false`。Canonical 仍 exact/clean，worktree registry `1`、collision `0`；fresh free `5148069888` bytes 仍低于 guard `9320754996` bytes，shortfall `4172685108` bytes。Markdown link contract 为 `1 passed in 0.01s`。

## 后续门禁的精确命令计划（本批不执行）

只有在 free-space guard、location choice 和 creation authorization 全部通过后，才允许未来门禁执行：

```bash
P2S_CANONICAL_ROOT=/Users/pray/project/Github/repos/paper_to_skills
P2S_TARGET_ROOT=/Users/pray/project/Github/repos/paper_to_skills-p0-8e-b1-forward-port-91ac6c77
P2S_TARGET_BRANCH=codex/p0-8e-b1-forward-port-91ac6c77
P2S_BASE_HEAD=dc4912a065b42eadd36303e9b865de78dba2a47c

git -C "$P2S_CANONICAL_ROOT" worktree add \
  -b "$P2S_TARGET_BRANCH" "$P2S_TARGET_ROOT" "$P2S_BASE_HEAD"
```

创建后、任何 source copy 前的验收命令：

```bash
git -C /Users/pray/project/Github/repos/paper_to_skills-p0-8e-b1-forward-port-91ac6c77 rev-parse HEAD
git -C /Users/pray/project/Github/repos/paper_to_skills-p0-8e-b1-forward-port-91ac6c77 branch --show-current
git -C /Users/pray/project/Github/repos/paper_to_skills-p0-8e-b1-forward-port-91ac6c77 status --porcelain=v1 -uall
```

若 target establishment 未产生 commit 且 worktree clean，回滚只能在独立授权下使用非 force 操作：

```bash
git -C /Users/pray/project/Github/repos/paper_to_skills worktree remove \
  /Users/pray/project/Github/repos/paper_to_skills-p0-8e-b1-forward-port-91ac6c77
git -C /Users/pray/project/Github/repos/paper_to_skills branch -d \
  codex/p0-8e-b1-forward-port-91ac6c77
```

## 本门禁明确不做

- 不创建/删除目录、branch、worktree、ref、commit、push 或 PR。
- 不修改 canonical checkout、`.gitignore`、`.git/info/exclude` 或 Git config。
- 不复制、rewrite、drop 或 forward-port 任一源文件，不重建 `uv.lock`。
- 不安装依赖、不运行 build/deploy、不访问 Host/remote/production。
- 不清理磁盘；任何删除或移动重要文件必须进入独立、精确 allowlist 的容量治理门禁。
