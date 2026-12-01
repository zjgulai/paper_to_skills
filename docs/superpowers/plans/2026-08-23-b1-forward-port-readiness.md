# B1 Selective Forward-Port Readiness Implementation Plan

> **For Codex:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task.

**Goal:** 为冻结的 `56` 项 B1 owner decisions 生成逐项、确定性、可回滚的 forward-port 执行计划，并在当前源集合漂移或目标 Git 上下文缺失时 fail closed；本门禁不执行任何 forward-port。

**Architecture:** 继续使用冻结的 migration queue 和 owner-decision overlay 作为不可变输入；用现有 manifest 编译器对当前 detached snapshot 做内存重扫；将路径差异、依赖批次和执行策略编译为 JSON/CSV/Markdown 三份只含元数据的计划工件。为了不再新增一对未审查的 B1/B2 路径，规划接口与契约测试分别复用当前已在增量阻断集内的 `git_provenance_b1_owner_decisions.py` 和 `test_git_provenance_b1_owner_decisions.py`。

**Tech Stack:** Python 3 标准库、现有 `pytest`、现有 Pyright、现有 Git provenance manifest；不安装依赖。

---

## 事实、推断与未验证项

### 已确认事实

- 当前工作目录不是 Git checkout；`git status` 稳定返回 `fatal: not a git repository (or any of the parent directories): .git`。
- 干净 canonical checkout 为 `/Users/pray/project/Github/repos/paper_to_skills`，固定 HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`，tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`。
- 冻结 B1 决策集为 `p2s-git-b1-decisions-a842b2621efa5e5c`：`44 retain / 11 rewrite / 1 drop`，`56/56` 已裁决，pending `0`，但 `execution_authorized=false`。
- 用相同 manifest 规则重扫当前 snapshot 后：B1 从 `56` 增至 `58`，B2 从 `71` 增至 `73`，B3 保持 `70`；原有 B1/B2/B3 条目无删除、无内容漂移。
- 未被冻结裁决覆盖的四个路径是：
  - `mas/tests/test_git_provenance_b1_owner_decisions.py`
  - `mas/tests/test_git_provenance_b1_review.py`
  - `paper2skills_common/git_provenance_b1_owner_decisions.py`
  - `paper2skills_common/git_provenance_b1_review.py`
- 至少 `16` 个 B1 Python 文件存在可静态解析的直接 B2 import；服务与 Playbook 测试还通过动态模块加载依赖 B2/B3 路径。

### 合理推断

- B1 不能作为“先复制全部测试、之后再补运行时”的独立原子批执行，否则 canonical target 会在 B2/B3 尚未进入时处于不可验证状态。
- 即便 owner decisions 已完整记录，只要当前 B1/B2 source universe 与冻结清单不一致，就不能把 `56/56` 裁决解读为当前集合 `100%` 覆盖。
- 最低维护成本的修复是先建立独立 delta provenance gate，然后按依赖波次在隔离 Git 分支中执行；不应把 detached snapshot 原地注入 `.git`。

### 未验证项

- 尚未建立实际 forward-port 的隔离分支或 worktree；本门禁没有创建它的授权。
- 四个增量路径尚未完成独立 diff review 与 owner decision。
- B2/B3 尚未获得本批执行授权，跨批依赖仅完成规划，未完成 forward-port 后验证。

## 单一根因假设与稳定复现

**根因假设：** B1 无法安全进入 selective forward-port 的主因不是 56 项内部还有 pending decision，而是冻结决策之后 source universe 漂移，加上 B1 测试对 B2/B3 的跨批运行时依赖；若计划编译器同时校验冻结输入、当前 manifest 和依赖波次，它应稳定地产出 `NO_GO_PENDING_B1_B2_DELTA_PROVENANCE_GATE`，而不是 execution-ready。

**相同复现步骤：**

1. 用 `build_git_provenance_manifest()` 对当前 snapshot 与固定 canonical HEAD 做只读内存重扫。
2. 比较 frozen/current 的 B1、B2、B3 条目集合和逐条元数据。
3. 用冻结 owner decisions 编译 56 项计划。
4. 断言增量路径被列出、56 项全部 `execution_authorized=false`、当前可执行项为 `0`、整体状态为 delta provenance NO-GO。
5. 在候选目录和 determinism-verify 目录各生成一次，逐字节比较 JSON、CSV、Markdown。

结果分类：漂移被稳定识别且所有执行动作被阻断为“改善”；漂移未识别或任一项变为可执行为“变差”；输出不确定或无新增证据为“无变化”。同一问题连续两轮未解决时停止第三次修改。

## 执行波次模型

| 波次 | 内容 | 前置门禁 | 回滚边界 |
|---|---|---|---|
| G0 | 当前 B1/B2 delta review + owner decision | 精确覆盖全部新增/变化/删除路径 | 仅撤销本 gate 的独立裁决 overlay |
| G1 | 从固定 canonical HEAD 建隔离 target branch/worktree | G0 通过；单独授权 Git 写入 | 删除未发布 topic branch/worktree，不触碰 canonical main |
| W1 | 独立治理文件，如 ignore 规则 | G1 + selective-forward-port 授权 | 单路径 revert |
| W2 | `pyproject`、requirements、lockfile 顺序协调 | W1；依赖选择经 owner review | 每个 manifest 单独 revert；lock 仅经授权重新生成 |
| W3 | MAS/service runtime contracts | B2 runtime foundation 已 review、port、验证 | 测试与对应 runtime 作为同一回滚单元 |
| W4 | Skill pipeline 配置、fixture 与 contracts | B3 skill pipeline 已 review、port、验证 | 配置/生成器/契约测试按子系统原子 revert |
| W5 | CI、Host、release/production-adjacent governance | W2-W4 通过；相应高风险配置单独批准 | 每个治理表面独立 revert，禁止部署副作用 |
| W6 | 聚焦测试、统一测试、build/determinism 证据 | W1-W5 全通过 | 不发布；失败则回退最近原子单元 |

## 可执行 TODO

### Task 1: 冻结基线与漂移证据

**Files:**
- Read only: `artifacts/p0-8e-git-migration-manifest-2026-08-23/candidate/migration-review-queue.json`
- Read only: `artifacts/p0-8e-b1-governance-tests-owner-decisions-2026-08-23/candidate/b1-owner-decisions.json`
- Read only: `/Users/pray/project/Github/repos/paper_to_skills`

- [x] 校验 frozen queue/decision 的 rendered SHA 与 internal content SHA。
- [x] 重扫当前 manifest，并记录 B1 `+2`、B2 `+2`、B3 `+0`。
- [x] 记录稳定复现、单一根因假设与两轮止损条件。

### Task 2: 生成逐项依赖与执行策略

**Files:**
- Modify: `paper2skills_common/git_provenance_b1_owner_decisions.py`
- Test: `mas/tests/test_git_provenance_b1_owner_decisions.py`

- [x] 为三类 decision 映射固定 operation：exact candidate apply、manual canonical reconcile、omit-and-authorized-regenerate。
- [x] 按 root/MAS/service/skill-pipeline/code-template 分类依赖批次和 W1-W5 波次。
- [x] 每项记录 prerequisite gates、primary dependency paths、conflict strategy、rollback unit 和验证命令。
- [x] 所有项默认 `execution_authorized=false`；任何 source-universe delta 都追加全局阻断原因。

### Task 3: TDD 实现确定性 plan compiler

**Files:**
- Modify: `mas/tests/test_git_provenance_b1_owner_decisions.py`
- Modify: `paper2skills_common/git_provenance_b1_owner_decisions.py`

- [x] RED：新契约稳定失败于缺少 `build_b1_forward_port_plan` 等规划接口。
- [x] 最小实现：校验 decision/frozen/current 三层 digest 和逐项绑定，不读取 secrets，不输出源码或 diff hunk。
- [x] GREEN：运行完全相同的 focused test command，记录改善/无变化/变差。
- [x] 覆盖篡改 digest、丢失 decision、集合增删改、CSV formula、越界输出与 determinism。

Evidence: Round 1 为 `4 failed, 4 passed` → `8 passed`；自审发现无关 B5 evidence 会扰动全量 queue digest，Round 2 为 `1 failed, 8 passed` → `9 passed in 0.04s`。第二轮改为绑定 B1-B3 tracked-subset SHA 后，工件生成前后 full queue SHA 虽不同，plan model 保持完全一致。

### Task 4: 生成双份计划工件

**Files:**
- Create: `artifacts/p0-8e-b1-forward-port-readiness-2026-08-23/candidate/b1-forward-port-plan.json`
- Create: `artifacts/p0-8e-b1-forward-port-readiness-2026-08-23/candidate/b1-forward-port-todo.csv`
- Create: `artifacts/p0-8e-b1-forward-port-readiness-2026-08-23/candidate/b1-forward-port-summary.md`
- Create: identical set under `determinism-verify/`

- [x] 固定 timezone-aware timestamp 和所有输入 SHA。
- [x] 验证 `3/3` 文件逐字节一致、内部 digest 有效、56 项完整且当前可执行数为 `0`。
- [x] 扫描工件，确保无绝对本机路径、secret/raw-content/diff-hunk 字段。

Evidence: plan content SHA `3512a23d54fd17a3e2fc5cbbaea4af5b8d5fad1ac308f4e76e9595d2a3b04c3c`；`56/56` items，`0` execution-ready，`3/3` candidate/verify files byte-identical，forbidden scan 0 matches，mutation flags `14/14 false`。

### Task 5: 验证、回执与自审

**Files:**
- Create: `artifacts/p0-8e-b1-forward-port-readiness-2026-08-23/receipt.md`
- Update: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`
- Update: this plan

- [x] 运行 focused tests、Pyright、provenance governance tests，再运行统一相关测试集合。
- [x] 重跑相同漂移复现，确认结果未被实现掩盖。
- [x] 自审 diff：不得存在 copy/rewrite/drop/branch/commit/deploy/Host/production 副作用。
- [x] 回执只声明规划门禁通过；整体保持 `NO_GO_PENDING_B1_B2_DELTA_PROVENANCE_GATE`。

Evidence: focused `9 passed`；provenance `18 passed`；Pyright 0 errors；current B1 `40` Python paths 为 `305 passed, 115 subtests passed in 109.04s`；回执为 `artifacts/p0-8e-b1-forward-port-readiness-2026-08-23/receipt.md`。

## 本门禁明确不做

- 不复制或 forward-port 任一 B1/B2/B3 源文件。
- 不重写 `.codex`、CI、requirements、`pyproject.toml` 或任何服务/Playbook 配置。
- 不删除或重新生成 `uv.lock`。
- 不创建分支、commit、push、PR，不向当前 snapshot 注入 `.git`。
- 不安装依赖、不 build/deploy、不访问 Host 或生产，不进入 B2-B6 执行门禁。
