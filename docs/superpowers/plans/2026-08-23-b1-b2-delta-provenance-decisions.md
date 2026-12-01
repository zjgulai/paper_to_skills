# B1-B2 Delta Provenance Review and Owner Decisions Implementation Plan

> **For Codex:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task.

**Goal:** 对 B1 forward-port readiness 之后出现的精确四个 current-only 路径完成确定性、content-free provenance review 与 owner decisions，关闭 stale `56/56` 覆盖缺口；本门禁不建立 Git target，也不执行 migration/forward-port。

**Architecture:** 以冻结 migration queue、现有 B1 forward-port plan 和 fresh current manifest 为三层输入，只接受 B1/B2 中“新增 4、删除 0、变化 0”的精确 delta。复用 `git_provenance_b1_owner_decisions.py` 生成 review/decision overlay，复用既有契约测试，避免再制造第五个 B1/B2 delta。四项只输出路径、hash、bytes/lines、依赖配对、review signal 与裁决，不输出源码、diff hunk、绝对路径或 secrets。

**Tech Stack:** Python 3 标准库、现有 `pytest`、现有 Pyright、现有 Git provenance manifest；不安装依赖。

---

## 事实、推断与未验证项

### 已确认事实

- 当前工作目录没有 `.git`；`git status` 稳定返回 `fatal: not a git repository (or any of the parent directories): .git`。
- 固定 canonical checkout 为 `/Users/pray/project/Github/repos/paper_to_skills`，HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`，tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`。
- 冻结 B1/B2/B3 分别为 `56/71/70`，fresh current manifest 分别为 `58/73/70`；新增 `4`，删除 `0`，内容变化 `0`。
- 精确四路径为：
  - `mas/tests/test_git_provenance_b1_owner_decisions.py`
  - `mas/tests/test_git_provenance_b1_review.py`
  - `paper2skills_common/git_provenance_b1_owner_decisions.py`
  - `paper2skills_common/git_provenance_b1_review.py`
- 基线定向测试为 `18 passed in 1.52s`，四文件 Pyright 为 `0 errors, 0 warnings, 0 informations`；静态安全扫描未确认 High。
- 用户本门禁确认文本 SHA-256 为 `8efd2bd13c9b52b40e98facb0c63c7f1104e5ab0acb52c8fa43015dc841a398b`。
- 实现后 fresh manifest 仍为 B1/B2/B3 `58/73/70`，相对冻结集合新增恰为上述四路径，删除 `0`、变化 `0`；最终 tracked-subset SHA-256 为 `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`。

### 合理推断

- 四文件是两个 compiler + contract-test 配对；单独迁移任一测试或实现都会产生不可验证的依赖缺口。
- 在没有 High、hash 与契约测试都通过的前提下，最低风险裁决是四项均 `retain_current_candidate`，同时要求未来以配对单元迁移。
- 两个实现模块体积偏大属于 Medium 可维护性风险；按用户规则本门禁只记录，不重构。

### 未验证项

- 未建立 isolated Git target；未验证任何 forward-port 后行为。
- B2/B3 的迁移、目标分支、commit、build、deploy、Host 与生产状态均不在本门禁证据层级内。

## 单一根因假设与稳定复现

**根因假设：** 当前 `NO_GO_PENDING_B1_B2_DELTA_PROVENANCE_GATE` 的唯一直接原因是冻结 B1 owner decisions 没有覆盖后来新增的两个 governance compiler 与两个 contract test；若精确校验四路径 provenance、依赖配对、最终 hash 和 owner decision，delta blocker 应关闭，但整体状态仍必须停在 isolated Git target 的独立门禁前。

**相同复现步骤：**

1. 对固定 canonical HEAD 和当前 snapshot 运行同一 `build_git_provenance_manifest()`。
2. 比较 frozen/current B1-B3 路径与逐项 hash，要求新增恰为四路径、删除与变化均为 `0`。
3. 编译四项 content-free review/decision overlay，逐项校验当前文件 hash、regular non-symlink、bytes/lines、依赖配对与 `retain_current_candidate`。
4. 断言 `4/4` 已裁决、pending `0`、confirmed High `0`、所有 execution/migration/forward-port flags 为 `false`。
5. 在 candidate 与 determinism-verify 目录各写一次 JSON/CSV/Markdown，逐字节比较并扫描 forbidden content。

结果分类：精确四路径被完整裁决且保持 no-execution 为“改善”；结果不变或缺少新证据为“无变化”；接受第五路径、hash 漂移、原始内容泄漏或产生执行授权为“变差”。同一问题连续两轮未解决时停止第三次代码修改。

## 可执行 TODO

### Task 1: 冻结复现与四文件审查

**Files:**
- Read only: `artifacts/p0-8e-git-migration-manifest-2026-08-23/candidate/migration-review-queue.json`
- Read only: `artifacts/p0-8e-b1-forward-port-readiness-2026-08-23/candidate/b1-forward-port-plan.json`
- Read only: four exact B1/B2 delta paths

- [x] 记录 non-Git、canonical HEAD/tree、frozen/current batch counts 与 exact delta。
- [x] 运行定向测试、Pyright、AST/import 与敏感操作扫描。
- [x] 确认 High `0`；Medium 大模块风险仅记录，不重构。

### Task 2: TDD 锁定 fail-closed 合同

**Files:**
- Modify: `mas/tests/test_git_provenance_b1_owner_decisions.py`
- Modify: `paper2skills_common/git_provenance_b1_owner_decisions.py`

- [x] RED：先增加精确四路径、第五路径拒绝、hash/symlink 篡改、determinism/content-free 与 no-execution 合同。
- [x] 最小实现：只扩展现有 owner-decision compiler，不创建新 B1/B2 源文件。
- [x] GREEN：运行完全相同 focused command；记录改善/无变化/变差。
- [x] 若两轮仍未解决同一失败，停止第三次修改并按止损模板汇报。

Evidence: RED 稳定为 `3 failed, 9 passed`，三项均为新接口 ImportError；第 1 轮最小实现改善为 `1 failed, 11 passed`，唯一剩余失败是嵌套测试夹具父目录未创建；只修正该夹具后，同一命令为 `12 passed in 0.07s`。没有出现连续两轮无改善，未触发止损。

### Task 3: 生成最终 manifest 绑定与双份工件

**Files:**
- Create: `artifacts/p0-8e-b1-b2-delta-provenance-decisions-2026-08-23/candidate/b1-b2-delta-owner-decisions.json`
- Create: `artifacts/p0-8e-b1-b2-delta-provenance-decisions-2026-08-23/candidate/b1-b2-delta-owner-decisions.csv`
- Create: `artifacts/p0-8e-b1-b2-delta-provenance-decisions-2026-08-23/candidate/b1-b2-delta-review-summary.md`
- Create: identical set under `determinism-verify/`

- [x] 实现后 fresh manifest 仍须为相同四路径，且 frozen 条目删除/变化为 `0`。
- [x] 四项最终 hash 与文件 bytes/lines 全部重新绑定。
- [x] candidate/verify `3/3` 文件逐字节一致，内部 digest 与 CSV reconciliation 有效。
- [x] forbidden scan 不含 raw content、diff hunk、绝对本机路径、secret 字段或公式注入。

Evidence: decision set `p2s-git-b1-b2-delta-decisions-91ac6c777d8295d5`，content SHA-256 `515327714b868ac58b61f71395890cdd59376b9474cd63397888aebced8c51e0`；四项均 `retain_current_candidate`，pending/High 均 `0`；candidate/verify `3/3` byte-identical，CSV `4/4`，forbidden matches `0`。写入 B5 工件后 full queue digest 改变，但 tracked-subset 与裁决文档保持相同。最终自审将 `git_subprocess_wrapper` 从 owner compiler 更正到实际调用 `subprocess.run` 的 review compiler，并补充精确回归断言后重新绑定全部工件。

### Task 4: 验证、自审与回执

**Files:**
- Create: `artifacts/p0-8e-b1-b2-delta-provenance-decisions-2026-08-23/receipt.md`
- Update: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`
- Update: this plan

- [x] 运行 focused tests、provenance contracts、四文件 Pyright 与 current B1 测试矩阵。
- [x] 重跑相同复现，确认 exact delta 不被本门禁的 B4/B5 工件扰动。
- [x] 自审所有变更与 mutation flags；不得存在 Git target、copy/rewrite/drop、dependency、build/deploy/production 副作用。
- [x] 只声明 `PASS_L2_LOCAL_B1_B2_DELTA_OWNER_DECISIONS_RECORDED`；整体转为 `NO_GO_PENDING_ISOLATED_GIT_TARGET_GATE`。

Evidence: focused 最终 `12 passed in 0.08s`；provenance + post-document Markdown link contracts `22 passed in 1.72s`；Pyright `0 errors`；最终 current B1 `40` 个 Python test paths 为 `308 passed, 115 subtests passed in 104.50s`；mutation flags `16/16 false`。首次扩大矩阵的 `41` 路径前置断言失败是误纳入 configuration `agents_data.py`，未运行测试也未修改代码；按既有 `category=tests` 口径重跑通过。

## 本门禁明确不做

- 不创建/注入 `.git`，不创建 branch/worktree/commit/push/PR。
- 不复制、重写、删除或 forward-port 任一 B1/B2/B3 候选文件。
- 不删除或重新生成 `uv.lock`，不安装依赖。
- 不进入 B2/B3 执行，不 build/deploy，不修改 Host/nginx/service/role/database，不访问生产。
