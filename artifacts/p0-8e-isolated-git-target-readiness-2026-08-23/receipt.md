# P0-8E Isolated Git Target Readiness Receipt

## 1. 结论

- 本地门禁结果：`PASS_L2_LOCAL_ISOLATED_GIT_TARGET_READINESS_ASSESSED`。
- 整体状态：`NO_GO_PENDING_DISK_CAPACITY_AND_WORKTREE_LOCATION_AUTHORIZATION`。
- Readiness ID：`p2s-git-target-readiness-7eb2e215687e9e56`。
- 六项检查：`3 pass / 3 blocked`；execution-ready 为 `false`。
- 本回执只证明 L2 本地、只读的 planning/readiness；不证明 branch/worktree 已创建，也不证明 migration/forward-port/build/deploy/production 状态。

## 2. 已确认事实

- 功能树没有 `.git`。
- canonical checkout 位于 `main`，clean，固定 HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`、tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`，upstream 存在；未读取 remote URL。
- worktree registry 只有 `1` 个正常 worktree；detached/locked/prunable/dry-run prune findings 均为 `0`。
- branch `codex/p0-8e-b1-forward-port-91ac6c77` 的 local/remote tracking refs 均不存在。
- 推荐 external sibling target 为 `/Users/pray/project/Github/repos/paper_to_skills-p0-8e-b1-forward-port-91ac6c77`；parent 存在、target 不存在。结构化工件只保存 target basename 与 path SHA-256 `e022886edac19c4aa51eaa10488ea354e50c701073cbf6eae6722c3682620f18`。
- 项目内 `.worktrees` 不存在且未被 ignore；没有 native worktree tool。选择 external sibling 可避免修改 canonical `.gitignore`，但 location 尚未获 owner authorization。
- 上一门禁 decision artifact rendered SHA-256 为 `67424cfbbc721116a035a8ba06a3761422b408ca1dfd2e16d55b922ffef9e631`，internal content SHA-256 为 `515327714b868ac58b61f71395890cdd59376b9474cd63397888aebced8c51e0`，decision set 为 `p2s-git-b1-b2-delta-decisions-91ac6c777d8295d5`。

## 3. 容量预算

| Metric | Bytes | GiB |
|---|---:|---:|
| Canonical tracked logical size | `2488044931` | `2.317` |
| Canonical worktree actual size | `2502873088` | `2.331` |
| Estimated checkout（max × 1.15） | `2878304052` | `2.681` |
| Test/rollback reserve | `6442450944` | `6.000` |
| Required free before creation | `9320754996` | `8.681` |
| Artifact snapshot free | `3992190976` | `3.718` |
| Shortfall | `5328564020` | `4.963` |

因此即使 Git ref/path 都干净，立即创建完整 worktree 预计只剩约 `1.04 GiB`，不足以承担后续测试与回滚。容量 blocker 具有直接预测力：在不清理磁盘的前提下，`free_bytes >= 9320754996` 必定失败。

## 4. Readiness 检查

| Check | Result | Blocker |
|---|---|---|
| canonical exact + clean | pass | — |
| worktree registry clean | pass | — |
| ref/path collision free | pass | — |
| disk capacity guard | blocked | `DISK_FREE_BELOW_TARGET_ESTABLISHMENT_GUARD` |
| worktree location authorized | blocked | `WORKTREE_LOCATION_NOT_AUTHORIZED` |
| target creation authorized | blocked | `TARGET_CREATION_NOT_AUTHORIZED` |

## 5. 项目范围容量盘点

只读 aggregate inventory 显示：`paper2skills-vault` 约 `2.26 GiB`（重要知识内容），`artifacts` 约 `93 MiB`（审计证据），`playbook` 约 `71 MiB`（可再生但远低于 shortfall），`archive` 约 `25 MiB`，项目 `tmp` 约 `2.5 MiB`，已知本轮临时备份与 pytest cache 合计不足 `1 MiB`。canonical `.git` 约 `2.27 GiB`，是建立 worktree 所需的共享对象库。

结论：当前项目内没有既安全又足以释放约 `4.96 GiB` 的明显候选；即使删除全部小型可再生项也无法满足 guard。不得通过删除 vault、audit artifacts、canonical `.git` 或当前功能树来凑空间。

## 6. 工件与确定性证据

| Artifact | Candidate SHA-256 | Candidate / verify |
|---|---|---|
| `isolated-git-target-readiness.json` | `08244e853c748c4a7ca51bb97a24f84b1896801b43ececa092362646031bd755` | byte-identical |
| `isolated-git-target-todo.csv` | `0a4396a0910fdef7c1ed2fc823f8ac8da36d64fdf4f4951ea3d06e21ccd80984` | byte-identical |
| `isolated-git-target-summary.md` | `450b6dc25466219a004fc2cbbf7b3d45eabe7677dc82d6791672cabfa6c415eb` | byte-identical |

- Internal content SHA-256：`214b2b46d9587decb010c62a4a844734453099ed17c16a0a94136f8ee8df6427`。
- Candidate / determinism：`3/3` 逐字节一致；CSV reconciliation `6/6`。
- Forbidden scan：绝对本机路径、remote URL、secret/raw source/diff hunk `0` matches。
- Mutation policy：`17/17 false`。

## 7. 执行模式回执

单一假设：canonical hygiene 已满足；disk capacity 与 location authorization 是 target establishment 的直接 blocker。

相同复现步骤连续得到：canonical exact/clean、ref/path 无冲突，但 free bytes 低于 `9320754996`，location/creation authorization 为 false。结果属于“改善”：根因被定位并编译为确定性 NO-GO，而不是通过创建 target 来碰运气。没有代码修改轮次，也没有连续两轮无改善，因此未触发止损。

最终重复验证结果：

| Check | Fresh evidence |
|---|---|
| Exact B1/B2/B3 delta | `58/73/70`；added `4`、removed `0`、changed `0`；tracked-subset SHA-256 `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4` |
| Previous decision binding | digest valid；`4/4` decisions；mutation `16/16 false` |
| Readiness structure | digest valid；candidate/verify `3/3`；CSV `6/6`；blocked `3`；forbidden `0`；mutation `17/17 false` |
| Canonical/ref/path | exact HEAD/tree、clean；worktrees `1`；ref/path collisions `0` |
| Fresh capacity | free `5148069888` bytes，guard `9320754996` bytes，shortfall `4172685108` bytes，仍为 blocked |
| Documentation contract | `1 passed in 0.01s` |

Fresh capacity 比工件冻结快照高，但没有跨过同一 guard，因此不重写确定性工件，也不改变 NO-GO 结论。

## 8. 剩余风险与可执行 TODO

1. **Capacity G0（下一独立门禁）**：扩大为用户批准的 broader read-only storage inventory，只记录 aggregate size/open-file/可再生性，不读取 secrets；产出 exact cleanup allowlist，不删除。
2. **Capacity G1（需删除授权）**：仅对 owner 批准的 exact paths 做可恢复移动或清理；目标不是“尽量清”，而是让 fresh free bytes 稳定达到 `9320754996` 以上。
3. **Location decision**：owner 明确选择 repository-external sibling target；当前推荐路径已无碰撞且 parent 存在。
4. **Target creation gate**：重新验证 exact HEAD/clean/ref/path/free-space 后，才允许 `git worktree add`；创建完成仍不得自动 forward-port。
5. **Forward-port gate**：target baseline 通过后，另行授权四路径原子单元及后续 B1/B2/B3 波次。

## 9. 下一独立门禁

下一门禁只能是 **broader read-only storage capacity inventory + worktree location owner decision**。本项目范围内的安全候选不足以弥补约 `4.96 GiB` shortfall，因此不得把“继续”理解为自动删除文件或创建 target。
