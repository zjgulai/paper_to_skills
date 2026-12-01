# P0-8E B1-B2 Delta Provenance / Owner Decisions Receipt

## 1. 结论

- 本地门禁结果：`PASS_L2_LOCAL_B1_B2_DELTA_OWNER_DECISIONS_RECORDED`。
- 整体状态：`NO_GO_PENDING_ISOLATED_GIT_TARGET_GATE`。
- 裁决集：`p2s-git-b1-b2-delta-decisions-91ac6c777d8295d5`。
- 精确覆盖：`4/4`；决策为 `4 retain / 0 rewrite / 0 drop / 0 defer`；pending `0`；confirmed High `0`。
- 本回执只证明 L2 本地 content-free review 与 owner decisions；不证明 Git target、migration、forward-port、build、deploy 或生产状态。

## 2. 已确认事实

- 当前功能树仍没有 `.git`；`git status` 返回 `fatal: not a git repository (or any of the parent directories): .git`。
- 固定 canonical HEAD 为 `dc4912a065b42eadd36303e9b865de78dba2a47c`，tree 为 `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`。
- frozen/current B1-B3 计数为 `56/71/70 → 58/73/70`；新增恰为四路径，删除 `0`、变化 `0`。
- frozen tracked-subset SHA-256：`64b3f99be290f99fa568eb8367932bf1ed2317e3f2b7796d6f3bea2d0ee8cc9d`。
- current tracked-subset SHA-256：`9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`。
- 用户确认文本 SHA-256：`8efd2bd13c9b52b40e98facb0c63c7f1104e5ab0acb52c8fa43015dc841a398b`；授权 scope SHA-256：`d3c077eae332ca34c714110c7792c8fcbfd7d2fca85b062c050796b9052f4873`。

## 3. 四路径最终绑定与裁决

| Path | Bytes / lines | SHA-256 | Dependency unit | Decision |
|---|---:|---|---|---|
| `mas/tests/test_git_provenance_b1_owner_decisions.py` | `39139 / 1049` | `76c18ec216eeeeb76afa2709e2cd2358b8f7f79742119b134205406ccc101a61` | `owner-decision-compiler-contract` | `retain_current_candidate` |
| `mas/tests/test_git_provenance_b1_review.py` | `12852 / 361` | `6459afe6096f00790fcf40deb9614eefc8069491c80439b6b10ba793d5608739` | `review-compiler-contract` | `retain_current_candidate` |
| `paper2skills_common/git_provenance_b1_owner_decisions.py` | `87188 / 2214` | `71eff64f823f5247eb824e1050d1a664f9626a4b5a62c65e6cf87049def559d8` | `owner-decision-compiler-contract` | `retain_current_candidate` |
| `paper2skills_common/git_provenance_b1_review.py` | `34244 / 911` | `38dec1f9b482b4618e4ea7ae36ac6fe82920521f67d31b710cefb62b5c2b04bb` | `review-compiler-contract` | `retain_current_candidate` |

四项均须在未来作为两个 compiler + contract-test 原子单元处理；本门禁没有执行该处理。

## 4. 单一假设与逐轮结果

根因假设：冻结 B1 owner decisions 未覆盖后来新增的两个 governance compiler 与两个 contract test，因此 stale `56/56` 不能代表 current source universe 已完全裁决。

| 阶段 | 相同复现结果 | 分类 |
|---|---|---|
| RED | `3 failed, 9 passed`；三项均为新接口 ImportError | 稳定复现 |
| 最小实现第 1 轮 | `1 failed, 11 passed`；唯一失败为嵌套测试夹具父目录未创建 | 改善 |
| 精确夹具修正 | `12 passed in 0.07s` | 问题解决 |

没有出现连续两轮对同一问题无改善，未触发第三次修改止损。扩大矩阵第一次前置断言误将 configuration `agents_data.py` 纳入，得到 `41` 路径并在 pytest 启动前退出；未修改代码，按既有 `category=tests` 口径重跑 `40` 路径通过。

## 5. 工件与确定性证据

| Artifact | Candidate SHA-256 | Candidate / verify |
|---|---|---|
| `b1-b2-delta-owner-decisions.json` | `67424cfbbc721116a035a8ba06a3761422b408ca1dfd2e16d55b922ffef9e631` | byte-identical |
| `b1-b2-delta-owner-decisions.csv` | `e28feebc359039c1540eb514cf935124e6f2fd65019508ea8983772805d22b90` | byte-identical |
| `b1-b2-delta-review-summary.md` | `88b9a782de1273331d03884bc69911b097b0374dae6d17da5dcf56ed82d558f5` | byte-identical |

- Internal content SHA-256：`515327714b868ac58b61f71395890cdd59376b9474cd63397888aebced8c51e0`。
- Candidate / determinism：`3/3` 文件逐字节一致；CSV reconciliation `4/4`。
- Forbidden scan：raw content、diff hunk、绝对本机路径与 secret-like 字段 `0` matches。
- 写入或更新 B4/B5 文档与工件会改变 full current queue digest；重复重扫确认 B1-B3 tracked subset 与裁决文档保持完全相同，因此工件不会自扰动。
- Mutation policy：`16/16 false`。

## 6. 验证结果

| Check | Result |
|---|---|
| Focused owner-decision contracts | RED 后首次 GREEN `12 passed in 0.07s`；最终自审修正后 `12 passed in 0.08s` |
| Manifest/review/decision + post-document link contracts | `22 passed in 1.72s` |
| Pyright（精确四文件） | `0 errors, 0 warnings, 0 informations` |
| Final current B1 Python test path matrix | `40 paths`; `308 passed, 115 subtests passed in 104.50s` |
| Final exact-delta rescan | B1/B2/B3 `58/73/70`; added `4`, removed `0`, changed `0` |
| Artifact structural/determinism scan | `4/4`; `3/3` byte-identical; forbidden matches `0` |

## 7. 推断

- 两个 compiler 与各自 contract test 形成不可分割的未来迁移单元；分别处理会制造不可验证状态。
- 四项在现有定向、provenance 与 B1 统一矩阵中均通过，且未确认 High，因此 `retain_current_candidate` 比 rewrite/drop 更符合最小变更原则。

最终自审曾发现 risk signal 归属错误：`git_subprocess_wrapper` 被记到 owner compiler，但实际调用位于 review compiler。已做两行最小修正，补充精确回归断言，并重新生成和绑定全部决策工件；未改变四项决策或执行边界。

## 8. 不确定项与剩余风险

- 当前功能树不是 Git checkout，没有 native Git rollback/provenance；isolated Git target 尚未规划或建立。
- 本门禁没有执行四项 retain decisions，也没有验证 forward-port 后的 import、测试或冲突行为。
- 两个 provenance 实现模块分别为 `2212` 与 `911` 行，存在 Medium 可维护性风险；按本批规则未重构。
- B2/B3 仍未获得执行授权；依赖迁移与更广泛测试仍处于后续门禁。
- 数据盘当前显示 `100%`，可用约 `4 GiB`；这是当前最高运行环境风险。本轮未获清理授权，也未执行清理。
- 未访问生产，因此没有本轮生产状态证据；`production_accessed=false` 只证明本门禁边界。

## 9. 下一独立门禁

下一门禁只能是 **isolated Git target planning/readiness**：确定基于固定 canonical HEAD 的隔离 branch/worktree 方案、回滚边界、磁盘预算与验证计划。该门禁仍须单独授权，且不应自动复制或 forward-port 源文件。
