# P0-8E Worktree Location / Target Creation Final Preflight Receipt

## 结论

- Gate result：`PASS_L2_LOCAL_WORKTREE_TARGET_PREFLIGHT_ASSESSED`
- Wider status：`NO_GO_CAPACITY_REGRESSION_AND_PENDING_WORKTREE_LOCATION_TARGET_CREATION_AUTHORIZATION`
- Evidence grade：`L2-local-read-only-preflight`
- 根因假设结果：`rejected_by_capacity_regression`
- 本轮分类：`worse_stop_loss_after_two_readonly_reproductions`
- Git/storage side effect：`0` target / `0` branch / `0` ref / `0` cleanup

Repository-external sibling 仍为条件性推荐，但不是已批准位置。两组 fresh capacity reproduction 均失败并持续下降，已触发止损；本批未创建 isolated target，也未进入 forward-port。

## 单一假设与同路复现

**假设：** primary npm cache 容量治理后，isolated target 的技术前置条件仍全部满足，只剩 location owner decision 和 target creation authorization。

**预测：** canonical/path/ref/source/capacity 全部通过，authorization 保持 false，Git mutation 为 0。

**相同复现：** functional Git → canonical branch/HEAD/tree/status/worktree → proposed ref/path/parent → 连续 5 个 capacity samples → B1/B2/B3 manifest/source hashes。

**实际结果：** Git、path/ref、source binding 全部 exact；capacity 两轮均为 `0/5`。假设被证伪。

## 两轮止损记录

### Round 1

- 容量/Git 修改：无；仅创建治理 plan 并运行只读探针。
- Samples：`6627848192 / 6627926016 / 6627909632 / 6627909632 / 6627909632` bytes。
- Minimum：`6627848192` bytes；相对 guard shortfall `2692906804` bytes。
- 相对上一已保存 postcheck minimum `10700648448`：回退 `4072800256` bytes。
- 结果：`worse`。

### Round 2

- 容量/Git 修改：无；仅写入本地 evidence/docs 后运行相同只读复验。
- Samples：`4552708096 / 4551163904 / 4550483968 / 4543115264 / 4536696832` bytes。
- Minimum：`4536696832` bytes；相对 guard shortfall `4784058164` bytes。
- 相对 Round 1 minimum：再回退 `2091151360` bytes；相对上一 postcheck 累计回退 `6163951616` bytes。
- 结果：`worse`；stop-loss active，不运行第三次 probe/修改。

## 日志、报错与已排除原因

- 系统 Python 的 pytest 启动失败：`/opt/homebrew/opt/python@3.12/bin/python3.12: No module named pytest`。仓库 `.venv/bin/python`、`venv/bin/python`、`.venv/bin/pytest`、`venv/bin/pytest` 均不存在；未安装依赖。
- 同一 Markdown contract 直接用标准库 `unittest` 执行：`Ran 1 test in 0.002s`，`OK`。
- Primary npm cache allocated bytes 仍为 `0`：排除 `.npm/_cacache` 回长解释。
- Canonical 仍为 clean `main`，HEAD/tree exact，worktree count `1`：排除 canonical Git 漂移。
- Proposed local/remote tracking ref 与 target path 仍不存在：排除已发生隐式 target/ref side effect。
- B1/B2/B3 仍为 `58/73/70`，added `4`、removed `0`、changed `0`，tracked SHA-256 `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`：排除 source universe 漂移。
- 当前仍未偏离原问题：容量 regression 直接阻断 isolated target creation；没有转入无关代码重构。

## 最多三个剩余假设

1. 有并发、非本项目的 volume writer 在两轮之间持续分配空间。
2. APFS volume-level snapshot、deleted-open allocation 或系统 accounting 发生了新的大幅变化。
3. 先前识别的 P2S generated outputs、其他可重建 cache 或临时运行产物发生了重新生成/增长。

以上均为未验证假设，本批未选择其一，也未扩大扫描。

## 下一步最小诊断动作

待 owner 确认后，仅执行一个 bounded、metadata-only 的 capacity regression delta inventory：沿用固定 `9320754996` byte guard，对既有 exact allowlist 与 volume-level aggregate 做前后差分和短时增长观测；不删除、不停止进程、不读 secrets、不扫 Docker、不创建 Git target。该 gate 只允许一个新根因假设；若仍不能解释足量差额，直接回执并停止。

## 工件与验证

| Evidence | Result |
|---|---|
| Candidate/verify byte identity | `3/3` pass |
| JSON artifact SHA-256 | `5ab7cf541d5306be3909ccebf3739b861897e994d182130a68fc07a45160ccc5` |
| TODO CSV SHA-256 | `4e2bc3d55e23b47e7c10b98e5619ac5f2030931062090490b6d93e6438bb128f` |
| Summary Markdown SHA-256 | `edd90cae8e3e7be2cbe8a48622ccbab31522cb08576942e7244d172ad9794f67` |
| Artifact contract | pass |
| TODO rows | `7/7` |
| Mutation flags | `10/10 false` |
| Forbidden secret patterns | `0` |
| Markdown link contract | `1` unittest pass |
| Final manifest replay | `58/73/70`, tracked SHA exact |

## 明确边界

- `location_owner_decision=null`
- `target_creation_authorized=false`
- `branch_created=false`
- `worktree_created=false`
- `ref_created=false`
- `forward_port_performed=false`
- `build_performed=false`
- `deploy_performed=false`
- `database_mutated=false`
- `production_accessed=false`
- `secrets_read=false`
