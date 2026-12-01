# P0-8E Broader Aggregate Capacity Attribution Receipt — 2026-09-01

## 结论

- Gate result: `PASS_L2_LOCAL_BROADER_AGGREGATE_CAPACITY_ATTRIBUTION_ASSESSED`
- Wider state: `NO_GO_CAPACITY_GUARD_FAILED_NO_ELIGIBLE_EXTERNAL_VOLUME_AND_PENDING_EXACT_DATA_LIFECYCLE_DECISION`
- Evidence grade: `L2-local-read-only-metadata`
- Cleanup authorization: `false`
- Target creation authorization: `false`
- Production mutation: `false`

用户已授权执行前序门禁指定的“更宽但仍 aggregate-only 的容量归因”。本轮只读取文件系统元数据与 Git 状态；没有读取文件内容或 secrets，没有扫描 Docker/Containers，没有删除、移动、压缩或停止进程，也没有创建 branch/worktree/ref、forward-port、build、deploy 或访问生产环境。

## 新鲜容量证据

固定 guard 为 `9,320,754,996` bytes。

| Evidence | Round 1 | Round 2 |
|---|---:|---:|
| five-sample pass | 0/5 | 0/5 |
| minimum free bytes | 1,150,947,328 | 1,477,599,232 |
| shortfall bytes | 8,169,807,668 | 7,843,155,764 |

Round 2 的五个样本一致，但仍比 guard 少约 7.30 GiB。容量门禁没有转绿。

## 更宽聚合归因

- `HOME_PROJECT` Round 1 为 `243,704,967,168` bytes；Round 2 达到 75 秒止损并标记 `unknown`。用户项目默认 preserve，不进入 cleanup 候选。
- `HOME_CODEX` 两轮为 `55,548,248,064 -> 55,559,651,328` bytes，增加 `11,403,264` bytes。
- `LIB_APPLICATION_SUPPORT` 两轮为 `20,871,409,664 -> 20,884,447,232` bytes。
- `LIB_CACHES_TOTAL` 两轮为 `5,250,588,672 -> 5,277,679,616` bytes。
- `HOME_NPM_TOTAL`、`HOME_CACHE_TOTAL`、`HOME_LOCAL` 和 `LIB_PNPM_TOTAL` 两轮聚合稳定。
- `SYSTEM_LIBRARY_DATA` 与 `PRIVATE_VAR_FOLDERS` 因权限/`du` error 保持 unknown，没有用 0 代替。

当前未观察到合格外部卷；唯一卷入口解析到当前系统设备，不能作为独立 repository-external target 容量路线。

## Codex 数据分层

- `CODEX_SESSIONS`: `28,411,117,568` bytes，其中 2026-07 约 18.83 GB、2026-08 约 9.55 GB。
- Codex 顶层其他聚合：`25,404,514,304` bytes；其中最大的 hash-bound 目录为 `16,431,927,296` bytes，当前只标为 preserve/unknown。
- 两个最大的顶层 SQLite allocated size 分别为 `3,848,323,072` 和 `1,086,464,000` bytes，均未读取内容，也未被分类为 cleanup candidate。
- 以 mtime `>= 2026-08-24` 聚合，Codex 顶层文件为 `4,984,315,904` bytes，sessions 为 `4,592,959,488` bytes，合计 `9,577,275,392` bytes。
- 10 秒低噪声探针中，近期 session allocated delta 为 `139,264` bytes，free-space delta 为 `-1,523,712` bytes；没有观察到 SQLite allocated-size 变化。

mtime 聚合量级足以覆盖当前 shortfall，因此 Codex operational data 是现有证据中最强的相关 scope；但 mtime 不是旧 allocated-byte baseline，不能把相关性提升为“已证明根因”或“可安全删除”。

## 旧 allowlist 对账

- UV cache 由旧证据 `91,639,808` 增至 `1,000,357,888` bytes，delta `+908,718,080`。
- NPM content-addressed cache 当前为 `198,189,056` bytes。
- 原 `PRIVATE_TMP/p2s-*` directory group 当前为 `0` 个、`0` bytes；整个 `PRIVATE_TMP` 约 `705,978,368` bytes。
- 排除已消失的 private-tmp groups 后，旧 exact cache roots 的净 delta 约 `485,851,136` bytes，远小于当前 shortfall。

因此，旧 cache allowlist 仍不能单独修复 guard。

## Git 边界

- Canonical: clean `main`
- HEAD: `dc4912a065b42eadd36303e9b865de78dba2a47c`
- Tree: `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`
- Worktree count: `1`
- Proposed local/remote ref: absent
- Proposed target: absent

## 事实、推断与未验证项

### 已确认事实

- 两轮容量均为 0/5，target guard 失败。
- 没有合格外部卷。
- Codex sessions 与顶层状态数据是本轮新识别出的最大非项目相关 scope。
- 没有执行任何 cleanup、Git side effect 或生产动作。

### 合理推断

- Codex operational data 与 8 月 24 日之后的容量缺口高度相关。
- 若不提供外部卷，下一项成本最低的证据门禁是对历史 Codex session/state 数据做 hash-bound、metadata-only 生命周期审查。
- 现有已知 rebuildable cache 不能单独覆盖 guard。

### 未验证项

- Codex session/state 的旧 allocated-byte baseline，因此不能证明增长因果。
- 哪些历史 session/state 是唯一证据、仍被 app 引用、可归档或可删除。
- `HOME_PROJECT` 第二轮完整聚合，以及权限受限系统 scope。
- 任何未来动作的实际 APFS reclaim 和稳定性。

## 下一精确门禁

Owner 需二选一：

1. 提供或挂载至少覆盖固定 guard 并留有波动余量的合格外部卷；之后仍需单独裁决 worktree location 和 target creation。
2. 授权 `Codex historical session/state hash-bound metadata-only lifecycle review`，只产生 `preserve / archive_candidate / cleanup_candidate / unknown` 队列；仍不删除、移动、压缩或修改数据库。

在上述选择前，不执行清理、target creation、forward-port 或生产部署。
