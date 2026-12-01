# P0-8E Codex Historical Session/State Lifecycle Review Receipt — 2026-09-01

## 结论

- Gate result: `PASS_L2_LOCAL_CODEX_SESSION_STATE_LIFECYCLE_REVIEW_ASSESSED`
- Wider state: `NO_GO_NO_EXECUTABLE_CLEANUP_CANDIDATE_AND_PENDING_EXTERNAL_ARCHIVE_OR_SEPARATE_LIFECYCLE_AUTHORIZATION`
- Evidence grade: `L2-local-read-only-metadata`
- Content read: `false`
- Delete/move/compress: `false/false/false`
- Database read/write: `false/false`
- Cleanup/target creation/forward-port/production mutation: `false/false/false/false`

本门禁按用户精确授权，只对 Codex historical session/state 做 hash-bound 元数据审查。扫描仅使用目录枚举、`lstat`、`statvfs` 与 `lsof` 路径占用；没有打开 JSONL 或 SQLite 内容，没有查询或修改数据库，也没有删除、移动、压缩、停止进程、创建 Git target、forward-port 或触碰生产。

## 冻结分类规则

- 最近 7 天、两轮元数据变化或观察到 open record：`preserve`。
- 满 30 天、两轮稳定、无 open record、owner/device/type/symlink guard 全通过的 JSONL：`archive_candidate`。
- SQLite/state：metadata-only 无法证明生命周期语义；活动项 `preserve`，其余 `unknown`。
- `archive_candidate` 仅表示可提交后续 external-archive owner review，不表示已归档、可删除或已释放容量。
- `cleanup_candidate` 必须有独立的安全生命周期/可重建证据和新的 exact authorization；本门禁预期为 0。

## 双轮结果

| Evidence | Result |
|---|---:|
| queue items | 3,085 |
| session items | 3,055 |
| state items | 30 |
| stable between rounds | 3,085 |
| changed between rounds | 0 |
| observed open items | 41 |
| lsof rounds | 2/2 pass |
| candidate/verify byte identity | 3/3 pass |

### Disposition

| Disposition | Items | Allocated bytes |
|---|---:|---:|
| `archive_candidate` | 2,053 | 18,080,948,224 |
| `preserve` | 1,017 | 15,326,568,448 |
| `unknown` | 15 | 355,909,632 |
| `cleanup_candidate` | 0 | 0 |

`archive_candidate` 中：

- 2026-07：1,895 items / 16,346,578,944 bytes。
- 2026-08：158 items / 1,734,369,280 bytes。

30 个 state 项中，18 个因活动占用等条件保持 `preserve`，12 个因 metadata-only 无法证明数据库生命周期保持 `unknown`；没有 state 项进入 archive 或 cleanup 队列。

## 容量数学

固定 guard 为 `9,320,754,996` bytes。

- 扫描前五个 free-space samples：全部 `2,505,572,352` bytes。
- 扫描后五个 free-space samples：全部 `2,505,101,312` bytes。
- Guard：`0/5`。
- 最新冻结 shortfall：`6,815,653,684` bytes。
- Archive-candidate theoretical bytes：`18,080,948,224`。

理论 archive 候选大于当前 shortfall，但这不是实际 reclaim 证据。Copy-only external archive 不释放本地空间；只有外部副本完整验证后、再次获得 exact source-deletion authorization 并实测 APFS delta，才可能提升容量证据等级。

## 事实、推断与未验证项

### 已确认事实

- 3,085 个 hash-bound 项均在双轮元数据扫描中稳定。
- 41 个 open items 全部被 fail-closed 为 `preserve`。
- 2,053 个旧、稳定、无占用 JSONL 满足 `archive_candidate` 标签条件。
- `cleanup_candidate` 为 0。
- Candidate 与 determinism-verify 的 JSON/CSV/summary 均逐字节一致。
- 所有 queue item 只包含 hash-bound ID、日期分区和聚合元数据；没有 raw session/state basename 或绝对用户路径。

### 合理推断

- 如果 owner 提供合格外部卷，先做 2026-07 copy-only archive 是当前风险最低、容量量级充分的下一路线。
- 仅 2026-07 的理论 allocated bytes 已高于当前 shortfall；不需要把 8 月 session 或 SQLite/state 纳入首批。
- 在没有外部卷的情况下，直接删除历史会话会损失潜在唯一证据，不应执行。

### 未验证项

- 各 session 对应的项目、任务价值和唯一性，因为内容读取被明确禁止。
- Codex app 对历史 JSONL、SQLite 和 WAL/SHM 的引用及恢复契约。
- 外部卷身份、容量、加密、owner 和可写性。
- Copy 后的逐项完整性、source deletion authorization 和实际 APFS reclaim。

## Artifact contract

- Candidate JSON SHA-256: `e49a3108c7759ce5054e35a2dbdfadc9293d548251610536f0eebf1de42f7a66`
- Candidate CSV SHA-256: `42370c44436a8eacac5cc00c1a1681f63341fb4ef2ba90e97cad8dabd242376f`
- Candidate summary SHA-256: `7b0e6ea3a7d9c54c55148fef44538a57f3d11d068b98051d0058b55abe67553e`
- Scanner SHA-256: `7438f8a7d58055c090fe3798af917579fd1c5ba51a0b53abe1ce21d3406f8fbb`
- Unique hash-bound IDs: `3,085/3,085`
- Archive guards: `2,053/2,053 pass`
- State no-archive/no-cleanup contract: `30/30 pass`
- Mutation authorizations: all false
- Absolute-path scan: pass
- Secret-shaped payload scan: pass

## 下一精确门禁

当前未观察到合格外部卷。Owner 如要继续，需先挂载或指定一个可写、独立、可容纳首批 2026-07 archive queue 并留有校验余量的外部卷，然后另行授权：

`Codex 2026-07 hash-bound sessions copy-only external archive preflight and copy`

该后续门禁只允许复制与逐项校验，不允许删除本地 source、移动、压缩、修改 SQLite、创建 target 或生产部署。外部副本验收后，source deletion 仍需再单独授权。
