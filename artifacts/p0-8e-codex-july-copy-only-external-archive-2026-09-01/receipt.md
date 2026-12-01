# P0-8E Codex 2026-07 Copy-only External Archive Preflight Receipt — 2026-09-01

## 结论

- Gate result: `BLOCKED_L2_EXTERNAL_ARCHIVE_PREFLIGHT_NO_ELIGIBLE_VOLUME`
- Wider state: `NO_GO_EXTERNAL_ARCHIVE_COPY_NOT_STARTED_AND_LOCAL_SOURCE_UNCHANGED`
- Evidence grade: `L2-local-read-only-preflight`
- Copy attempted: `false`
- Local source mutation: `false`
- Delete/move/compress: `false/false/false`
- SQLite/Git/production mutation: `false/false/false`

用户已授权 2026-07 hash-bound sessions 的 copy-only external archive preflight and copy。当前 preflight 未发现任何合格独立外部卷，因此 fail closed，复制阶段没有启动。

## Source allowlist 新鲜度

| Guard | Result |
|---|---:|
| Frozen items | 1,895 |
| Current matches | 1,895 |
| Missing | 0 |
| Metadata drift | 0 |
| Open items | 0 |
| `lsof` status | pass |
| Logical bytes | 16,342,593,037 |
| Allocated bytes | 16,346,578,944 |

- Item-ID set SHA-256: `7d2c3f4372a348638c0ba9c09c47288a86665c2cd9e6536ae2b9fbbf129858cc`
- Metadata binding SHA-256: `c2746bde42049b22b0d2bb715e8a78ec8cd58d2f66b9d4148f388a669b11fb92`
- Lifecycle JSON source SHA-256: `e49a3108c7759ce5054e35a2dbdfadc9293d548251610536f0eebf1de42f7a66`
- Lifecycle CSV source SHA-256: `42370c44436a8eacac5cc00c1a1681f63341fb4ef2ba90e97cad8dabd242376f`

Source allowlist 当前 exact、稳定、无活动占用；这只证明 copy preflight 的 source 端仍可复现，不证明 destination 已就绪。

## External volume preflight

冻结 destination policy：

- 必须是独立设备与真实 mount point。
- 不允许 symlink。
- 必须可写。
- 可用空间至少 `21,474,836,480` bytes（20 GiB）。
- Proposed archive basename：`codex-session-archive-2026-07-7d2c3f4372a3`。
- Destination 已存在时 fail closed，不覆盖、不合并。

当前 `/Volumes` 只观察到 1 个脱敏入口：

- symlink：true
- real mount：false
- 与项目同设备：true
- writable：false
- 可用空间：`2,300,887,040` bytes

Eligible external volume count：`0`。

## 实际执行

- Destination directory created：false
- Copy command executed：false
- Copied items：0
- Copied bytes：0
- Verification executed：false
- Local source deleted/moved/compressed：false
- SQLite modified：false
- Git target/branch/ref created：false
- Production accessed or mutated：false

## 事实、推断与未验证项

### 已确认事实

- 2026-07 的 1,895 项 source allowlist 仍与上一回执完全一致。
- 当前没有合格外部归档卷。
- 没有发生 copy 或任何 source side effect。

### 合理推断

- 阻塞条件只在 destination 侧；source allowlist 本轮没有漂移。
- 挂载一个至少 20 GiB 可用的独立可写卷后，可以重跑同一 preflight，而无需扩大 source scope。

### 未验证项

- 外部卷身份、owner、文件系统、加密、耐久性和实际可用容量。
- Proposed destination 的 symlink/device/owner/碰撞与 writable sentinel。
- Copy 后 1,895 项完整性和外部 allocated-byte 结果。

## 恢复条件

挂载外部卷后回复：

`外部卷已挂载，继续执行已授权的 Codex 2026-07 copy-only external archive gate。`

恢复时必须重新运行 volume/source/target freshness guards。即使复制和校验成功，也不删除本地 source；本地 source deletion 仍需另一个独立授权。
