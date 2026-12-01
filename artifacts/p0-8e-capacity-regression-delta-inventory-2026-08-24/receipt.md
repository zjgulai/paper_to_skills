# P0-8E Capacity Regression Delta Inventory Receipt — 2026-08-24

## 结论

- Gate result: `PASS_L2_LOCAL_CAPACITY_REGRESSION_DELTA_INVENTORY_ASSESSED`
- Wider state: `NO_GO_CAPACITY_SOURCE_UNEXPLAINED_AND_PENDING_LOCATION_TARGET_AUTHORIZATION`
- Evidence grade: `L2-local-read-only-metadata`
- Single hypothesis result: `rejected_insufficient_bounded_positive_delta`
- Current action boundary: cleanup `false`; location owner decision `null`; target creation `false`

此前登记的 exact 15 bounded surfaces 不能解释当前容量回退。两轮相同 scanner 均只观察到 24,576 bytes positive delta，而 capacity guard shortfall 约为 3.01 GB。未执行第三次扫描、第二假设、清理、Git target 或任何外部/生产操作。

## 当前错误与稳定复现步骤

### 当前错误

最新 target preflight 的 five-sample free-space guard 已由此前 postcleanup 通过回退为 `0/5`。本门禁启动时固定 guard 为 `9320754996` bytes，并将问题限定为：此前登记的 15 个 logical surfaces 是否有足够 positive allocated-byte delta 覆盖当前 shortfall。

### 单一根因假设

`exact 15 bounded surfaces 的 positive allocated-byte deltas 足以覆盖本轮 capacity shortfall`。

预测要求两轮均满足：

1. 解析相同 15 个 logical items；
2. root/P2S/Git/target identity 无漂移；
3. positive delta total 不小于各轮 `guard - minimum_free`。

### 相同复现步骤

每轮依固定顺序采集：

1. 5 个 free-space samples；
2. 15-item allocated bytes、root guards 和 aggregate open-record count；
3. hash-bound dirty root 与 P2S 27-root identity；
4. `PRIVATE_TMP` aggregate、local snapshots 和 deleted-open aggregate；
5. canonical Git、target path 与 local/remote ref boundary。

两轮使用同一 scanner、逻辑映射、排序与 timeout。扫描为 metadata-only，不读取文件内容、不输出 raw temp basename。

## 两轮结果

| Evidence | Round 1 | Round 2 |
|---|---:|---:|
| minimum free bytes | 6,311,116,800 | 6,311,661,568 |
| guard shortfall bytes | 3,009,638,196 | 3,009,093,428 |
| positive bounded delta bytes | 24,576 | 24,576 |
| positive delta coverage | 0.00000817 | 0.00000817 |
| exact item identity | pass | pass |
| P2S root identity | 27/27 pass | 27/27 pass |
| canonical/target boundary | pass | pass |
| local snapshots | 0 | 0 |
| deleted-open logical aggregate | 622,794,873 | 622,794,873 |

- 14/15 item deltas为 0。
- 唯一 positive delta 为 blocked OpenCode cache：`+24576` bytes。
- `PRIVATE_TMP` aggregate 相对旧 inventory 增长 92,483,584 bytes，但与 exact roots 重叠，只作诊断，不计入 item delta 合计。
- deleted-open logical aggregate 相对旧 inventory 增长 245,339,033 bytes；它不是 allocated reclaim 证据，不用于容量通过判断。
- 两轮 minimum free 相差 `+544768` bytes，item/P2S/volume diagnostics 稳定，因此分类为 `no_change_hypothesis_rejected`。

## 分类器最小修正

首次 verdict classifier 将包含整数 `canonical_worktree_count=1` 的 boundary map 统一用 `value is True` 判断，误报 `worse_identity_or_boundary_drift`。

唯一修正是：七个 boolean boundary 显式为 true，并单独要求 worktree count 等于 1。修正只复用已冻结 evidence，没有重新扫盘；分类器结果从误报改善为正确的 `no_change_hypothesis_rejected`。该分类器问题已解决，不构成第三轮容量扫描。

## 已知安全池核算

- six conditional secondary caches: `565043200` bytes
- thirteen P2S generated candidates: `1592164352` bytes
- combined: `2157207552` bytes
- Round 2 执行后理论剩余 shortfall: `851885876` bytes

即使未来另行授权上述全部 cleanup，当前已知安全池仍不足以通过 guard。因此本门禁不建议、也不授权清理。

## 确认事实、推断与未验证项

### 已确认事实

- exact 15 item identity、allocated size、P2S identity 和 Git/target boundary 在两轮间稳定。
- exact 15 surfaces 的 positive delta 不足以覆盖任一轮 shortfall。
- candidate 与 determinism-verify 三个 artifact 均逐字节一致。
- branch/worktree/ref/forward-port/build/deploy/database/production/secret/Docker/cleanup mutation 均为 false。

### 合理推断

- 当前约 3.01 GB 缺口主要位于 exact 15 surfaces 之外，或来自这些 root delta 无法归属的 filesystem/process accounting。
- 直接执行现有 conditional cleanup 只会消耗授权与可回滚空间，仍不能使 target gate 转绿。

### 未验证项

1. exact 15 surfaces 之外的 allocated growth 位于哪个 aggregate volume scope；
2. APFS 或 deleted-open accounting 是否贡献可实际回收的 allocated bytes；
3. 是否有 allowlist 外的短生命周期 writer 造成阶段间回退。

## Artifact contract

- `capacity-regression-delta-inventory.json`: SHA-256 `411993868f2306945b226e1154a539257dc8024d06ed5eff52a1c7921a11f1fa`
- `capacity-regression-delta-todo.csv`: SHA-256 `a3dcc10b0b8dff3702dafbca6b4886e61a3c56ad620e8c827ecc5219fdbe4073`
- `capacity-regression-delta-summary.md`: SHA-256 `06bbb36556aff5f4cb803dad178bb75cd9e1852ddff793a65003aba129af07ca`
- candidate/verify byte identity: `3/3 pass`
- JSON contract: `2 rounds / 15 items / mutation flags all false`
- CSV contract: `6 rows / mutation_authorized all false`
- forbidden absolute-user-path, secret-shaped payload and raw `/private/tmp` basename scans: pass

## 验证结果

- Focused Markdown contract: `Ran 1 test in 0.016s — OK`
- Canonical: clean `main`, exact HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`, exact tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`, one worktree
- Proposed local ref: absent
- Proposed remote ref: absent
- Proposed target path: absent
- Plan completion self-check first used an incorrect substring/count assertion (`15`) and failed; diagnosis showed the header contains the literal checkbox example while the executable checklist has `17` items. The corrected anchored check passes `17/17`; no project file was changed to manufacture the pass.
- A combined final forbidden-pattern command first failed at shell parsing with `unmatched \"`; splitting the same scope into fixed absolute/raw-temp and secret-shaped scans produced zero matches. No artifact was changed to manufacture the pass.
- Full content-hashing manifest: intentionally not rerun because this gate forbids a self-perturbing broad scan

## 下一最小门禁

Owner 需独立授权“更宽但仍 aggregate-only 的 volume attribution allowlist”。该门禁仍须禁止删除、内容读取、Docker、秘密、Git target、依赖安装、数据库、部署和生产访问。

若不扩大诊断范围，替代路线是由 owner 提供满足 guard 的 eligible external volume。worktree location 与 target creation 仍是其后的两个独立授权。
