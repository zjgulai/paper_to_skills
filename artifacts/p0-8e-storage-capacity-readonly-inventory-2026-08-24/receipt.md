# P0-8E Storage Capacity Read-only Inventory Receipt

## 1. 结论

- 本地门禁结果：`PASS_L2_LOCAL_STORAGE_CAPACITY_READONLY_INVENTORY_ASSESSED`。
- 整体状态：`NO_GO_PENDING_CAPACITY_STABILIZATION_CLEANUP_AND_WORKTREE_LOCATION_DECISIONS`。
- Inventory ID：`p2s-storage-capacity-2ede0fccfa2307ab`。
- 本回执只证明 L2 本地、只读、聚合元数据盘点；没有删除、移动、停止进程、创建 branch/worktree/ref、复制源码、安装依赖、访问生产或扫描 Docker。

## 2. 已确认事实

- Isolated target 的最低 free-space guard 保持 `9320754996` bytes。
- Canonical 仍 exact/clean：HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`、tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`；worktree count `1`，target 不存在。
- B1/B2/B3 保持 `58/73/70`，相对冻结队列 added `4`、removed `0`、changed `0`；tracked-subset SHA-256 为 `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`。
- Free space 在同一门禁内出现大幅波动，但所有样本都低于 guard：

| Sample | Free bytes | Guard result |
|---|---:|---|
| Initial | `4274810880` | blocked |
| Mid-probe | `1967267840` | blocked |
| Stable 1 | `1130307584` | blocked |
| Stable 2 | `1124241408` | blocked |
| Stable 3 / artifact freeze | `1124495360` | blocked |
| Final verification | `4863725568` | blocked |

- `Library/Caches` 总扫描有 `9` 个 `Operation not permitted`，这是 coverage gap，不是零占用。

## 3. Conditional cleanup candidates

以下只是 owner decision 候选，`deletion_authorized=false`：

| Priority | Logical path | Allocated bytes | Fresh guards |
|---|---|---:|---|
| Primary | `HOME/.npm/_cacache` | `5565665280` | `18377` entries；symlink/owner/device/error/open-file 均 `0` |
| Secondary | `HOME/Library/Caches/go-build` | `155537408` | tree/lsof pass |
| Secondary | `HOME/Library/Caches/Homebrew` | `104034304` | tree/lsof pass |
| Secondary | `HOME/.cargo/registry` | `100409344` | tree/lsof pass |
| Secondary | `HOME/go/pkg/mod` | `59682816` | tree/lsof pass |
| Secondary | `HOME/Library/Caches/pip` | `21491712` | tree/lsof pass |
| Secondary | `HOME/.cache/node` | `123887616` | tree/lsof pass |

Primary + secondary 合计 `6130708480` bytes。按 artifact 低点快照，理论释放后仍短缺 `2065551156` bytes；按 final verification 快照则理论上可越过 guard。两者矛盾说明不能用单次理论相加授权 target creation，必须以实际清理后的 stable `df` 为准。

这些路径没有同卷可恢复回滚：永久清理后只能重新下载或重建。因此即使 owner 批准，也必须按 primary → postcheck → 必要时 exact secondary 的顺序执行；达到 guard 后立即停止。

## 4. Blocked / preserved surfaces

| Surface | Evidence | Disposition |
|---|---|---|
| `HOME/.npm/_npx` | `2382102528` bytes；`76` symlink；`1` open record | blocked |
| `HOME/.cache/opencode` | `483782656` bytes；`25` symlink；`2` active processes | blocked |
| `HOME/.cache/uv` | `38` symlink | blocked |
| `HOME/.cache/huggingface` | `11` symlink | blocked |
| `HOME/Library/pnpm/store/v3` | `795893760` bytes；tree/lsof pass，但 active store version 未验证 | deferred |
| `HOME/.cache/codex-runtimes` | `1851277312` bytes；当前 Agent runtime surface | preserve |
| `PRIVATE_TMP/name_sha256:4a1046f3...29830` | `4762939392` bytes；dirty Git，`21` tracked modified、`31` untracked、`1` remote | preserve important |

Docker、Containers、数据库、credentials、用户文档和项目源码不在候选集合内。

## 5. `/private/tmp` project-related queue

- `/private/tmp` 总 allocated size：`7852855296` bytes。
- `27` 个 hash-bound `p2s-*` roots：`2725761024` bytes。
- Marker aggregation：`14` build roots、`2` venv roots、`0` Git roots。
- mtime range：`2026-08-20T16:35:27.614042+00:00` 至 `2026-08-23T15:14:36.297548+00:00`。

这些 roots 可能包含可再生 build、测试 runtime、原字节备份或唯一审计证据。当前没有逐项 source binding、copy uniqueness、restore dependency 或 owner decision，因此全部保持 review-only，不清理。

## 6. 两轮诊断与止损

### Round 1

假设：标准可重建缓存足以覆盖 guard。

结果：初始样本理论 margin 约 `1.01 GiB`，相同 guard 在低点复测变成 `2065551156` bytes shortfall，分类为“变差”。修改轮次 `0`。

### Round 2

假设：活动 writer、deleted-open 或 local snapshot 足以解释波动。

结果：snapshot count `0`；deleted-open 为 `451` records、`121` unique files、unique logical size `377455840` bytes；5 秒 writable growth `22208` bytes。未解释全部 free-space loss，分类为“无解决”。修改轮次 `0`。

按用户止损规则，停止第三轮扩大扫描。未扫描用户数据、Docker、数据库或系统目录。剩余假设最多三个：writer 在采样前已结束；APFS/system accounting 在可见 snapshot 外变化；授权范围外数据增长。

## 7. 工件与验证

| Artifact | SHA-256 | Candidate / verify |
|---|---|---|
| `storage-capacity-inventory.json` | `642a27812a3d535fc5e70b0d6670eee83848fb3229dc7fe4d12aea979a80092c` | byte-identical |
| `storage-capacity-cleanup-allowlist.csv` | `6d78341b0447aee9accc8cc986a6fff7336dbcd7df343b36dc4a80b65dca8a43` | byte-identical |
| `storage-capacity-summary.md` | `930f9eb32553bc72be6337cb33a6aac5245aa640316b209a6b114aba173a7884` | byte-identical |

- Internal content SHA-256：`a56296dc777368731fc9be26c18436e84efe027b6822b954405c1e621d80af67`。
- Candidate/verify：`3/3` byte-identical；CSV reconciliation `15/15`。
- Forbidden absolute path/URL/raw-content scan：`0`。
- Mutation policy：`18/18 false`。
- Markdown link contract：`1 passed in 0.02s`。

## 8. 下一独立门禁

下一门禁推荐为 **hash-bound `p2s-*` temp provenance review + repository-external sibling location owner decision**：

1. 对 `27` 个 roots 逐项记录 size、marker、owner/device/symlink/lsof、Git、source binding、unique backup/evidence 与 rebuild command provenance；仍不删除。
2. Owner 对每项裁决 `preserve / rebuildable_cleanup_candidate / move_to_external_volume / defer`。
3. Owner 明确是否选择 external sibling `paper_to_skills-p0-8e-b1-forward-port-91ac6c77`。
4. 只有 owner 另行批准 exact cleanup allowlist 后，才可优先清理 `.npm/_cacache` 并立刻 postcheck；不得自动触碰 blocked 或 preserved surfaces。
5. 实际 free space 稳定跨过 `9320754996` guard 后，target creation 仍需另一个独立授权。

当前门禁结束时：cleanup `0 bytes`，target creation `false`，production unchanged。
