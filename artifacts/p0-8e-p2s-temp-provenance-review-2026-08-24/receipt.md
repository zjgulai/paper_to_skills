# P0-8E P2S Temp Provenance Review Receipt

## 1. 结论

- 本地门禁结果：`PASS_L2_LOCAL_P2S_TEMP_PROVENANCE_REVIEW_ASSESSED`。
- 整体状态：`NO_GO_PENDING_OWNER_CLEANUP_AND_LOCATION_DECISIONS`。
- Review ID：`p2s-temp-provenance-e62b452cf5c6faa8`。
- 本回执只证明 L2 本地、只读、metadata-only provenance 分类；没有删除、移动、修改 temp/cache，没有停止进程、创建 branch/worktree/ref、复制源码、安装依赖、build/deploy、访问生产或扫描 Docker。

## 2. 单一假设与稳定复现

**假设：** 上一门禁的 `27` 个目录根中存在可仅凭纯生成结构和完整 freshness guards 证明范围可重建的输出，同时 evidence/runtime/unknown roots 可被 fail-closed 隔离。

**预测：** 至少一个 root 同时满足 generator-owned output shape、generator 入口绑定、zero Git/venv/evidence markers、zero symlink/owner/device/stat/open findings 和 zero repository reference；任一条件不满足均不能进入 cleanup candidate。

**复现结果：** 预测成立。第一次探针把同前缀普通文件误计入顶层条目，得到 `39`；最小边界修正为 `is_dir && !is_symlink` 后稳定复现 `27` 个目录根，并明确排除 `12` 个普通文件。没有修改被审查对象；结果分类为“改善”。

## 3. 已确认事实

- 上一 inventory 为 `p2s-storage-capacity-2ede0fccfa2307ab`，目录根 `27`、allocated bytes `2725761024`；本轮两次正式扫描仍为 `27` 和 `2725761024`，最终 drift `0`。
- Path-set SHA-256：`36d77152b766a18930f18d5478094fca2da0c3bae5d7c8f612f006eaab0113b3`。
- Generator `paper2skills-skills/playbook-generator/scripts/build_playbook.py` SHA-256：`549804f277c3e327c99aa4c5e4b79254694295bc871694111dfd885efefa4b17`。
- Canonical 仍 exact/clean：HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`、tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`；worktree count `1`，proposed branch/path 均 absent。
- B1/B2/B3 保持 `58/73/70`；相对 frozen `56/71/70` 为 added `4`、removed `0`、changed `0`；current tracked-subset SHA-256 为 `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`。

## 4. 逐根 disposition

| Disposition | Roots | Allocated bytes | 本批处理 |
|---|---:|---:|---|
| `rebuildable_cleanup_candidate` | `13` | `1592164352` | owner review only |
| `preserve_evidence` | `9` | `742760448` | preserve |
| `preserve_active_runtime` | `0` | `0` | preserve |
| `defer_insufficient_evidence` | `5` | `390836224` | defer |

- 13 个 candidates 中，12 个根只有一个 `playbook/` 子目录且含生成标记；1 个根自身为 build output，顶层 21 项与当前 `playbook/` 顶层集合一致。
- 所有 13 个 candidates 均满足 zero repository reference、zero Git/venv/evidence markers、zero symlink/owner/device/stat/open findings；仍统一记录 `owner_decision=null` 和 `cleanup_authorized=false`。
- 9 个 evidence roots 因 candidate/determinism marker 或仓库引用保留；5 个 roots 因 venv/symlink、附加未知对象或非纯生成结构延后。
- 12 个同前缀普通文件不属于本批目录根 scope，未分类、未触碰。

## 5. 容量与位置裁决

- 上一 clean cache candidates：`6130708480` bytes。
- 本轮 P2S generated-output candidates：`1592164352` bytes。
- Combined conditional pool：`7722872832` bytes。
- 以本轮 reference free `4072374272` bytes 计算，理论上可超过 `9320754996` guard `2474492108` bytes；这是理论相加，不是实际 reclaim 或 guard pass。
- Fresh verification set F2 的 3 次 free samples 为 `5209079808 / 5209018368 / 5209022464` bytes，全部未通过 guard；最后 shortfall `4111732532` bytes。
- 推荐位置为 `CANONICAL_PARENT/paper_to_skills-p0-8e-b1-forward-port-91ac6c77`：parent 存在、owner/writable/device guard 通过，target/ref absent。该路径位于两个现有工作目录之外，但仍在同一卷，不能绕过容量门禁。
- `location_owner_decision=null`，`target_creation_authorized=false`。

## 6. 工件与验证

| Artifact | SHA-256 | Candidate / verify |
|---|---|---|
| `p2s-temp-provenance-review.json` | `54190f4621ce26294b0c5d9194261d9db5ddf50609ca35753cc8e8de8ff2f5f5` | byte-identical |
| `p2s-temp-owner-review.csv` | `5008458331b16617f248fef249e46bfda7c67e5de34037847e0b7f1e81d79077` | byte-identical |
| `p2s-temp-provenance-summary.md` | `ac474064e2293f81044af47481e1a80193b3c47eb8d2333418a3a22118d5500a` | byte-identical |

- JSON internal content SHA-256：`c8baa127009bfefa92bde584a223641b54bfb2788d3f7f70157af966aab52bbb`，重算有效。
- Candidate/verify：`3/3` byte-identical；CSV/JSON reconciliation `27/27`；root count 与 bytes 均完整对账。
- Candidate guard replay：`13/13` pass；raw temp basename 泄漏 `0`；绝对本机路径/URL 命中 `0`；mutation flags `18/18 false`。
- Markdown link contract：`1 passed in 0.01s`。

## 7. 下一独立门禁

下一门禁必须取得两个明确 owner decisions，且不得自动执行：

1. 对 13 个 hash-bound candidates 选择 `preserve / approve exact cleanup / defer`；只有批准的 exact allowlist 可进入清理前 freshness recheck。
2. 明确是否采用推荐 repository-external sibling 位置。
3. 如批准 cleanup，按最小批次执行并在每批后稳定复测 `df`；达到 guard 后立即停止，9 个 evidence、5 个 defer、12 个普通文件均不在 allowlist。
4. 只有实际 free space 稳定跨过 guard 后，另行授权 target creation；本门禁不授权删除或 Git mutation。

当前门禁结束时：cleanup `0 bytes`，target creation `false`，production unchanged。
