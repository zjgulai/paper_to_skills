# P0-8E Primary NPM Cache Capacity Remediation Receipt

## 1. 结论

- 本地门禁结果：`PASS_L4_LOCAL_PRIMARY_NPM_CACHE_CAPACITY_REMEDIATED`。
- 整体状态：`NO_GO_PENDING_WORKTREE_LOCATION_AND_TARGET_CREATION_AUTHORIZATION`。
- 单一根因假设成立：只清空已验证可重建的 primary npm content-addressed cache，即可使 isolated-target capacity guard 稳定转绿。
- 本回执只证明用户已授权的本地副作用及其 postcheck；production unchanged，Git target/ref 未创建。

## 2. 修改与边界

- 唯一修改对象：`HOME/.npm/_cacache` 的子项；根目录保留。
- 唯一 destructive command 调用 `1` 次，return code `0`，stdout/stderr 均为空；删除子项 `18377`。
- Target allocated bytes：`5565665280 -> 0`，实际释放目标分配块 `5565665280` bytes。
- 根目录 binding SHA-256 保持 `0c40a1ffa2bbe581719f8fdeba7dbe7d2fe30027c592a19ae6ee15a41e6920f6`；postcheck 子项 `0`、open records `0`、active npm/npx `0`。
- 第二个 destructive command 调用 `0`；未触碰 `.npm/_npx`、其他缓存、P2S temp、进程、依赖、Git、Docker、secrets 或生产。
- 该缓存不可原地恢复；后续 npm 会按需重新下载内容。

## 3. 单一假设与相同复现

**假设：** primary npm cache 是足以单独修复容量 NO-GO 的最小可重建对象。

**修改前稳定复现：** 三个 baseline free samples 为 `5199228928 / 5199355904 / 5199323136` bytes，均低于 `9320754996` guard；target 为 `5565665280` bytes、`18377` 个待删除子项。

**Round 1 结果：** freshness guards 全部通过后执行一次精确删除；五个相同 postcheck samples 为 `10700648448 / 10701041664 / 10700955648 / 10700955648 / 10700849152` bytes，`5/5` 通过。最低 free 为 `10700648448` bytes，最低 margin 为 `1379893452` bytes，结果分类为“改善并解决”。

## 4. 范围哨兵

- `.npm` 非 target siblings：`6`，metadata SHA-256 保持 `62e958ba067cb15be328a5fbcb3dca886fbeb7fce7905bd67cfd5eecca1b493d`。
- P2S temp：`27` directory roots、`12` 同前缀普通文件、`2725761024` allocated bytes，path-set SHA-256 保持 `36d77152b766a18930f18d5478094fca2da0c3bae5d7c8f612f006eaab0113b3`。
- Canonical：HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`、tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`、clean、worktree count `1`。
- Proposed branch 的 local/remote refs 和 repository-external sibling target 均 absent。
- B1/B2/B3：`58/73/70`，相对 frozen delta `4/0/0`，tracked SHA-256 `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`。

## 5. 工件与验证

| Artifact | SHA-256 | Evidence |
|---|---|---|
| `preflight/primary-npm-cache-preflight.json` | `5d58be2bb419579c8faab14f5dd2c66d8560eded9b8abaf9e6d9753452d91563` | L2 local read-only preflight |
| `postcheck/primary-npm-cache-postcheck.json` | `d2ebd751259f432a25dd31c69f97cf0213348f686eed0f3ffbd236db01a24b7a` | L4 authorized local side effect postcheck |

- Artifact contract：pass；capacity samples `5/5`；destructive commands `1`，second destructive commands `0`。
- Markdown link contract：`1 passed in 0.01s`。
- B1/B2/B3 fresh replay：counts `58/73/70`、delta `4/0/0`、tracked SHA exact。
- Full pytest：`373` collected，完整运行 exit `0`；进度显示 `1` skipped、无 failure。
- Final document contract：`14/14` line-anchored plan checkboxes complete，forbidden scan pass。第一次补充验证错误地用全文字符串统计，命中反引号内的 `` `- [ ]` `` 示例并失败；单一假设确认后只修正验证器为行首匹配，同一路径由失败转为通过，项目文件没有因此修改。

## 6. 剩余门禁

- 容量 blocker 已关闭，但 free space 会随系统活动和 npm cache 重建而变化；target creation 前必须重跑同一 guard。
- 13 个 P2S generated-output candidates 仍为 `cleanup_authorized=false`；由于当前容量已经通过，它们不再是 target creation 的容量前置条件，继续保留到独立 owner decision。
- `location_owner_decision` 与 `target_creation_authorized` 仍未给出；不得从本回执推导出创建 branch/worktree/ref、forward-port、commit、push、PR、build、deploy 或生产变更权限。

本门禁结束时：capacity guard `5/5 pass`，target creation `false`，production unchanged。
