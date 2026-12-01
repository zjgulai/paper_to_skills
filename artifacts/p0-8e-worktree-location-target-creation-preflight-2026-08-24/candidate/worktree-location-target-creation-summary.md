# Worktree Location and Target Creation Final Preflight

## 结论

本轮不能创建 isolated Git target。repository-external sibling 仍是长期维护成本最低的条件性推荐，但两组 fresh capacity guard 均为 `0/5`：第一组最低 free `6627848192` bytes，复验进一步降至 `4536696832` bytes，最新短缺 `4784058164` bytes；同时位置 owner decision 和 target creation authorization 仍为空。总体状态为 `NO_GO_CAPACITY_REGRESSION_AND_PENDING_WORKTREE_LOCATION_TARGET_CREATION_AUTHORIZATION`，并已按两轮止损规则停止。

## 已确认事实

- 功能树仍非 Git repository。
- Canonical 为 clean `main`，HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`、tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247` exact，worktree count `1`。
- Proposed branch 格式有效；local/remote tracking ref、target path 均不存在；external parent owner/writable/device guards 通过。
- 第一组 5 个 capacity samples 全部低于 `9320754996` byte guard；复验仍为 `0/5`，最低 free 进一步降至 `4536696832` bytes。两组最低值之间回退 `2091151360` bytes，相较已保存的上一 postcheck 最低值累计回退 `6163951616` bytes。
- `HOME/.npm/_cacache` allocated bytes 仍为 `0`，所以当前容量回退不是该 cache 回长。
- B1/B2/B3 仍为 `58/73/70`，相对 frozen added `4`、removed `0`、changed `0`，tracked SHA-256 exact。
- Branch/worktree/ref/forward-port/build/deploy/database/production/secrets side effect 全为 false。

## 合理推断

- External sibling 仍优于 canonical direct：它不改变用户的 canonical 工作状态，也不把 Git 元数据塞回 non-Git 功能树。
- Project-local `.worktrees` 当前 absent 且 unignored；采用它会新增 canonical 治理改动，因此维护成本高于 external sibling。
- 当前不能再沿用“容量已经解决”的结论；必须把容量新鲜度重新列为 target creation 前置门禁。

## 未验证项

- 至少 `6163951616` byte free-space 回退由哪个 bounded storage consumer 引起；本轮未扩大扫描，也未提出第二根因假设。
- 哪个 exact、可重建且足量的对象可恢复 guard；13 个 P2S generated-output candidates 仍未获删除授权。
- Owner 是否选择 external sibling，以及是否授权执行唯一的 `git worktree add` side effect。

## 位置方案

| 方案 | 结论 | 维护影响 |
|---|---|---|
| Repository-external sibling | 条件性推荐 | 保持功能树 non-Git、canonical main 不变；仍需容量转绿与明确授权 |
| Canonical checkout direct | 不推荐 | 改变用户 canonical 工作状态，削弱隔离与回滚边界 |
| Project-local `.worktrees` | 不推荐 | 当前 absent/unignored，需要新增控制目录或修改 ignore policy |

## 下一最小动作

两轮同路复现均失败且没有执行容量修改，已触发止损。下一动作需 owner 先确认：执行一个 bounded、metadata-only 的 capacity regression delta inventory，只聚合定位 postcheck 后至少 `6.16 GB` 的空间回退，不删除、不读 secrets、不扫 Docker。得到足量 exact candidate 后，再单独请求 destructive remediation 授权；容量 `5/5` 转绿后，才进入位置裁决与 target creation 授权。
