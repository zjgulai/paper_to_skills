# W0-C Capacity Route Decision Summary

## 结论

- Gate result：`PASS_L2_LOCAL_W0_CAPACITY_ROUTE_DECISION_RECORDED`
- Wider W0 state：`NO_GO_W0_CAPACITY_NOT_GREEN_EXTERNAL_DEVICE_NOT_VISIBLE`
- Capacity guard：`9,320,754,996` bytes
- Local result：`0/5`；minimum free `6,669,250,560` bytes；minimum shortfall `2,651,504,436` bytes
- External discovery：连续 5 轮 `diskutil external` / `external physical` 均为 `0 / 0`
- Eligible external worktree volume：`0`
- Recommendation count：`1`

## 唯一推荐路线

`RECONNECT_OR_PROVISION_MACOS_VISIBLE_EXTERNAL_PHYSICAL_VOLUME_THEN_RUN_SEPARATELY_AUTHORIZED_EXTERNAL_WORKTREE_CAPACITY_AND_WRITE_PREFLIGHT`

先让 macOS 的 `diskutil` 和 mount surface 同时识别一个独立外部物理卷，再对该精确卷执行新的、单独授权的 external-worktree capacity/write preflight。后续 preflight 至少要证明：非 symlink 真实挂载、与项目设备独立、同设备连续 5 个 free-space 样本全部达到固定 guard、单个 bounded sentinel 可创建并删除、owner 明确选择 exact target root。

该推荐只是一条容量治理路线，不是 Git target 选择或创建授权。

## 已确认事实

- 功能目录与 canonical checkout 位于同一内部 APFS 设备。
- 五个间隔约一秒的本地样本均低于固定 guard；`statvfs` 与 `df -kP` 为 `5/5` 一致。
- `VOLUME_ROOT` 仅有一个脱敏后的 symlink 入口；其解析目标与项目同设备，不是合格 external target。
- 当前系统没有报告 external physical disk，因此不能把先前“外部卷已挂载”的用户描述当作当前设备证据。
- 没有创建 writable sentinel，没有 mount/unmount，也没有执行任何容量或数据 mutation。

## 合理推断

- 当前不能放行 local canonical topic branch：它的 frozen capacity prerequisite 为 `5/5`，而实测为 `0/5`。
- 外部物理卷路线是唯一推荐的非破坏性路线：它不依赖 cleanup、source deletion 或降低 guard，并提供比直接切 canonical checkout 更好的目标隔离。
- copy-only archive 的 20 GiB policy 与 external worktree capacity gate 是两条不同链路，本裁决没有复用或恢复 archive 授权。

## 未验证项

- 先前描述的外部卷为什么未出现在当前 `diskutil` 与 mount surface。
- 未来外部卷的实际写入、sentinel 删除、filesystem durability、encryption 与 target collision。
- APFS 可用空间未来是否稳定。
- owner 是否会选择推荐路线及 exact external target root。

## 未执行边界

`cleanup/delete/move/archive/source copy/Git target/Host/database/commit/Provider/Feishu/deployment = false`
