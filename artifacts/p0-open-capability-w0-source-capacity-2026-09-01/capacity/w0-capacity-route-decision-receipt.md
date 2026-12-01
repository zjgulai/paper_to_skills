# Open Capability Platform W0-C Capacity Route Read-Only Decision Receipt — 2026-09-02

## 结论

- Gate result：`PASS_L2_LOCAL_W0_CAPACITY_ROUTE_DECISION_RECORDED`
- Wider W0 state：`NO_GO_W0_CAPACITY_NOT_GREEN_EXTERNAL_DEVICE_NOT_VISIBLE`
- Decision ID：`p2s-open-w0-capacity-route-3713bf5b0c7b7262`
- Decision content SHA-256：`1a7549e87a7381e4f2e8b7ec737cb8af3fe9a0f23b84355db83edc32da1d18b7`
- Evidence grade：`L2-local-read-only-metadata-plus-owner-authorized-project-evidence-write`
- Capacity green：`false`
- Recommendation count：`1`
- 定性把握：`高`；依据是两组同设备五样本、10 轮 `diskutil` external-physical discovery、双探针一致性及 canonical identity postcheck。

本门禁完成的是“只读刷新并记录唯一路线”，不是“容量已经转绿”。当前不能进行 W0-D Git target creation，更不能据此声称可部署生产。

## 授权绑定

- Instruction SHA-256：`3713bf5b0c7b7262777579e1c54b77ee842bdefadefecbf9fe33c60e6e7c88b1`
- Authorized scope SHA-256：`fc2887c1f6a8b59796eca5517c7b0f056e414e8235d2fa91aeb8fbf18de32c9f`
- 允许：本地与当前挂载外部卷的容量/设备/路径 metadata-only 读取；项目内 capacity decision evidence 与对应计划状态 metadata 写入。
- 不允许：cleanup、delete、move、archive、source copy、Git target、Host、数据库、commit、Provider、飞书、部署。

## Primary capacity snapshot

固定 guard：`9,320,754,996` bytes。

| Sample | Free bytes | Guard |
|---:|---:|---|
| 1 | 6,669,254,656 | fail |
| 2 | 6,669,250,560 | fail |
| 3 | 6,669,586,432 | fail |
| 4 | 6,669,541,376 | fail |
| 5 | 6,669,520,896 | fail |

- Pass count：`0/5`
- Same device：`true`
- `statvfs` / `df -kP` exact matches：`5/5`
- Minimum free：`6,669,250,560` bytes
- Maximum free：`6,669,586,432` bytes
- Minimum-sample shortfall：`2,651,504,436` bytes

## Pre-receipt postcheck

| Sample | Free bytes | External physical disks | Guard |
|---:|---:|---:|---|
| 1 | 6,574,698,496 | 0 | fail |
| 2 | 6,570,098,688 | 0 | fail |
| 3 | 6,568,353,792 | 0 | fail |
| 4 | 6,568,263,680 | 0 | fail |
| 5 | 6,564,708,352 | 0 | fail |

- Pass count：`0/5`
- Same device：`true`
- Minimum free：`6,564,708,352` bytes
- Maximum free：`6,574,698,496` bytes
- Minimum-sample shortfall：`2,756,046,644` bytes
- Primary-to-postcheck minimum delta：`-104,542,208` bytes

该 delta 只证明 APFS 可用空间在门禁期间继续波动；本门禁没有扫描或证明其原因。

## External volume metadata baseline

- Primary discovery：五轮 `diskutil external` / `diskutil external physical` 均为 `0 / 0`。
- Postcheck discovery：五轮 external physical disk count 均为 `0`。
- 合计 10 轮 external physical discovery：`0`。
- `VOLUME_ROOT` immediate entries：`1`；入口类型为 symlink，解析到与项目相同的设备，entry path 不是真实 mount，且低于 worktree guard。
- Eligible external worktree volume：`0`。
- Raw volume labels recorded：`false`。
- Writable sentinel created：`false`。

因此，先前“外部卷已挂载”只能作为用户陈述，不能替代当前系统证据。当前没有 exact external target 可供 filesystem、owner、encryption、durability、write behavior 或 collision 判定。

## 唯一推荐路线

`RECONNECT_OR_PROVISION_MACOS_VISIBLE_EXTERNAL_PHYSICAL_VOLUME_THEN_RUN_SEPARATELY_AUTHORIZED_EXTERNAL_WORKTREE_CAPACITY_AND_WRITE_PREFLIGHT`

推荐顺序：

1. 先让目标外部物理卷同时出现在 macOS `diskutil` 与 mount surface，并由 owner 提供 exact mount path。
2. 另行授权一个只针对该 exact mount 的 W0-C2 preflight：metadata refresh、同设备五样本、non-symlink real-mount/device/filesystem/owner/collision checks，以及创建后立即删除一个 bounded writable sentinel。
3. 只有 W0-C2 全部通过并由 owner 明确选择 exact external target root，才可讨论独立的 W0-D branch/worktree creation gate。

没有推荐本地 cleanup/lifecycle mutation：它不在本门禁授权内，数据风险更高，而且当前已有不涉及删除的 external-volume 路线。没有推荐直接使用 canonical topic branch，因为 frozen capacity prerequisite 当前为 `0/5`。没有降低 guard，也没有用 sparse/no-checkout 绕过它。

## Identity 与 source binding

- Functional root is Git：`false`
- Canonical branch：`main`
- Canonical HEAD：`dc4912a065b42eadd36303e9b865de78dba2a47c`
- Canonical tree：`8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`
- Canonical status rows：`0`
- Canonical worktree count：`1`
- Proposed local/remote target refs：`absent / absent`
- W0 owner decision content SHA-256：`778f670166287b8ce19a09b7043a48c5441ff2b9f7d02977a6a2ef76c481eced`
- W0 plan pre-decision SHA-256：`db3232c759342506ac5c3b865413ba92925d1389073c1a36094090b6adc5399b`
- W0 plan post-decision SHA-256：`181bf4d167e1ab2b34b2ee0fd2edd47b0bd630484054ac331cd9674af605135c`

本门禁新增的 capacity evidence 不在此前 frozen source-manifest path universe 中；W0-E source promotion 前必须刷新 manifest/hash binding，不得把此前 `35,270/35,270` coverage 直接扩张到新文件。

## 验证结果

- Decision JSON parse：`pass`
- Internal content digest：`valid`
- Candidate / determinism-verify byte identity：`2/2`
- JSON boundary flags：全部 `false`
- Recommendation count：`1`
- Absolute user path scan：`0`
- Raw `.env` path scan：`0`
- Canonical exact/clean/worktree identity：`pass`
- External physical discovery：primary `0 x 5`，postcheck `0 x 5`
- 测试说明：本门禁没有改代码，因此未运行 pytest/build；结构、digest、determinism、边界和设备/容量探针使用系统工具与 Python 标准库验证。

## 工件 SHA-256

| Artifact | SHA-256 |
|---|---|
| `capacity/w0-capacity-route-decision.json` | `bc8bc4de1b3884e34a151769032c842b5b6abdb866565d12c265f65469d7539e` |
| `capacity/determinism-verify/w0-capacity-route-decision.json` | `bc8bc4de1b3884e34a151769032c842b5b6abdb866565d12c265f65469d7539e` |
| `capacity/w0-capacity-route-decision-summary.md` | `8d85e80130a57d6ce6307054162f1d604a40c4b29d43e61ea06510d86eec6f78` |
| `capacity/determinism-verify/w0-capacity-route-decision-summary.md` | `8d85e80130a57d6ce6307054162f1d604a40c4b29d43e61ea06510d86eec6f78` |
| `docs/superpowers/plans/2026-09-01-open-capability-w0-source-branch-capacity-plan.md` | `181bf4d167e1ab2b34b2ee0fd2edd47b0bd630484054ac331cd9674af605135c` |

## 已确认事实 / 合理推断 / 未验证项

### 已确认事实

- 当前本地容量两组均为 `0/5`，capacity 未转绿。
- 当前 macOS 没有报告 external physical disk，eligible external worktree volume 为 `0`。
- 唯一推荐路线及拒绝路线已写入项目 evidence，且双份工件一致。
- 除项目 capacity decision evidence 与计划状态 metadata 外，没有执行授权范围外写入。

### 合理推断

- 独立外部物理卷是当前唯一推荐的非破坏性容量路线；其维护代价是设备必须持续可用，但它比清理/删除 source 更可逆，也比在 canonical checkout 上直接切换工作分支更隔离。

### 未验证项

- 外部卷为什么未被当前 macOS 识别。
- 未来 exact external volume 的真实写入、稳定容量、filesystem durability、encryption 与 target collision。
- owner 是否选择该路线并提供 exact mount path。
- W0-D/E/F 及 W1-W8 均未授权、未执行。

## 下一独立门禁模板

`外部卷已在 macOS 中可见。授权执行 W0-C2 external-worktree volume preflight，exact mount path 为 <由 owner 填写>：刷新该卷 metadata、连续 5 次容量样本、真实 mount/symlink/device/owner/filesystem 与 target collision，并创建后立即删除一个 bounded writable sentinel；允许写入本项目 preflight evidence；不授权 branch/worktree/ref、source copy、cleanup、source delete、move、archive、Host、数据库、commit、Provider、飞书或部署。`

