# Capacity Regression Delta Inventory Summary

## 结论

本门禁完成两轮相同的 metadata-only 复现，单一假设被证伪：此前登记的 exact 15 surfaces 仅出现 **24,576 bytes** positive delta，不能解释约 **3.01 GB** 的当前容量缺口。证据等级为 `L2-local-read-only-metadata`；总体状态保持 `NO_GO_CAPACITY_SOURCE_UNEXPLAINED_AND_PENDING_LOCATION_TARGET_AUTHORIZATION`。

## 已确认事实

| 指标 | Round 1 | Round 2 |
|---|---:|---:|
| 5 次采样 minimum free | 6,311,116,800 B | 6,311,661,568 B |
| 相对 guard shortfall | 3,009,638,196 B | 3,009,093,428 B |
| exact 15 surfaces positive delta | 24,576 B | 24,576 B |
| coverage ratio | 0.00000817 | 0.00000817 |
| item identity / P2S identity | exact | exact |
| snapshot count | 0 | 0 |
| deleted-open logical aggregate | 622,794,873 B | 622,794,873 B |

- 14/15 surfaces delta 为 0；唯一 positive delta 是 blocked OpenCode cache 的 24,576 B。
- 两轮 canonical Git、target/ref absence、15-root guard、P2S 27-root hash identity 均保持一致。
- 首次 verdict 分类器错误地把整数 `canonical_worktree_count=1` 当作布尔值检查；只用冻结证据做最小分类修正，未重新扫盘。
- 未执行第三轮 scan，未提出第二根因假设，未删除、移动、停止进程或创建 Git target。

## 合理推断

- exact 15 surfaces 不是当前容量回退的充分解释。
- 已知 conditional-safe pool 为 2,157,207,552 B；即使未来单独授权执行，仍比 Round 2 guard 缺少 851,885,876 B，因此当前不建议清理。
- 下一项最小诊断应是新的 owner-authorized aggregate-only volume attribution allowlist，或由 owner 提供满足 guard 的 external volume。

## 未验证项

- exact 15 surfaces 之外的哪个 volume scope 占用了剩余空间。
- deleted-open / APFS accounting 是否对应可实际回收的 allocated bytes。
- 是否存在满足容量门禁且获准使用的 external volume。

## 执行 TODO

1. Owner 独立确认是否允许扩大到 aggregate-only volume attribution；仍禁止内容读取、秘密、Docker 与删除。
2. 若不扩大诊断范围，则由 owner 提供或指定满足 guard 的 external volume。
3. 容量证据转绿后，另行裁决 worktree location；再单独授权 target creation。

