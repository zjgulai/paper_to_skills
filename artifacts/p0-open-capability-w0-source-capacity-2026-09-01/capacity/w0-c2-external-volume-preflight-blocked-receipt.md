# W0-C2 External-Worktree Volume Preflight Blocked Receipt — 2026-09-02

## 结论

- Decision：`blocked`
- Gate result：`BLOCKED_W0_C2_EXACT_MOUNT_PATH_MISSING_AND_EXTERNAL_DEVICE_NOT_VISIBLE`
- Evidence grade：`L1-local-read-only-discovery`
- Authorization instruction SHA-256：`28c78d55aff60b1b27fc082fc3aaf39ac0d858d1a9bb11293ab2c21910207c2a`
- Effective scope SHA-256：`d1d440891b82d52f5594fac7d5a0961fc86f0895eb5090d86eb5827b33453be4`
- Blocked evidence content SHA-256：`966090153e926b04412d280f942551183538a651bfb24e6f560981c39d446214`
- Blocked evidence file SHA-256：`d08d208e4c9a12b4c296131245ded488b522664de0f54994abc881211d23aca0`

授权文本仍包含 `<由 owner 填写>`，没有提供 exact mount path。该占位符不能绑定 sentinel 写入授权；自动选择系统路径会绕过 owner 的精确目标选择，因此 preflight 在任何外部写入前 fail closed。

## 新鲜只读发现

2026-09-02 19:46:23 至 19:46:28 +08:00，共执行五轮、约一秒间隔的系统发现：

| Surface | Five rounds |
|---|---|
| `diskutil external` | `0 / 0 / 0 / 0 / 0` |
| `diskutil external virtual` | `0 / 0 / 0 / 0 / 0` |
| `diskutil external physical` | `0 / 0 / 0 / 0 / 0` |
| Eligible mounted candidates | `0` |

`VOLUME_ROOT` 当前只有本机 system-root symlink；没有 external mount。mount table 也没有 external candidate。

## 未进入的检查

- Exact-volume capacity samples：`0/5`；没有目标可采样。
- Real mount / symlink / device independence / owner / filesystem：未对 exact target 执行。
- Target collision：未执行；exact target root 未提供。
- Writable sentinel attempted / created / deleted：`false / false / false`。

## 支持与禁止声明

当前证据只支持：W0-C2 discovery 已尝试，当前环境未发现外部磁盘，且因 exact path 缺失在写入前停止。

当前证据不支持：外部卷可写、容量足够、sentinel 已验证、preflight 已通过或可以创建 Git target。

## 未执行边界

`branch/worktree/ref/source copy/cleanup/source delete/move/archive/Host/database/commit/Provider/Feishu/deployment = false`

## 最小恢复条件

1. 让目标设备出现在 `diskutil list external physical`，并在 Finder/mount table 中形成真实 mount。
2. 用真实值替换占位符，明确提供 exact mount path，例如 `/Volumes/<实际卷名>`；不要保留 `<由 owner 填写>`。
3. 如未来 target 是 mount 下的子目录，同时提供 exact target root 或明确允许使用另行冻结的 basename。

在以上信息出现前，不得尝试 sentinel 或把用户陈述升级为系统已验证状态。

