# P0-8E-A Codex 本地 Host 激活回执

执行日期：2026-08-22  
门禁结果：`PASS_L2_CODEX_LOCAL_HOST_ACTIVATION`  
P0-8E 总状态：`IN_PROGRESS_PENDING_P0_8E_B_PUBLIC_SERVICE_RELEASE`  
激活候选：`p2s-sg-local-f59d2a4db1734c8d`

## 1. 结论

P0-8E-A 已完成：项目级 Codex Host 已实际注册 exact-pinned、只读 Skill Graph stdio MCP。新 Codex App Server 会话能够发现并调用 `skill_graph_search`、`skill_graph_neighbors`、`skill_graph_path`、`skill_graph_context`；4/4 调用均成功、`access_mode=read_only`、`external_side_effects=false`。

该结论只适用于本仓库的新 Codex 会话。公开 Web Agent、MAS、模型服务、当前 Playbook 与生产发布均未由本门禁开放；完整 P0-8E 继续等待独立 P0-8E-B。

## 2. 实际改动

1. 新增项目级 `.codex/config.toml`：
   - Server 名为 `paper2skills-skill-graph`；
   - 使用 `/usr/bin/env -i` 清空继承环境，只显式设置 `PATH`、`LANG`、`PYTHONPATH`、`PYTHONUNBUFFERED`；
   - 固定 Python 3.12 解释器、repository cwd、candidate asset root 与 graph build ID；
   - `enabled=true`、`required=true`，`enabled_tools` 精确为 4 个只读工具；
   - 文件权限为 `0600`。
2. 修复 Codex Host 互操作根因：`tools/list` 接受 MCP 标准保留参数 `_meta`，其他未知参数仍失败关闭。
3. 新增 `_meta` 回归测试，并把 release preflight 测试 fixture 的 MCP source SHA 更新为新 exact hash；没有删除、跳过或放宽既有测试。
4. 因 MCP source hash 变化，使用原 preflight compiler 两次生成 refreshed candidate；5/5 输出逐字节一致，旧 P0-8E-PF 候选保留为历史证据。
5. 新增 pre-activation、Host 4-call、配置备份和 rollback/restore 机器回执，并同步 AGENTS、MCP README 与执行 TODO。

## 3. Host 与候选固定

| 项目 | 值 |
|---|---|
| Host | Codex App Server / Codex project-scoped shared config |
| Codex CLI | `0.144.4` |
| Candidate | `p2s-sg-local-f59d2a4db1734c8d` |
| Candidate file SHA-256 | `9dd2a984da1432cd10c01beb822e1b6f9b23628e85b0626f7ba3945ae7e064b4` |
| Graph build | `p2s-sg-4f69e8ecba20bffe` |
| Graph content SHA-256 | `4f69e8ecba20bffe4ddf2bc6c4a596cee1f2c3bbcda699e3830a690559109d11` |
| Nodes / Runtime edges | `1374 / 6783` |
| Audit | `pass_with_quarantine` |
| Pending owner review | `3174` |
| MCP source SHA-256 | `c5cedd8ce21f9c2f7185a5dee5ba5a2c9ea93594c8fb08754840a5f8c551e76c` |
| Active config SHA-256 | `a1ff758c47876dc2e72eeb77f0ce91f1142028c8544d123b2677b6f8e5bb3ab7` |

Refreshed preflight 继续保存 inactive template：`activation_allowed=false`、`registration_performed=false`。actual Host activation 只记录在项目配置与本回执中，没有回写或伪造原 preflight candidate 状态。

## 4. TDD 与故障回执

1. Codex App Server 首次真实初始化返回 `Invalid params({"code":"invalid_list_tools_params"})`。临时诊断只记录参数 key，确认 Host 的 `tools/list` 只额外携带 `_meta`；诊断代码随后完整移除。
2. 新回归测试先取得 RED：`KeyError: 'result'`，证明 Server 返回协议错误；生产代码只把 `_meta` 加入 `tools/list` allowlist 后，同一路径转 GREEN。
3. 修复后 preflight 定向测试首次 8 项失败，全部因为 fixture 仍固定旧 MCP source SHA；更新为新 exact hash 后原 24 项测试全部通过，fail-closed 校验未放宽。
4. Host 验收脚本首次把 App Server 工具映射顺序误当作协议顺序；工具名称集合已完整，修正为 exact-set 检查后继续 4-call，未改 Server。
5. 仓库 `venv` 的解释器入口已失效，系统 `python3` 又未安装 `pytest`。完整 MAS 首次在收集阶段因隔离组合缺 `yaml` 中止；随后在 `/tmp` 建立 Python 3.12 `--system-site-packages` 运行时，只复用仓库旧 venv 中已有的纯 Python pytest 包，未联网安装、未改 dependency 或 lockfile，完整套件通过。

## 5. 新鲜验证

| 验证 | 结果 |
|---|---:|
| `_meta` RED → GREEN | 失败复现后通过 |
| adapter + MCP + release preflight 定向回归 | `24 passed` |
| 完整 MAS | `187/187 PASS` |
| Playbook generator | `55/55 PASS` |
| Python `py_compile` | PASS |
| MCP 生产文件定向 Pyright | `0 errors / 0 warnings / 0 informations` |
| 两个修改测试文件定向 Pyright | 隔离测试运行时下 `0 errors / 0 warnings / 0 informations` |
| refreshed candidate bound inputs | `15/15 PASS` |
| refreshed preflight internal digest | `5/5 PASS` |
| 两次 refreshed preflight | `5/5` 逐字节一致 |
| Codex App Server initialize/list/call | `4/4 PASS` |
| exact rollback / restore | 目标 Server `1 → 0 → 1`，恢复后 4 工具完整 |
| global Codex config | `e2822bd...a02f`，激活/回滚前后不变 |
| public capability truth | `27caf193...4068`，激活/回滚前后不变 |
| 当前 Playbook | `1561 files / 71387480 bytes`；build report SHA-256 `4a5f01bf...823`，未重建 |
| scoped high-risk secret pattern | `0` |

## 6. 事实、推断与未验证项

### 已确认事实

- fresh Codex App Server 已实际加载项目配置，发现精确 4 个工具并完成 4 次只读调用。
- rollback 新 Host 会话无法发现目标 Server；恢复 exact backup 后可再次发现 4 个工具。
- 全局 Codex 配置、公开 capability truth、当前 Playbook、Web/MAS 路由和生产未被本门禁修改。
- 当前仓库仍没有 `.git`，无法提供 branch、dirty worktree、commit 或 Git diff 证据。

### 合理推断

- Codex Desktop、CLI 与 IDE 读取共享项目配置；在本仓库新建会话或重新加载后应获得同一 4-tool 能力。
- `required=true` 会使图谱 Server 初始化失败时新会话失败关闭，避免静默降级为无图谱 Agent。

### 未验证或未完成

- 已运行的当前 Desktop task 是否热加载新 MCP 未验证；需要重载或新建任务，不把 fresh App Server 证据冒充当前任务已热更新。
- 本机官方 MCP SDK 将 `_meta` 定义为 object；当前 Server 对该字段只做 allowlist 并忽略其内容，尚未单独拒绝非 object 值。Codex 实际发送的 object 形态已通过，本项保留为后续协议加固，不把它表述成完整 schema conformance。
- audit 仍为 `pass_with_quarantine`，3174 项 broad owner review 尚未裁决。
- 未验证多租户、生产并发、客户数据效果、公开 Web/MAS 路由、模型使用或生产延迟。
- P0-8E-B 未授权、未执行；P0-8E 总门禁未完成。

## 7. 权限与偏离记录

成功的 App Server 验收与回滚演练均未启动模型 turn，也未调用非目标 MCP。没有读取 `.env`、token、密钥、客户数据或仓库外秘密；没有部署、重启、SSH、生产访问、角色/能力修改、当前 Playbook 重建、消息发送、commit 或 merge。

偏离记录：早期一次已废弃的 `codex exec --ignore-user-config` 验收探针错误地排除了项目 MCP，却触发了 1 次 Codex 模型会话；该会话未发现或调用 Skill Graph 工具，也未执行外部工具副作用。发现后不再使用模型驱动验收，后续全部改为 App Server JSON-RPC 直连。故本批不能表述为“全过程零模型服务触达”，只能表述为“最终验收与回滚零模型调用”。
