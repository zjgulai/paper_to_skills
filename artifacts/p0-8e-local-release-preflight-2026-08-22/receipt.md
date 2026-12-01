# P0-8E-PF Skill Graph 本地发布预检回执

执行日期：2026-08-22  
门禁结果：`PASS_L2_LOCAL_RELEASE_PREFLIGHT_ONLY`  
晋级状态：`BLOCKED_PENDING_EXPLICIT_LOCAL_HOST_ACTIVATION_AND_RISK_ACCEPTANCE`  
候选 ID：`p2s-sg-local-1ecc732202e644a6`

## 1. 结论

P0-8E-PF 已把 exact Runtime Graph、R3 shadow、refreshed owner queue、MCP 源码、预检编译器源码与当前 capability truth 编译为 inactive local stdio registration candidate，并对同一图谱完成标准 MCP 客户端互操作验证。

这只证明候选已具备本地 Host 注册前的可审阅配置和 L2 互操作证据。没有选择或读取任何外部 Agent Host 配置，没有执行注册、部署、重启、当前 `playbook/` 重建、Web/MAS/模型开放或生产访问；因此 P0-8E 主门禁仍未关闭。

## 2. 实际改动

1. 新增 `paper2skills_common/skill_graph_release_preflight.py`：
   - 强制 15 个 repository-relative 输入与 explicit file SHA-256；
   - 复核 Runtime 内部 digest/build ID、audit 行数、candidate build summary、R3 frozen inputs、shadow functional digest、overlay/owner decisions、refreshed owner queue 与 capability fail-closed 状态；
   - 输出 inactive registration candidate、capability zero-diff、route matrix、rollback plan 与 preflight report；
   - 输出只能写仓库内非 `playbook/` 空目录，任一漂移均在写入前失败关闭。
2. 新增 `build_local_release_preflight.py` CLI：必须显式提交 graph/content pin 与全部 15 个 `LABEL=PATH@SHA256` binding；成功时 stdout 只返回不含绝对路径的最小摘要。
3. 新增 9 项契约测试：覆盖确定性、inactive/zero-diff、不匹配文件哈希、Runtime 内部篡改、shadow 降级、owner queue 非 pending、capability 漂移、输出越界、非仓库 cwd 与真实 CLI。
4. `paper-skills-graph` 升至 `0.9.0`，并在 Skill、MCP README 与执行 TODO 中固化 P0-8E-PF / P0-8E-A / P0-8E-B 三层边界。
5. 生成 5 份 deterministic preflight JSON，并保存 1 份脱敏 MCP 互操作 JSON。

## 3. 固定候选

| 项目 | 值 |
|---|---|
| Graph build | `p2s-sg-4f69e8ecba20bffe` |
| Graph content SHA-256 | `4f69e8ecba20bffe4ddf2bc6c4a596cee1f2c3bbcda699e3830a690559109d11` |
| Nodes / Runtime edges | `1374 / 6783` |
| Audit | `pass_with_quarantine` |
| Duplicate / self-loop / dangling / unknown | `2890 / 21 / 494 / 0` |
| Refreshed owner queue | `3174/3174 pending_owner_review` |
| Shadow | `PASS_L2_LOCAL_SHADOW`；13 项检查通过 |
| Registration | `activation_allowed=false`；`registration_performed=false` |
| Capability diff | `operations=[]` |

注册候选只允许 MCP `2025-11-25` stdio 与以下 4 个工具：

- `skill_graph_search`
- `skill_graph_neighbors`
- `skill_graph_path`
- `skill_graph_context`

机器证据文件 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `skill-graph-local-registration-candidate.json` | `e98ac7ab56ecd3d852847cd377a1d53287b7254d03afbe3d8bcf57369f7eb8bf` |
| `capability-truth-diff.json` | `9f69d27d663e91d2618f89229de4ce4f131c55606ee40a9fc90dd2e18552e20b` |
| `route-matrix.json` | `d016696b7300b6b726e754b5018095d8cca32cc77852185e3c5b5eb7fbb6890e` |
| `rollback-plan.json` | `d3dc09bee22d6e8ca91cf5a9a376ec4a15a9468824627155d3c6b589adb0fde7` |
| `preflight-report.json` | `ae821b422ce47933c1e076f868ce83708bb11f92d9d0dad4d6db889711750299` |
| `mcp-interop-receipt.json` | `c427cadd7a8e35abd49aea2d35329bd5b0410b0b81540b859519c95ec1bd816b` |

## 4. TDD 与故障回执

- 首个预检测试先取得 RED：`ModuleNotFoundError: No module named 'paper2skills_common.skill_graph_release_preflight'`；实现最小契约后转绿。
- 非仓库 cwd 测试随后暴露 overlay loader 与 relative output 暗含 cwd；两处均改为从 explicit repository root 解析后转绿。
- CLI 测试先因脚本不存在取得 RED，新增 CLI 后转绿。
- 收尾审查发现 compiler/CLI 自身未进入 pin，先以两个 extra bindings 取得 RED，再把 exact bindings 从 13 扩为 15；最终本批 9/9 通过，没有删除、跳过或放宽测试。
- 首次 MCP 互操作探针误用了不存在的 `skill_ids` 参数，`skill_graph_context` 按 schema 返回失败；改为既有 `seed_skill_ids` 后，同一实现与候选 4/4 通过。该问题属于验收探针输入错误，不是服务实现缺陷。
- 首次生成时间固定为晚于本地时钟的 `20:00`，被证据复核阻断；5 个未注册、未使用的自生成文件已移到 `/tmp/p0-8e-invalid-future-timestamp.9CYNzz/`。随后生成的 13-pin 候选因缺少 compiler/CLI source pin 被替换并移到 `/tmp/p0-8e-obsolete-13-pin.8E0t6C/`。两份无效副本均可在本机临时目录恢复，未进入 canonical artifacts。
- 生成器测试首次为 54 通过、1 失败，唯一失败是 TODO 已链接但当时本回执尚不存在；本回执落盘后同一套件重跑为 55/55，不曾删除链接或跳过契约。

## 5. 新鲜验证

| 验证 | 结果 |
|---|---:|
| P0-8E-PF 新契约 | `9 passed` |
| P0-8B adapter/MCP + P0-8E-PF 定向回归 | `23 passed` |
| 完整 MAS | `186 passed` |
| Playbook generator | `55 passed` |
| 变更 Python `py_compile` | PASS |
| 两个生产 Python 文件定向 Pyright | `0 errors / 0 warnings / 0 informations` |
| 含测试文件的 Pyright | 环境无法解析 repo venv 中的 `pytest`；`1 reportMissingImports`，未压低规则 |
| 6 份机器 JSON 内部 content digest | `6/6 PASS` |
| registration bound inputs / preflight bound outputs | `15/15 PASS` / `4/4 PASS` |
| 官方 MCP Python SDK | `mcp==1.26.0`；initialize/list/call PASS |
| exact candidate tools | `4/4 PASS`；结果数 `[5,5,2,4]` |
| 子进程环境 | 仅 `LANG/PATH/PYTHONPATH/PYTHONUNBUFFERED` |
| scoped high-risk secret pattern | `0` |
| 当前 capability truth SHA-256 | `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`；不变 |
| 当前 Playbook | `1561 files / 71387480 bytes`；build report `4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823`；不变 |

## 6. 事实、推断与未验证项

### 已确认事实

- 15 个输入文件的 explicit SHA-256 与内部证据 binding 全部匹配；其中包括 preflight compiler 与 CLI source。
- registration candidate 未激活，Host target 为 `null`，需要下一门禁按真实 Host 格式渲染。
- 当前 `capabilities.json` 保持已知 SHA-256，`chat_analysis`、`agent_analysis`、`mas_execution` 继续 `unavailable`。
- 官方 MCP SDK 对 exact graph 发现精确 4 工具并完成 4 次只读调用；所有返回均为 `external_side_effects=false`。
- 当前仓库仍无 `.git`，无法提供 branch、dirty worktree、commit 或 Git diff 证据。

### 合理推断

- 支持 MCP `2025-11-25` stdio、可设置 repository cwd 与最小环境的本地 Agent Host，在使用该 exact registration candidate 后应能调用 4 个工具。
- 将 local Host activation 与 Web/MAS/production release 分开，可避免把本地知识检索误表示为在线 Agent 能力。

### 未验证或未完成

- 未选择 Codex Desktop、Claude 或其他具体 Host；外部 Host 当前是否已有同名配置未检查。
- 未验证 MCP `2026-07-28` 或后续协议；当前候选只固定 `2025-11-25`。
- audit 仍为 `pass_with_quarantine`，3174 项 broad owner review 尚未裁决；L2 shadow PASS 不代表这些关系已获业务确认。
- 未验证多租户、生产并发、持久化配额、模型使用、客户数据效果、Web/MAS 路由或生产延迟。

## 7. 下一独立门禁

`P0-8E-A-local-host-activation` 必须先由用户选择一个 Host，并明确接受 `pass_with_quarantine` 与 3174 项 pending owner-review 风险。执行时只允许：

1. 脱敏读取目标 Host 的配置结构并固定原配置哈希；
2. 生成 Host-specific 最小注册项；
3. 备份后写入单一 exact registration；
4. 新会话完成 initialize/list/4 calls；
5. 验证可按 exact entry 回滚，且 public capability truth 保持不变。

Web/MAS/模型/当前 Playbook/生产发布属于后续 `P0-8E-B`，不得由 P0-8E-A 自动授权。

## 8. 权限与副作用边界

本批仅写本地源码、测试、文档和 `artifacts/p0-8e-local-release-preflight-2026-08-22/`。没有读取 `.env`、token、密钥、客户数据或外部 Host 配置；没有注册、部署、重启、SSH、生产读取、角色/能力修改、当前 Playbook 重建、模型调用、消息发送、commit 或 merge。
