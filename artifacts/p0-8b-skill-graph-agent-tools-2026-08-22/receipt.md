# P0-8B Skill Graph Agent Tool Adapter 本地回执

执行日期：2026-08-22  
门禁结果：`PASS_L2_LOCAL_AGENT_TOOL_ADAPTER`  
完整 P0-8：`IN_PROGRESS_PENDING_GRAPH_QUALITY_SHADOW_EVALUATION_AND_RELEASE_GATE`  
P0-7E：`DEFERRED_UNCHANGED`

## 1. 结论

P0-8B 已完成本地只读 Agent 调用层：Runtime Graph v1 现在既可通过 Python 内部 adapter 调用，也可由标准 MCP 客户端通过独立 stdio 子进程发现并调用 4 个工具。

这只证明本地源码、隔离候选资产和标准客户端互操作达到 L2。没有注册当前 Agent host 配置，没有重建正式 `playbook/`，没有修改 `paper2skills-services/capabilities.json`，没有开放 Web Agent/MAS、模型或生产路由。因此不能声称“线上 Agent 已启用 Skills Graph”。

## 2. 实际改动

1. 新增 `mas/skills/mcp_servers/skill_graph_adapter.py`：
   - 固定 `paper2skills.skill-graph-tools.v1` 工具契约；
   - 只暴露 `skill_graph_search`、`skill_graph_neighbors`、`skill_graph_path`、`skill_graph_context`；
   - 输入 JSON Schema 均为 `additionalProperties=false`，每次调用必须提交 exact contract version 与 exact `graph_build_id`；
   - Agent 工具上限进一步收紧为 search/neighbors 最多 20 条、路径最深 3 层、context 最多 8 个 Skill/8000 字符；
   - 所有工具标注 read-only、non-destructive、idempotent、closed-world，Skill 内容继续标记为 `untrusted_reference`；
   - 启用时必须先通过资产根目录约束、UTF-8 JSON、Runtime schema、内容 SHA-256 与 build ID 校验；
   - 增加每进程会话配额、每调用响应期限、固定长度内存审计队列和脱敏回执；回执只保留参数名、状态、耗时、结果数、剩余配额与图版本，不记录参数值或绝对路径。
2. 新增 `mas/skills/mcp_servers/skill_graph_mcp_stdio.py`：
   - 实现 MCP `2025-11-25` initialize → initialized → operation 生命周期；
   - 支持 `ping`、`tools/list`、`tools/call`，未知方法/工具和无效协议消息失败关闭；
   - stdio 使用换行分隔 UTF-8 JSON-RPC，单消息上限 64 KiB；`stdout` 只写协议消息；
   - 默认 `capability_mode=unavailable`，不加载图谱且不声明 `tools` capability；只有显式 `local_readonly` 与 exact build pin 才暴露工具；
   - 同时返回 TextContent 序列化 JSON 与 `structuredContent`，工具执行错误使用 `isError=true`，协议错误使用 JSON-RPC error。
3. 新增 14 项 adapter/MCP 契约测试，覆盖 4 工具、schema、版本/build pin、路径隔离、配额、超时、回执脱敏、生命周期、禁用态、协议错误、stdout 纯度与真实 stdio 子进程。
4. 更新 MAS/MCP 文档，明确区分既有 5 个业务 domain `mcp_stub` 与本批真实本地 Graph stdio MCP，补充隔离候选启动、内部 adapter、最小环境白名单和未启用生产的边界。

## 3. TDD 回执

实现前新增契约取得明确 RED：14/14 均因 `skill_graph_adapter` 与 `skill_graph_mcp_stdio` 模块不存在而失败，错误为 `ModuleNotFoundError`。随后只实现契约所需功能，14/14 转绿；没有删除、跳过或放宽既有测试。

本批还验证了请求内错误版本、错误 graph build、未知字段、配额耗尽和超时都返回固定错误码，且不回显注入的参数值。

## 4. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| P0-8B 新契约 | 14/14 PASS |
| 完整 MAS 测试 | 138/138 PASS |
| Playbook 生成器完整发现集 | 55/55 PASS |
| 变更 Python 文件 `py_compile` | PASS |
| 生产文件 + 新测试定向 Pyright | 0 errors / 0 warnings / 0 informations |
| Draft 2020-12 JSON Schema | 4/4 schema 合法；样例输入/输出均通过 |
| 原始 stdio 子进程 | initialize/list/call PASS；退出 0；额外 stdout 0；stderr 0 |
| 官方 MCP Python SDK 1.26.0 合成图互操作 | 协议 `2025-11-25`；4 工具发现；call PASS |
| 固定时间全量隔离构建 | 退出 0；构建日志无 WARN/ERROR/Traceback |
| 全量候选 Runtime Graph | 1374 节点 / 12260 advisory 边 |
| 官方 MCP SDK 全量候选 4 工具 | 4/4 `ok=true`；结果数 `[1,3,2,1]` |
| 全量候选调用副作用标记 | 4/4 `external_side_effects=false` |
| 变更范围 strict UTF-8 | 6/6 PASS |
| 高风险 secret pattern | 0 |
| 新增文件中的用户目录绝对路径 | 0 |

全量隔离候选的固定构建结果：1374 Skill 页面、25 域、15498 条静态有效边；Runtime Graph build ID 为 `p2s-sg-e9c4fff8a70e14b3`。候选文件哈希：

- Runtime snapshot：`52ed30730ef7e2aae7ca5c817feddea3617e309041e5c4a38ad243455a337a0c`
- Runtime audit：`0c1a66d1e49f2b2018cd25409cee1d843b66de067566c2a44c0a904294881f19`
- build report：`1bcf472f83e2336c3c13041eb2762bd0e82aae4c3fbd328e64d59398b91d9cc1`

当前能力真值文件保持已知 SHA-256 `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`；当前 `playbook/` 中晚于本批测试文件的文件数为 0。本批全量构建仅写入 `mktemp` 创建的 `/tmp` 隔离目录。

## 5. 验证故障与根因

第一次官方 MCP SDK 探针错误地把仓库 Python 3.14 venv 的 site-packages 通过 `PYTHONPATH` 注入系统 Python 3.12，触发：

```text
ModuleNotFoundError: No module named 'pydantic_core._pydantic_core'
```

根因是跨 Python minor version 的二进制扩展 ABI 污染，不是 MCP Server 协议或工具调用失败。移除该 venv 路径，只给子进程传仓库根目录与 `PATH`/`LANG` 最小白名单后，同一官方客户端探针通过。项目文档已固化：Agent host 不得把不匹配的 venv site-packages 注入 MCP 子进程，也不得透传完整宿主环境。

## 6. 事实、推断与未验证项

### 已确认事实

- 标准 MCP Python SDK 可以完成本地 Server 的 initialize、4 工具发现和 4 工具调用。
- 工具调用固定读取一个 hash/build ID 已验证的隔离图谱；错误版本、错误 build、路径穿越与能力未启用均失败关闭。
- 4 个工具没有文件写入、网络、模型、消息发送或生产副作用入口。
- 运行时实现只使用 Python 标准库与现有 `paper2skills_common`，没有新增依赖；官方 `mcp==1.26.0` 只用于当前环境的互操作验收。
- 既有业务 domain server 仍是 `mcp_stub`；`MAS_MCP_MODE` 默认值没有改变。
- 图质量审计仍为 `pass_with_quarantine`：3214 条重复边、24 条 self-loop、665 条 dangling endpoint 与 18 份 legacy 内容冲突尚未治理。
- 当前仓库没有 `.git` 目录，仍无法提供 branch、dirty worktree、commit 或 diff 证据。

### 合理推断

- 任意支持 MCP `2025-11-25` stdio、能设置 cwd/最小环境并提供正确候选资产与 build ID 的本地 Agent host，可以发现和调用这 4 个工具。
- exact version/build pin、输入 allowlist、结果上限和脱敏回执降低了 Agent 误用过期图谱、无界检索、参数走私与审计泄露风险。

### 未验证或未完成

- 未把 Server 注册到当前 Codex、Claude、MAS 或任何线上 Agent 配置；真实启用仍需独立发布/启用门禁。
- 未修改 `capabilities.json`，Web `agent_analysis` 与 `mas_execution` 继续 `unavailable`。
- 会话配额只在单个 stdio 进程内生效，不是持久化、多租户或分布式配额。
- 超时保证调用方在截止时间返回；Python 线程不能硬终止，已经开始的纯内存只读查询可能在后台完成。现有图查询有严格深度/数量边界，但并发、饥饿与压力仍需 P0-8D 验证。
- 未执行 P0-8C 图质量 owner 队列与修复；未执行 P0-8D 真实问题集 shadow evaluation；未执行 P0-8E 正式资产/配置/生产发布。

## 7. 下一门禁

下一批应执行 **P0-8C Graph Quality Remediation Queue**：把 duplicate/self-loop/dangling/legacy conflict 拆成 owner 可审阅队列，先按 Agent 引用与中心度排序，只生成建议与证据，不自动删除、合并或改写 Skill 卡片。

P0-8C 完成后再进入 P0-8D shadow evaluation；只有真实问题集在 Recall@K、错误关系率、prompt injection、上下文预算和延迟门禁通过，并再次获得用户确认，才可申请 P0-8E 本地 Agent 注册或生产发布。

## 8. 权限与副作用边界

本批只修改本地源码、测试、文档、TODO 和 L2 回执；全量构建只写隔离临时目录。没有修改当前 `playbook/`，没有 SSH、生产读取、部署、重启、角色/能力修改、模型调用、飞书发送、客户数据读取、凭据读取、依赖安装、commit、merge 或 GA 激活。
