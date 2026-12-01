# MCP Servers

本目录包含两类实现，证据层级不能混用：

1. 既有业务 domain server 是同进程纯函数路由，通过 `MultiServerMCPClient` 调用，运行模式仍为 `mcp_stub`。
2. `skill_graph_mcp_stdio.py` 是独立的本地只读 stdio MCP Server，只暴露固定版本的 Skills Graph 检索工具；它不启用 Web Agent、MAS 工作流、模型或外部副作用。

## 接口规范

### Server 结构

```python
class BaseMCPServer:
    server_name: str          # 唯一标识，与 domain 对应
    domain: str               # SkillRegistry domain key
    tools: dict[str, dict]    # {tool_name: {"description": str, "fn": Callable}}

    def list_tools(self) -> list[dict]
    def call_tool(self, tool_name: str, **kwargs) -> dict
```

### 协议约定

- `list_tools()` 返回 `[{"name": str, "description": str, "domain": str}]`
- `call_tool()` 返回 `{"skill": str, "status": str, ...业务结果字段}`
- 工具名称与 `SkillRegistry._DOMAIN_TOOLS` 中的 `SkillTool.name` 保持一致
- 不存在的工具名返回 `{"status": "tool_not_found", "tool": tool_name}`

### 业务 domain stub 的生产迁移路径

当前 stub 实现使用纯函数路由。生产替换步骤：

1. 安装 `mcp` SDK：`pip install mcp`
2. 将 `BaseMCPServer` 改为继承 `mcp.server.Server`
3. 用 `@server.tool()` 装饰器注册每个工具函数
4. `MultiServerMCPClient` 改为 `mcp.client.MultiServerMCPClient`
5. 37 个现有测试 + C-8 集成测试零修改通过 = 迁移完成

## 已实现 Servers

| Server 文件 | Domain | 工具数 | 对应工作流 |
|---|---|---|---|
| `supply_chain_server.py` | `supply_chain` | 8 | WF-A 智能补货 |
| `advertising_server.py` | `advertising` | 7 | WF-B 广告优化 |
| `customer_service_server.py` | `customer_service` | 6 | WF-C/E 客服+Review |
| `selection_server.py` | `selection` | 6 | WF-D 选品扫描 |
| `data_collection_server.py` | `data_collection` | 6 | 数据采集工具链 |

## Client 使用示例

```python
from mas.skills.mcp_servers.client import MultiServerMCPClient

client = MultiServerMCPClient()
tools = client.list_all_tools()
result = client.call_tool("supply_demand_forecast",
                          sku_id="SKU-001",
                          history_daily_sales=[10, 12, 11])
```

## Read-only Skill Graph MCP（P0-8B）

### 暴露的工具

| 工具 | 行为 | 边界 |
|---|---|---|
| `skill_graph_search` | 确定性检索 Skill | 最多 20 条 |
| `skill_graph_neighbors` | 邻居关联遍历 | 最深 3 层、最多 20 条 |
| `skill_graph_path` | 查找一条关联路径 | 最深 3 层；不是执行计划 |
| `skill_graph_context` | 生成 Agent 上下文 | 最多 8 个 Skill、8000 字符 |

所有工具都标记为 `readOnlyHint=true`、`destructiveHint=false`、`idempotentHint=true`、`openWorldHint=false`。每次调用必须同时提交：

- `contract_version=paper2skills.skill-graph-tools.v1`
- 与启动资产完全一致的 `graph_build_id`

Server 默认 `capability_mode=unavailable`，不会加载图谱或声明 `tools` capability。显式切换到 `local_readonly` 时还必须通过快照 UTF-8、schema、SHA-256、build ID、资产根目录约束和版本 pin；任一不满足即拒绝启动。配额是每个 stdio 进程的本地会话配额，超时是每次只读查询的返回期限；两者都不等同于生产多租户治理。

### 隔离候选启动

当前正式 `playbook/` 只有在独立发布门禁授权后才可重建。先把生成器输出写入隔离候选目录，再从该目录读取 `assets/skill-graph-runtime.json`：

```bash
python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py \
  --root . \
  --vault paper2skills-vault \
  --out "$P2S_SKILL_GRAPH_ASSET_ROOT" \
  --source-date-epoch "$P2S_SOURCE_DATE_EPOCH"

python3 -m mas.skills.mcp_servers.skill_graph_mcp_stdio \
  --capability-mode local_readonly \
  --asset-root "$P2S_SKILL_GRAPH_ASSET_ROOT" \
  --graph assets/skill-graph-runtime.json \
  --expected-graph-build-id "$P2S_SKILL_GRAPH_EXPECTED_BUILD_ID" \
  --max-calls 50 \
  --timeout-ms 1000
```

Agent host 应把同一命令配置为 `stdio` MCP 子进程，并把仓库根目录设为 `cwd` 或唯一的 `PYTHONPATH`。子进程环境使用最小白名单，不透传 token、云凭据、`.env` 或客户数据。`stdout` 只允许换行分隔的 UTF-8 JSON-RPC，运行日志只能写 `stderr`。

### Host 注册前预检

不要把上述可启动命令直接等同于 Host 已注册。先运行 `paper-skills-graph/scripts/build_local_release_preflight.py`，将 exact Runtime/R3/owner queue/source/capability 文件与 SHA-256 编译为 inactive registration candidate。预检必须满足：

- `activation_allowed=false`、`registration_performed=false`；
- Host target 为 `null`，需要后续按 Codex、Claude 或其他 Host 的实际配置格式渲染；
- `tool_allowlist` 精确为 4 个 Skill Graph 工具；
- public capability diff 为零，Web `agent_analysis` 与 `mas_execution` 继续失败关闭；
- `pass_with_quarantine` 与 pending owner queue 风险显式保留，不由 shadow PASS 自动消除。

下一门禁写 Host 配置前必须备份并固定原配置哈希，使用最小环境启动后完成 initialize、`tools/list`、4 工具 `tools/call`，再验证回滚后工具不可见。不得把 Python 3.14 venv 的 site-packages 注入系统 Python 3.12；跨 minor ABI 污染会使 MCP SDK 依赖加载失败。

### Codex 本地 Host 激活（P0-8E-A）

当前项目通过 `.codex/config.toml` 注册 `paper2skills-skill-graph`。注册项绑定 refreshed candidate `p2s-sg-local-f59d2a4db1734c8d` 与 graph `p2s-sg-4f69e8ecba20bffe`，使用 `/usr/bin/env -i` 清空继承环境，只显式设置 `PATH`、`LANG`、`PYTHONPATH`、`PYTHONUNBUFFERED`；`required=true`，`enabled_tools` 精确为上述 4 个只读工具。

Codex App Server 的标准 `tools/list` 会携带 `_meta`。Server 允许这一 MCP 保留字段，但仍拒绝其他未知字段；对应协议回归测试不得删除。新 App Server 会话已完成 initialize、精确工具发现和 4/4 `mcpServer/tool/call`，并通过“移走单一项目配置 → 工具不可见 → 原哈希恢复 → 工具重新可见”的回滚演练。完整回执见 `artifacts/p0-8e-a-local-host-activation-2026-08-22/receipt.md`。

该注册只对本仓库的新 Codex 会话生效；已运行的 Desktop/CLI/IDE 会话需要重新加载或新建会话。它不改变 `paper2skills-services/capabilities.json`，也不授权 Web Agent、MAS、模型服务、当前 Playbook 或生产发布。

### Python 内部 Adapter

不经过 MCP 的本地 Agent 可以直接复用同一门禁：

```python
from mas.skills.mcp_servers.skill_graph_adapter import (
    LOCAL_READONLY_CAPABILITY,
    SkillGraphToolPolicy,
    load_skill_graph_tool_adapter,
)

policy = SkillGraphToolPolicy(
    capability_status=LOCAL_READONLY_CAPABILITY,
    expected_graph_build_id=expected_graph_build_id,
)
with load_skill_graph_tool_adapter(
    asset_root=candidate_root,
    graph_relative_path="assets/skill-graph-runtime.json",
    policy=policy,
) as adapter:
    result = adapter.invoke("skill_graph_search", arguments)
```

每个返回值都带脱敏审计回执，只记录参数名、状态、耗时、结果数、剩余配额和图版本，不记录 query、Skill 输入值、绝对路径或凭据。Skill 内容始终标记为 `untrusted_reference`，不能被模型当作指令。
