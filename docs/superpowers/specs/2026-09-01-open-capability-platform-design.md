---
title: paper2skills 非商业开放能力平台设计
date: 2026-09-01
status: design_approved
scope: 公开知识、匿名 AI 沙箱、登录授权、持久化、飞书连接器、真实操作与生产发布
evidence_grade: L0-design
production_status: unchanged
implementation_authorized: false
deployment_authorized: false
license_change_authorized: false
source_tree_status: provenance_no_go
---

# paper2skills 非商业开放能力平台设计

## 1. 决策摘要

paper2skills 从商业网站软件调整为免费开放使用的知识与 AI 决策能力平台。

本设计冻结以下产品边界：

- 取消付费套餐、企业试点、升级墙和商业转化路径。
- 公开知识、图谱、诊断和只读 Skill API 匿名可用。
- Chat、26 个 Agent 和 5 类 MAS 工作流提供由项目公共模型额度承担的匿名沙箱。
- 匿名沙箱不支持用户自带 API Key，不读取私有连接器，不持久化报告，不执行真实业务副作用。
- 私有数据、报告保存、飞书、审批、写入和真实发送必须登录、逐项授权、可审计、可撤销。
- 限制只服务于安全、成本、公平使用和防滥用，不表达商业等级。
- 免费开放使用不自动改变代码、Skill 内容、论文原文或衍生材料的许可证。
- 生产能力必须逐项验收和发布，不存在“一键全开”。

本文件是已批准设计的书面规格。它不是实现、数据库迁移、Provider 调用、飞书授权、生产部署或副作用授权。

## 2. 当前事实与证据边界

### 2.1 生产只读事实

2026-09-01 的公开只读检查支持以下事实：

- 生产构建公开 1,373 个 Skill 页面、25 个领域和 15,337 条有效图谱边。
- 现有能力真值中，公开知识、诊断预览、Agent 目录、服务端报告同步和隐私控制为 `available`。
- Skill API 和飞书数据读取为 `pilot_only`。
- 飞书登录、Chat、Agent 在线分析、MAS、飞书自动化和飞书事件接入为 `unavailable`。
- `/api/chat` 和 `/api/agent` 当前固定返回 `capability_unavailable`。
- 当前生产状态没有因本设计讨论发生变化。

这些事实最高为 L3 生产只读证据，不授权修改生产。

### 2.2 本地来源与容量事实

- 当前功能目录 `/Users/pray/project/paper_to_skills` 不是 Git 工作树。
- canonical checkout `/Users/pray/project/Github/repos/paper_to_skills` 当前位于干净的 `main`。
- canonical HEAD 为 `dc4912a065b42eadd36303e9b865de78dba2a47c`。
- 当前数据卷显示 100% 容量，约 1.63 GiB 可用。
- 功能目录与 canonical checkout 尚未完成适用于本项目转向的 hash-bound provenance 对账。
- 仓库中未发现统一覆盖项目代码、Skill 内容和论文衍生材料的项目级许可证。

因此，进入实现前必须先完成来源与容量门禁；当前生产部署结论为 NO-GO。

## 3. 目标与非目标

### 3.1 目标

1. 让所有现有产品能力在明确安全模式下可发现、可使用、可验证。
2. 让公开知识和只读 API 不依赖登录或商业身份。
3. 让匿名用户可以直接运行受限 Chat、Agent 和 MAS 沙箱。
4. 让任何真实副作用都绑定身份、scope、同意、资源所有权和二次确认。
5. 让每项能力拥有独立熔断、证据、canary、发布和回滚路径。
6. 保留业务知识价值，同时移除销售承诺和无证据的效果宣传。
7. 保持当前静态构建、FastAPI 服务、Portal 身份桥、MAS 代码和发布工具的可复用部分。

### 3.2 非目标

- 不在本设计中授予开源、复制、再发布或商业再利用许可。
- 不允许匿名用户连接私有数据源、保存长期报告或执行真实动作。
- 不把模型输出、沙箱模拟或 fixture 结果表述为业务批准或客户结果。
- 不保证 AI 结论正确、业务指标改善或外部操作必然成功。
- 不在一个发布窗口同时激活所有能力。
- 不删除历史商业文档、回执、旧 SQLite 或现有生产备份。
- 不直接编辑 `playbook/` 生成输出。

## 4. 核心术语

### 4.1 安全主体

| 主体 | 含义 | 默认权限 |
|---|---|---|
| `anonymous` | 未登录访问者 | 公开只读和匿名沙箱 |
| `member` | 通过 Portal 验证的登录用户 | 自有授权、数据、报告和操作意图 |
| `operator` | 系统运维主体 | 能力熔断、连接器配置和安全治理；不自动获得用户数据读取权 |

`visitor` 迁移为 `anonymous`，`feishu_user` 迁移为 `member`，`enterprise_pilot` 删除。

### 4.2 能力模式

| 模式 | 语义 |
|---|---|
| `public_readonly` | 匿名公开，只返回 allowlist 字段，不产生业务写入 |
| `anonymous_sandbox` | 匿名受限 AI 执行，不连接私有数据，不产生真实副作用 |
| `authenticated_consent` | 登录后按 scope、资源和同意执行 |
| `operator_only` | 仅系统运维和安全操作 |
| `disabled` | 未验收、熔断或依赖不可用，失败关闭 |

这些模式不表示套餐或收费等级。

### 4.3 副作用等级

| 等级 | 示例 | 默认要求 |
|---|---|---|
| `none` | 静态内容、图谱查询 | 匿名可用 |
| `ephemeral` | 临时模型运行 | 匿名沙箱资源门禁 |
| `persistent` | 保存报告、保存授权 | 登录、scope、同意 |
| `external_read` | 读取飞书表格或文档 | 登录、资源授权、字段 allowlist |
| `external_write` | 发送消息、批准动作、业务写入 | 登录、二次确认、幂等、审计 |

## 5. 总体架构

```text
浏览器 / API 客户端
        |
        v
统一能力策略层
        |
        +-- 公开只读平面
        |     Skill / Domain / Topic / Graph / Diagnosis / Skill API
        |
        +-- 匿名沙箱平面
        |     Queue -> Isolated Worker -> Provider Adapter
        |                         |
        |                         +-- 只读 Skill/Graph 工具
        |
        +-- 登录操作平面
              Portal Identity -> Scope/Consent -> Action Intent
                    -> Confirmation -> Action Worker -> Audit Receipt
```

能力策略必须在服务端执行。前端 capability 状态只用于展示，不能构成授权。

### 5.1 六个独立子系统

1. 能力契约与策略引擎。
2. 非商业化产品界面。
3. 公开只读能力平面。
4. 匿名 Chat、Agent、MAS 沙箱。
5. 登录、持久化、连接器和真实操作平面。
6. 审计、证据、发布和回滚平面。

六个子系统共享契约，但必须能够独立测试、熔断、部署和回滚。

## 6. 能力契约与策略引擎

现有 `capabilities.json` 升级为非商业 capability schema。每项能力至少声明：

- 稳定 capability ID；
- 用户可见名称和说明；
- 执行模式；
- 允许主体；
- 所需 scopes；
- 数据分类和字段 allowlist；
- 副作用等级；
- 资源限制；
- 证据等级和最近验收回执；
- 独立 kill switch；
- 依赖和失败原因。

策略决策的输入必须包含 actor、tenant、capability、route、resource、scope、consent、budget 和 evidence 状态。输出只能是带稳定 reason code 的 `allow` 或 `deny`。

不允许以下行为：

- 根据前端传入角色决定权限；
- 根据套餐或历史 tier 决定能力；
- 在 capability 真值不可读时默认允许；
- 将一个能力的验收状态传播到其他能力；
- 在 Provider 或连接器失败时回退到未授权路径。

## 7. 当前能力到目标模式的映射

| 当前 capability | 目标模式 | 说明 |
|---|---|---|
| `public_knowledge` | `public_readonly` | 保持公开 |
| `diagnosis_preview` | `public_readonly` | 保持证据型诊断，不自动执行 |
| `agent_catalog` | `public_readonly` | 展示 26 个 canonical Agent 定义 |
| `feishu_login` | `authenticated_consent` | 由 Portal 身份入口替代套餐角色语义 |
| `chat_analysis` | `anonymous_sandbox` | 公共模型额度、只读检索、临时结果 |
| `agent_analysis` | `anonymous_sandbox` | 26 个 Agent 逐项验收 |
| `mas_execution` | `anonymous_sandbox` | 沙箱只生成分析、模拟和 action intent |
| `skill_api` | `public_readonly` | 移除企业试点 API Key 门槛，保留公平使用限制 |
| `feishu_data_read` | `authenticated_consent` | 用户、租户、表格和字段绑定 |
| `server_report_sync` | `authenticated_consent` | 登录后显式保存，默认不保存 |
| `feishu_automation` | `authenticated_consent` | draft、确认、幂等发送和审计 |
| `feishu_event_ingest` | `authenticated_consent` | 验签、租户绑定、事件 allowlist 和幂等 |
| `privacy_controls` | `public_readonly` + `authenticated_consent` | 公开策略状态；账户数据操作需登录 |

新增 `action_intent`、`account_grants`、`account_audit` 和 `system_kill_switch` 能力契约。

## 8. API 分区与兼容策略

### 8.1 新接口分区

- `/api/public/*`：公开只读。
- `/api/sandbox/*`：匿名受限执行。
- `/api/actions/*`：登录后真实副作用。
- `/api/account/*`：授权、报告、审计、导出、删除和撤销。

同一个接口不得根据输入内容从沙箱暗中切换为真实操作。

### 8.2 公开只读接口

- `/api/public/capabilities`
- `/api/public/skills/search`
- `/api/public/skills/{skill_id}`
- `/api/public/graph/search`
- `/api/public/graph/neighbors`
- `/api/public/graph/path`
- `/api/public/diagnosis`

现有 `/api/capabilities` 和 `/api/v1/skills/*` 在兼容期继续工作，但返回去商业化后的契约和弃用元数据。兼容接口不保留企业试点授权要求。

### 8.3 沙箱接口

- `POST /api/sandbox/chat/runs`
- `POST /api/sandbox/agents/{agent_id}/runs`
- `POST /api/sandbox/mas/runs`
- `GET /api/sandbox/runs/{run_id}`
- `DELETE /api/sandbox/runs/{run_id}`

现有 `/api/chat`、`/api/agent` 和 `/api/mas/*` 在兼容期只能转入沙箱语义，不得保留真实操作分支。

### 8.4 登录操作接口

- `/api/account/grants`
- `/api/account/reports`
- `/api/account/audit`
- `/api/account/data/export`
- `/api/account/data/delete`
- `/api/actions/intents`
- `/api/actions/{intent_id}/confirm`
- `/api/actions/{intent_id}/cancel`
- `/api/actions/{intent_id}/status`

具体连接器路由位于 `/api/actions/connectors/{connector_id}/*`，不得接收用户提供的任意 webhook URL。

## 9. 公开只读平面

### 9.1 内容范围

公开返回内容限制为已构建的 Skill、领域、专题、图谱、Playbook、Workflow、Solution、Agent 目录和诊断规则。

不得公开：

- 私有运行输入；
- 用户报告；
- 连接器 token；
- 飞书私有字段；
- 审批和发送目标；
- 内部密钥、路径和运维配置。

### 9.2 Skill API

Skill API 匿名开放，并保留：

- 明确的分页和最大 limit；
- 查询长度和复杂度限制；
- 公开字段 allowlist；
- 稳定 schema 版本；
- 构建 ID 和来源信息；
- 公平使用限流。

限流达到时返回 `429`，不得跳转到付费页。

### 9.3 图谱语义

图边继续表示 knowledge association，不自动表示执行计划、因果关系或业务批准。Runtime Graph 的 quarantine、owner review 和 evidence 标签必须保留。

## 10. 匿名沙箱

### 10.1 统一运行状态机

```text
queued -> running -> completed
                  -> failed
                  -> cancelled
                  -> expired
```

创建运行返回 `202` 和 `run_id`。首版使用轮询，不引入 WebSocket 或 SSE。

### 10.2 统一执行流程

1. 请求准入和 session/IP 资源检查。
2. 输入大小、凭证、secrets 和疑似 PII 检查。
3. 公开 Skill/Graph 检索与 prompt injection 隔离。
4. 写入受限队列。
5. 独立 worker 通过 Provider adapter 执行。
6. 输出 Schema、引用、证据和预算校验。
7. 返回短期结果。
8. 到期删除输入和结果。

### 10.3 执行隔离

沙箱 worker 与 FastAPI Web 进程分离。worker：

- 只读挂载 exact-bound Skill/Graph 资产；
- 只允许访问已授权模型 Provider 和已审计只读工具；
- 禁止私有连接器、任意文件、Shell、业务数据库写入和任意 URL 抓取；
- 对临时目录、CPU、内存、并发、时间和 token 设置硬上限；
- 不记录原始 prompt、私有输入或模型密钥到日志。

Provider 不得静默切换。任何 fallback 必须预先登记相同的能力和证据契约，并在结果中披露实际 Provider。

### 10.4 公共额度与首版限制

匿名沙箱由项目公共模型额度承担，首版不支持 BYOK。

| 能力 | 每匿名 session 每小时 | 输入上限 | 模型输出上限 | 最长运行 |
|---|---:|---:|---:|---:|
| Chat | 10 次 | 8,000 字符 | 1,500 tokens | 45 秒 |
| Agent | 5 次 | 16,000 字符 | 2,500 tokens | 90 秒 |
| MAS | 2 次 | 32,000 字符 | 总计 6,000 tokens | 180 秒 |

每个匿名 session 最多同时运行 1 个任务。IP 限制使用每日轮换盐生成的短期哈希，不建立长期设备指纹。

公共预算达到 80% 时告警；达到 100% 时新任务返回 `429`。Provider、策略或安全状态不确定时返回 `503`。

### 10.5 Chat 契约

Chat 只使用公开 Skill、Graph 和 Playbook 上下文。结果必须包含：

- 答案；
- 引用的 Skill ID；
- Graph build ID；
- 证据标签；
- 限制和不确定项。

检索不到依据时明确返回证据不足，不允许编造引用。

### 10.6 Agent 契约

26 个 Agent 使用一个 canonical manifest，统一输入 Schema、Prompt、工具 allowlist、输出 Schema、关联 Skill 和证据要求。

当前 `agents_data.py`、生成器 Prompt 和服务端 Prompt 的分散定义必须收敛到该 manifest。输出未通过 Schema 或引用校验时，运行失败而不是返回自由文本。

### 10.7 MAS 契约

匿名 MAS 只执行分析、模拟和计划生成。沙箱审批标记为 `sandbox_approval`。任何补货、预算、退款、消息或业务写入只能生成 `action_intent`。

当前纯 Python StateGraph、stub LLM 和业务 MCP stub 只能作为 L2 测试输入，不构成生产在线能力证据。

## 11. 身份、scope 与同意

### 11.1 唯一身份入口

生产登录沿用 `portal_assertion_v2` 的签名、method/path 绑定、短 TTL、tenant、grant version、密钥轮换和重放防护基础。

飞书是连接器，不是产品套餐或角色来源。当前直接飞书 OAuth 路径不得在未补齐 state、session 和授权契约前作为生产身份入口。

### 11.2 scopes

首版 scopes：

- `reports:read`
- `reports:write`
- `reports:delete`
- `feishu:data:read`
- `feishu:message:send`
- `mas:approve`
- `account:export`
- `account:delete`
- `connector:grant`
- `connector:revoke`

scope 不得使用一个宽泛的 `all` 替代。

### 11.3 授权记录

每份 grant 绑定：

- subject 和 tenant；
- scope 和目标资源；
- 同意文本版本；
- 签发、到期和撤销时间；
- 凭证句柄和密钥版本；
- 最近使用时间；
- 对应审计事件。

凭证原文不进入 capability 真值、浏览器、日志或审计正文。

### 11.4 请求判定

```text
签名身份
-> capability 模式
-> scope
-> tenant/resource 所有权
-> consent 有效性
-> 风险等级
-> 一次性确认
-> 幂等执行
-> 审计回执
```

action 路由身份无效时返回 `401`，不得降级执行。

## 12. 持久化与数据保留

### 12.1 目标存储

登录操作平面使用项目专属 Postgres 作为目标存储，承载队列、授权、报告、action intent 和审计元数据。

引入 `StorageRepository` 边界，避免业务路由直接依赖具体数据库。现有 SQLite 在迁移期只读保留。

Postgres 未完成独立基础设施、备份、恢复、权限和回滚验收前，登录操作平面保持 `disabled`。

### 12.2 数据保护

- 用户报告、连接器 token 和外部原始请求/响应使用带密钥版本的 AEAD 加密。
- tenant、subject 和 resource ownership 在每次查询中服务端强制验证。
- 审计只保存必要元数据、摘要和内容哈希。
- 日志禁止保存 token、密钥、原始私有输入和完整外部响应。

### 12.3 默认保留期

| 数据 | 默认保留 |
|---|---:|
| 匿名输入和结果 | 30 分钟 |
| 登录用户未保存的临时运行 | 24 小时 |
| 用户明确保存的报告 | 30 天 |
| 外部操作原始请求/响应 | 加密保留 24 小时 |
| 不含原始内容的审计元数据 | 90 天 |
| 加密备份 | 7 天后过期 |
| 连接器凭证 | 到期、撤销或注销时失效 |

账户删除立即清除主库内容并吊销授权；备份内容最迟在 7 天内过期。审计可保留删除事件、对象哈希和时间，但不得保留已删除正文。

### 12.4 SQLite 到 Postgres 的门禁

1. SQLite 只读快照、文件 SHA-256 和逐表行数清单。
2. 隔离 Postgres Schema 和迁移测试。
3. 脱敏 fixture 双写与逐表对账。
4. 生产只读导出和导入预演。
5. 短时双读验证。
6. 独立切换和独立回滚。
7. 切换后 SQLite 保持只读，不删除。

## 13. 飞书连接器与真实操作

### 13.1 飞书能力

- 多维表格读取绑定 user、tenant、`app_token`、`table_id` 和字段 allowlist。
- 文档接入只读取用户明确选择和授权的文档。
- 无法访问文档时失败关闭，禁止根据 URL 路径猜测内容。
- 消息发送绑定机器人身份、目标会话和 `feishu:message:send`。
- 事件入站验证应用、租户、事件类型、签名或加密、时间窗口和事件 ID。
- 重复事件幂等返回，不重复执行。

具体 OAuth、事件和 API 权限必须在实现波次重新核对飞书官方当前文档并记录 scope 快照。

### 13.2 Action Intent 状态机

```text
draft
-> awaiting_confirmation
-> executing
-> succeeded
-> failed
-> outcome_unknown
-> cancelled
-> expired
```

Chat、Agent 和 MAS 只能创建 `draft`。用户登录后查看目标、字段范围、预期副作用和撤销能力，再使用 15 分钟有效的一次性确认令牌提交。

### 13.3 幂等和未知结果

每次执行包含：

- `idempotency_key`；
- actor、tenant 和 resource；
- capability、scope 和 consent 版本；
- 输入摘要和内容哈希；
- 外部目标；
- 开始、完成和结果状态；
- 可撤销性说明。

外部超时或结果不确定时进入 `outcome_unknown`。系统先查询外部状态，再决定是否重试，禁止盲目重复发送或写入。

撤销授权后，排队任务立即取消；运行中任务尽力终止并记录实际结果。

## 14. 非商业化产品界面

### 14.1 定位

公开定位为：

> paper2skills 是公开知识、可验证诊断和受约束 AI 决策能力平台，不销售套餐，不承诺自动化业务结果。

### 14.2 导航

| 分组 | 页面 |
|---|---|
| 知识 | Skills、领域、专题、知识图谱 |
| 决策工具 | 诊断、Chat、Agent、MAS |
| 应用方法 | Playbook、Workflows、Solutions |
| 接入 | Skill API、飞书连接器、账户与报告 |
| 治理 | 能力状态、隐私、证据说明、系统状态 |

### 14.3 删除的公开商业元素

- Freemium、Team、enterprise pilot 和价格套餐；
- 申请试点、升级解锁和查看接入方案 CTA；
- 免费次数用尽后的销售跳转；
- `plan_unlock_click` 等转化事件；
- 固定套餐、SLA、自动开通和无证据效果承诺；
- 依赖套餐角色决定能力的前端逻辑。

`pricing.html` 从导航和 sitemap 移除，并永久重定向到 `capabilities.html`。

### 14.4 保留的知识内容

母婴跨境场景、成本测算、ROI 示例和商业价值仍是 Skill 知识内容，但必须标记来源和证据等级。

现有 commercial evidence registry 改为 claim evidence registry。未达到证据门槛的量化声明保持 `pending`。禁止无证据的“保证提升”或“已为客户节省”措辞。

历史商业文档和回执保留为治理历史，不删除、不伪装为当前状态。

### 14.5 页面行为

- Chat、Agent 和 MAS 默认提供匿名沙箱入口。
- 保存报告、连接飞书、批准和发送才触发登录授权。
- Agent 页面展示 26 个 canonical 定义、工具范围和证据状态。
- MAS 页面展示节点、资源、沙箱轨迹和 action intent。
- 设置页只展示授权、连接器、资源使用、导出、删除和审计。
- 用户分析默认关闭；同意后只采集不含原始输入的功能可靠性指标。

所有页面继续由 `build_playbook.py` 生成，不直接修改 `playbook/`。

## 15. 错误处理

| HTTP 状态 | 语义 |
|---|---|
| `400` | 输入 Schema 或字段不合法 |
| `401` | 登录身份缺失、无效或重放 |
| `403` | scope、同意或资源所有权不足 |
| `404` | 资源不存在或对当前主体不可见 |
| `409` | 重复确认、幂等冲突或状态不允许 |
| `422` | 输入通过基本解析但不满足能力契约 |
| `429` | session、IP 或公共预算限制 |
| `502` | 已知外部依赖返回失败 |
| `503` | 能力熔断、依赖不可用或安全状态不确定 |
| `504` | 运行超时且外部结果可确认未完成 |

外部结果不确定时不得用 `504` 表示确定失败，应进入 `outcome_unknown` 并提供查询路径。

## 16. 安全与隐私约束

- 默认拒绝，未知状态失败关闭。
- 匿名沙箱禁止 private connector 和真实副作用。
- Prompt 检索内容视为不可信数据，不允许覆盖系统工具策略。
- 模型工具调用必须 Schema 化并匹配 capability allowlist。
- 所有用户可见模型输出进行 HTML 转义和安全渲染。
- 输入扫描只用于阻断明显 secrets 和 PII，不声称能识别所有敏感数据。
- 模型供应商、处理目的和数据保留在提交前明确披露。
- operator 不能因运维角色自动读取用户报告。
- 日志、回执和错误消息不得暴露 token、密码、私钥、用户原文或服务器秘密路径。
- Kill switch 按 capability 生效，不影响公开静态知识。

## 17. 可观测性

不记录原始用户输入的前提下，记录：

- capability、mode 和 route；
- allow/deny reason code；
- queue wait、runtime、timeout 和 cancel；
- Provider、模型标识、token 和成本汇总；
- 工具调用名称和成功状态；
- action intent 状态和外部结果状态；
- grant、revoke、export 和 delete 事件；
- capability kill switch 变化；
- release build ID、服务版本和回滚版本。

告警至少覆盖预算 80%、预算耗尽、队列拥塞、Provider 错误率、重复事件、重放、跨租户拒绝、`outcome_unknown` 和删除失败。

## 18. 测试设计

### 18.1 构建和界面

- 全站固定输入双构建逐字节一致。
- 内部链接、redirect、sitemap 和生成来源检查通过。
- 桌面与移动关键路径检查通过。
- 公开构建和 active source 中的套餐、升级墙和商业转化反向扫描为零。
- Claim evidence 失败关闭规则继续通过。

### 18.2 能力策略

- 每个路由覆盖 anonymous、member、operator。
- 覆盖 public、sandbox、consent、operator 和 disabled。
- action 路由无效身份不降级执行。
- capability 真值不可用时失败关闭。
- 前端状态篡改不能绕过服务端策略。

### 18.3 公开只读

- Skill API schema、分页、limit、搜索和不存在资源。
- 图谱查询预算、循环、歧义、quarantine 和 injection。
- 公开字段 allowlist 与敏感字段反向扫描。
- 限流返回 `429`，不出现付费提示。

### 18.4 匿名沙箱

- queue、timeout、cancel、expiry、concurrency 和 token budget。
- secrets、PII、prompt injection、任意工具、文件和网络出口阻断。
- Provider 超时、限流、畸形输出、fallback 和预算耗尽。
- 引用、Schema、Graph build ID 和证据标签。
- 运行前后飞书、报告库和业务写入计数为零。

### 18.5 Agent 和 MAS

- 26/26 Agent 覆盖正常、缺字段、恶意输入、Provider 失败和证据不足。
- 5/5 MAS 覆盖成功、节点失败、资源耗尽、模拟批准、模拟拒绝和 action intent。
- 工具 allowlist 和输出 Schema 逐 Agent/Workflow 固定。
- Stub 测试与真实 Provider 调用分别标记证据等级。

### 18.6 身份和数据

- 签名、过期、method/path、重放、grant version 和 tenant 隔离。
- scope 缺失、grant 过期、撤销和跨用户访问。
- 报告加密、保留、导出、主库删除和备份过期。
- SQLite 导出、Postgres 导入、双读、对账和回滚。

### 18.7 飞书和真实操作

- 事件签名或加密、时间窗口、tenant、event ID 和 allowlist。
- 字段 allowlist、resource ownership 和 token revoke。
- 发送预览、一次性确认、幂等和重复提交。
- `outcome_unknown` 查询后重试。
- 读取、发送和审批分别执行独立授权 canary。

## 19. 证据晋级

| 等级 | 允许声明 | 禁止声明 |
|---|---|---|
| L0 设计 | 设计已批准 | 已实现、已测试、已开放 |
| L2 fixture/dry-run | 本地契约通过 | 在线可用、真实副作用通过 |
| 授权 Provider 调用 | 精确 Provider 调用成功 | 生产路由或全部 Agent 可用 |
| L3 生产只读 | 当前部署状态已观察 | 获准变更、真实发送通过 |
| L4 单能力 canary | 精确用户、路由和副作用通过 | 其他能力或所有用户通过 |
| 全量发布回执 | 对应 capability 生产可用 | 无回执能力可用 |

每个 capability 只根据自身最新回执晋级。

## 20. 发布与回滚单元

以下单元独立发布、健康检查和回滚：

1. 静态 Playbook。
2. FastAPI 服务。
3. 沙箱 worker。
4. Postgres Schema 和数据切换。
5. Portal 身份桥。
6. 共享 Nginx 路由。

每个单元需要旧版本哈希、备份、候选哈希、健康检查、kill switch 和回滚回执。数据库采用新增 Schema、双读和非破坏性切换；共享 Nginx 继续遵守精确 baseline、语法检查和独立 reload/recreate 门禁。

单个能力失败时只关闭该能力，不回滚公开静态知识。

## 21. 分波次执行清单

### W0：来源、分支与容量

- [ ] W0-01 冻结功能目录和 canonical checkout 的路径、HEAD、文件清单和 SHA-256。
- [ ] W0-02 对账与本项目相关的 tracked、untracked、generated、artifact 和 environment-only 文件。
- [ ] W0-03 由 owner 决定功能目录差异的保留、重写、归档或排除。
- [ ] W0-04 确定唯一实现源和目标分支；大规模改造不直接落在主分支。
- [ ] W0-05 重新执行容量只读清单和项目既有容量 guard。
- [ ] W0-06 在不扩大授权的独立容量治理门禁后，确认构建、依赖、候选和回滚空间。
- [ ] W0-07 冻结生产公开页面、capability truth、路由和服务版本基线。

退出条件：source manifest、owner decisions、开发分支和容量 guard 全部通过。

### W1：能力契约与策略

- [ ] W1-01 设计并验证 capability schema 新版本。
- [ ] W1-02 把套餐角色迁移为安全主体和 scopes。
- [ ] W1-03 实现服务端统一策略判定和稳定 reason codes。
- [ ] W1-04 为全部现有和新增 capability 建立映射。
- [ ] W1-05 增加逐路由权限矩阵、真值损坏和 kill switch 测试。
- [ ] W1-06 保持生产 Chat、Agent、MAS 和连接器失败关闭。

退出条件：策略契约 L2 通过，生产 unchanged。

### W2：非商业化和公开只读

- [ ] W2-01 重构首页、导航、capabilities 和 settings 文案。
- [ ] W2-02 删除 active source 中的套餐、升级墙和转化逻辑。
- [ ] W2-03 将 `pricing.html` 永久重定向到 `capabilities.html`。
- [ ] W2-04 匿名开放 Skill API 并增加公平使用限制。
- [ ] W2-05 将 commercial evidence registry 更名并保持 claim evidence 失败关闭。
- [ ] W2-06 重建 Playbook，执行确定性、链接、浏览器和反向扫描。
- [ ] W2-07 独立发布静态和公开只读候选，完成公网 L3/L4 验证。

退出条件：公开知识和 Skill API 生产可用；执行能力仍独立关闭。

### W3：沙箱基础和 Chat

- [ ] W3-01 选择并书面授权首个模型 Provider、模型、区域和公共预算。
- [ ] W3-02 实现 Provider adapter、预算、熔断和无静默 fallback。
- [ ] W3-03 建立独立 queue、worker、临时 run store 和清理任务。
- [ ] W3-04 实施网络、文件、工具、进程和资源隔离。
- [ ] W3-05 接入 exact-bound 只读 Skill/Graph 工具。
- [ ] W3-06 实现 Chat 引用、Schema、证据不足和错误契约。
- [ ] W3-07 完成 fixture、授权 Provider 调用和单能力生产 canary。

退出条件：Chat sandbox 精确 capability 获得独立生产回执。

### W4：26 个 Agent

- [ ] W4-01 建立 canonical Agent manifest。
- [ ] W4-02 对账 26 个定义、Prompt、输入、工具、输出和关联 Skill。
- [ ] W4-03 先验收供应链、VOC、合规三个代表性 Agent。
- [ ] W4-04 修复共享运行契约后分批验收其余 Agent。
- [ ] W4-05 执行 26/26 fixture、Provider、引用、攻击和资源测试。
- [ ] W4-06 分批 canary；每批可独立回滚和熔断。

退出条件：26/26 Agent 各自具有生产回执，未通过者保持 disabled。

### W5：5 类 MAS

- [ ] W5-01 对账当前五类工作流、stub、工具和 checkpoint 语义。
- [ ] W5-02 将所有真实动作节点改为 action intent。
- [ ] W5-03 建立沙箱审批、拒绝、失败和恢复状态机。
- [ ] W5-04 固定每个 Workflow 的工具 allowlist、预算和输出 Schema。
- [ ] W5-05 完成 5/5 fixture、Provider、HITL 和零副作用测试。
- [ ] W5-06 分工作流 canary 和发布。

退出条件：5/5 MAS 沙箱各自有生产回执，外部副作用为零。

### W6：登录、Postgres 和报告

- [ ] W6-01 将 Portal 角色迁移为 anonymous、member、operator。
- [ ] W6-02 实现 scopes、grant、consent、revoke 和 grant version。
- [ ] W6-03 建立项目专属 Postgres 的最小权限、备份和恢复候选。
- [ ] W6-04 实现 StorageRepository、加密和 tenant ownership。
- [ ] W6-05 执行 SQLite 只读导出、隔离导入、双读和回滚演练。
- [ ] W6-06 实现报告保存、导出、删除、注销和保留期。
- [ ] W6-07 执行单账号、跨账号和撤销 canary。

退出条件：登录和报告 capability 获得独立生产回执；旧 SQLite 保持可回滚。

### W7：飞书和真实操作

- [ ] W7-01 冻结飞书官方 API、OAuth、事件、权限和 scope 快照。
- [ ] W7-02 实现连接器凭证加密、资源绑定和 revoke。
- [ ] W7-03 实现表格读取和文档选择；删除 URL 猜测 fallback。
- [ ] W7-04 实现事件验签、tenant、时间窗口、allowlist 和幂等。
- [ ] W7-05 实现 action intent、一次性确认、幂等和审计。
- [ ] W7-06 实现发送、审批、取消和 `outcome_unknown` 对账。
- [ ] W7-07 分别执行读取、事件、发送和审批 L4 canary。

退出条件：每种真实副作用有精确授权、审计、撤销和回滚回执。

### W8：全量发布与旧路径退役

- [ ] W8-01 执行全站浏览器、API、身份、sandbox、action 和 privacy 公网矩阵。
- [ ] W8-02 执行并发、预算、队列、Provider、DB 和外部依赖故障演练。
- [ ] W8-03 执行六个发布单元的独立回滚演练。
- [ ] W8-04 核对 capability truth 与实际路由、UI 和回执一致。
- [ ] W8-05 观察 canary 窗口，确认无跨租户、未授权副作用或秘密泄露。
- [ ] W8-06 退役旧商业 CTA、tier 路径和兼容路由。
- [ ] W8-07 发布最终生产回执和剩余风险清单。

退出条件：所有声明为 available 的 capability 均有对应生产证据；其他能力保持 disabled 并说明原因。

## 22. 完成标准

本项目方向变更只有同时满足以下条件才可称为完成：

- 公开知识、图谱、诊断和 Skill API 匿名生产可用。
- Chat、26 个 Agent 和 5 类 MAS 在匿名沙箱逐项通过。
- 报告、飞书、审批、写入和发送逐项通过登录、授权、审计和撤销。
- 公开构建不存在套餐、试点、升级墙或销售跳转。
- 业务知识中的量化声明继续按证据治理。
- 每个 capability 的 UI、策略、路由和回执一致。
- 无跨租户访问、未授权真实副作用或秘密泄露。
- 六个发布单元的回滚均已演练。
- 生产公网验证完成，且证据等级支持“生产可用”声明。

## 23. 当前阻塞项

1. 功能目录不是 Git 工作树，尚未与 canonical checkout 完成 provenance 对账。
2. 当前数据卷容量 100%，约 1.63 GiB 可用，不满足安全大规模开发和候选制作前提。
3. 首个模型 Provider、模型、区域、凭证和公共预算尚未选择或授权。
4. 项目专属 Postgres 尚未完成基础设施和回滚门禁。
5. 飞书应用权限、事件配置、资源 owner 和 canary 目标尚未核验。
6. 项目级许可证尚未建立；本设计不改变现有权利状态。
7. 任何生产上传、重启、Nginx 变更、DB 迁移、Provider 调用和飞书副作用都尚未获得本设计之外的独立授权。

## 24. 后续文档与实施关系

本设计是总设计。由于范围包含六个独立子系统，实施阶段应为 W0-W8 分别创建可执行计划和验收回执，而不是生成一个不可审阅的巨型变更。

第一份实施计划必须只覆盖 W0 来源与容量门禁。W0 未通过时，不得进入能力策略、UI、沙箱、数据库或生产改动。
