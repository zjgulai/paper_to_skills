# P0-6A 能力与商业承诺对账表

更新日期：2026-08-13  
机器真值源：`paper2skills-services/capabilities.json`  
角色：访客 / 飞书登录用户 / 企业试点用户

> **P0-6C 覆盖说明（2026-08-13）**：三角色继续作为产品权限模型保留，但生产候选在 Portal 尚无签名身份契约前固定使用 `visitor_only`。飞书登录能力现为 `unavailable`；有效格式 Cookie 和 tier 不会在生产候选中升级角色。

> **P0-6H 生产只读复核（2026-08-14）**：生产 Portal Session 只有 `sub/iat/exp`，auth_request 不输出 subject/tier，Nginx 与 `p2s-service` 之间不存在身份桥；普通登录与企业试点角色仍不可达。另发现匿名入口只开放 `/skills/`、`/assets/`、`/api/` 和 build report，真值源标为访客可用的根页、诊断、Agent、领域、主题、图谱与 Playbook 实际返回 302。本表的角色能力是目标产品模型，不得外推为当前公网可见性证据。

> **P0-6I-A 候选说明（2026-08-14）**：已形成与本表 visitor 能力对齐的 skills 专属匿名 allowlist 候选，48 项契约、本地 12 页浏览器与生产运行时隔离 `nginx -t` 通过；但活动配置未切换，公网目标页面仍为 302。因此本表仍是目标权限模型，访客可见性只有候选证据，尚无激活后生产证据。普通登录与企业试点身份问题不在本候选范围内。

> **P0-6I-A2 生产说明（2026-08-14）**：匿名 allowlist 已受控激活，34 项公网正负矩阵和无登录浏览器验收通过；本表的 visitor 公开知识、诊断预览和 Agent 目录可见性现在有 L4 生产证据。该证据不提升身份等级：Portal 仍不传输 subject/tier，后端仍为 visitor-only，feishu_user 与 enterprise_pilot 继续不可达。

> **P0-S1 共享鉴权说明（2026-08-14）**：已只读盘点 4 个 Portal auth_request 消费者并通过 29 项匿名/伪造负向矩阵。只有 skills include `auth_gate.conf`，其余三个消费者内联；Portal 仍只有 `sub/iat/exp` 且不输出身份头，Nginx 未捕获身份字段。当前失败关闭通过不等于角色桥接可上线，P0-6I-B 继续 NO-GO。

> **P0-6I-B1 本地候选说明（2026-08-14）**：本地服务镜像已具备版本化签名断言、三角色合成目录、grant version/撤销和定向对抗测试，默认仍为 `visitor_only`。这只是 L2 候选；未部署 Portal issuer、Nginx 可信捕获、共享 replay store 或生产角色审批，故本表的 feishu_user 与 enterprise_pilot 生产可达性不变。

> **P0-6I-B3 隔离运行说明（2026-08-14）**：精确 Portal 源码基线、真实 Nginx 与 p2s 双 worker 已在服务器 stage-only 环境完成合成三角色和四 host 旧布尔鉴权 harness，活动生产单元零漂移。测试身份、Session secret、签名 key 和角色目录均为合成并已删除；生产仍固定 `visitor_only`，本表的普通登录与企业试点角色仍不可达。

> **P0-6I-B5 生产 canary 说明（2026-08-14）**：生产已显式启用 `portal_assertion_v2`，唯一现有 Portal 账号获得 24 小时 `feishu_user` grant；匿名、无效 Session、伪造 assertion 与重放继续失败关闭，`enterprise_pilot` grant 为 0。该证据只支持单账号 canary，不支持多账号、真实密码登录 UX、企业试点、Agent 在线执行或 SLA。完整回执见 [`P0-6I-B5_PRODUCTION_SINGLE_ACCOUNT_CANARY_RECEIPT.md`](../receipts/P0-6I-B5_PRODUCTION_SINGLE_ACCOUNT_CANARY_RECEIPT.md)。

## 判定规则

- `available`：端点或静态能力存在，已具备当前门禁的自动测试或构建证据。
- `pilot_only`：仅表示企业试点角色具备申请/配置资格；仍需 Bearer Key、字段白名单和书面范围。
- `unavailable`：页面不得提供可执行入口，后端固定失败关闭，不调用模型、不记录用量、不回退到演示结果。
- 飞书登录只证明身份，不自动获得企业试点角色。
- 当前生产候选更严格：Portal 用户统一按 visitor 失败关闭，尚不存在可用的飞书登录入口。

## 能力逐项对账

| 能力 | 真值状态 | 访客 | 飞书登录 | 企业试点 | 页面承诺 | 后端/构建证据 |
|---|---|---:|---:|---:|---|---|
| 公开知识库 | available | 可用 | 可用 | 可用 | 浏览 Skill、领域、主题、图谱和手册 | 全站静态构建与引用契约 |
| 证据型诊断预览 | available | 可用 | 可用 | 可用 | 返回事实边界、证据计划与缺口；缺数时无法确认 | `POST /api/diagnosis` 契约测试 |
| 26 个 Agent 能力目录 | available | 可用 | 可用 | 可用 | 只查看定义、输入字段和关联 Skill | `agents.html` 所有输入与运行按钮禁用 |
| 飞书 OAuth 登录与角色映射 | unavailable | 不可用 | 不可用 | 不可用 | 公开页不提供登录入口，不采集 open_id/tier | 默认 `P2S_IDENTITY_MODE=visitor_only`；登录与回调固定 503 |
| AI 知识库对话 | unavailable | 不可用 | 不可用 | 不可用 | 不提交问题、不调用模型 | `POST /api/chat` 固定 503 `capability_unavailable` |
| Agent 在线分析 | unavailable | 不可用 | 不可用 | 不可用 | 不执行本地演示、模型分析或替代结果 | `POST /api/agent` 固定 503；用量端点同步关闭 |
| 飞书多维表格只读 | pilot_only | 不可用 | 不可用 | 资格内 | UI 仍需 Key、字段白名单与书面范围；API Key 本身是运营方签发的服务端权益 | 设置页按角色锁定；API 校验 Bearer Key |
| Skill REST API | pilot_only | 不可用 | 不可用 | 资格内 | 不作为公开自助 API；API Key 本身是运营方签发的服务端权益 | Bearer Key 候选接口，生产权限另验 |
| 服务端报告同步 | available | 显式同意后 | 显式同意后 | 显式同意后 | 默认浏览器保存；远端默认 30 天 | 报告同意、会话隔离、导出删除测试 |
| 隐私导出与删除 | available | 会话范围 | 会话/账号范围 | 会话/账号范围 | 按匿名 session 或登录账号控制 | `/api/privacy/*` 契约测试 |
| 飞书卡片操作与进度推送 | unavailable | 不可用 | 不可用 | 不可用 | 不从公开页面推送、不接受未验签回调 | `/api/feishu-callback` 固定 503，不创建后台任务 |
| 飞书事件订阅入站 | unavailable | 不可用 | 不可用 | 不可用 | 不读取未授权文档、不因未验签事件调用模型 | `/api/feishu-event` 固定 503，不创建后台任务 |
| MAS 工作流执行 | unavailable | 不可用 | 不可用 | 不可用 | 不从公开页面触发 | `/api/mas/*` 失败关闭，未调用运行时 |

## 商业承诺对账

| 承诺项 | 当前允许表述 | 禁止表述 | 处置 |
|---|---|---|---|
| Agent 数量 | “26 个结构化 Agent 能力定义” | “26 个真实在线 Agent” | 广场降为能力目录；数量直接取当前 `AGENT_CATALOG` |
| AI 对话 | “在线分析未开放” | “DeepSeek V3 知识库助手可直接问答” | 输入、建议词、联网开关和发送按钮禁用 |
| Agent 执行 | “查看所需输入和关联 Skill” | “立即调用”“AI 真实分析” | 所有运行和输入控件禁用 |
| 链式调用/MAS | “仍需独立验收” | “多 Agent 串联执行”“MAS 失败后降级 AI” | 前端不再生成链式调用和降级代码 |
| 登录权限 | “Portal 身份尚未映射，当前统一访客模式” | “飞书登录即解锁 Team/企业能力” | 默认忽略 `p2s_auth`；登录与回调入口失败关闭 |
| 企业试点 | “书面范围内的资格，仍有附加门禁” | “固定套餐、自动开通、默认可用” | `pilot_only` 与 `action_enabled` 分开 |
| 配额 | “在线 Agent 不可用，因此不展示调用余额” | “公开版 10 次、Team 不限量” | Agent 用量端点失败关闭，设置页移除用量卡 |
| 数据接入 | “企业试点候选，只读字段白名单” | “数据不离开飞书”“保存即生效” | 设置页按角色锁定并披露服务端传输 |
| API Key | “仅接受运营方在服务端显式配置的 Key” | “任意 `p2s_` 前缀字符串可用” | 改为常量时间比对 `P2S_API_KEY(S)`，未配置时失败关闭 |
| 飞书自动化 | “签名与副作用审计完成后再开放” | “推送进度”“卡片确认即可执行”“分享文档自动生成” | 页面入口撤下；回调与事件端点固定失败关闭 |
| 支付/SLA | “范围评审后书面确认” | 固定价格、自助付款、自动开通、未验证 SLA | 定价页继续保持非套餐化 |

## 失败关闭链路

```text
共享 capabilities.json
        │
        ├── FastAPI /api/capabilities ── 生产候选固定 visitor；三角色仅保留为未来契约模型
        │
        ├── /api/chat、/api/agent、/api/mas/* ── unavailable → HTTP 503
        ├── /api/feishu-callback、/api/feishu-event ── 未验签 → HTTP 503
        │
        └── 静态生成器
              ├── capabilities.html 角色矩阵
              ├── chat.html 禁用输入与发送
              ├── agents.html 只读能力目录
              └── settings.html 非试点角色禁用凭据保存
```

## 尚未声明完成

- Portal 尚无签名身份/tier 契约；企业试点身份授予也无运营审批后台，因此生产候选不可到达 feishu_user 或 enterprise_pilot。
- 飞书数据和 Skill API 虽标记 `pilot_only`，但生产鉴权、日志与最小权限仍需独立验收。
- `/api/chat`、`/api/agent` 只有失败关闭契约，不代表已实现。
- 访客公开价值面已在 P0-6I-A2 获得 L4 激活证据；普通登录和企业试点仍没有身份传输、授予机制或测试身份，不得标记完成。
- P0-S1 已关闭共享消费者范围不明这一前置问题；下一步只能先做本地 P0-6I-B1 签名断言与角色目录候选，不能直接修改 Portal 或共享 Nginx。
- P0-6I-B1 已完成本地契约证明，但没有提高生产身份等级。下一步需在 P0-6I-B2 隔离环境证明 Portal issuer、可信 header 覆盖、p2s 验签和跨进程重放策略，再评估任何生产候选。
