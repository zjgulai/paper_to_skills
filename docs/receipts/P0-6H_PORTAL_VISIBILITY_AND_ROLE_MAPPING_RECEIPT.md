# P0-6H Portal 可见性与角色映射验收回执

日期：2026-08-14  
目标：腾讯云 CVM 上海 `101.34.52.232` / `https://skills.lute-tlz-dddd.top/`  
证据等级：L3 production read-only  
审计执行：**COMPLETE**  
角色映射验收：**NO-GO**  
P0-6 总门禁：**NO-GO**

## 1. 授权与边界

本门禁只授权读取共享 Portal、skills 入口与 `p2s-service` 的身份契约，执行匿名与负向 HTTP 探针、现有本地契约测试和浏览器可见性验收，并形成差距清单。

明确未授权且未发生：修改 Portal/Nginx/服务/静态文件，reload/restart/recreate Docker 或 systemd，创建或修改账号，读取/输出密码哈希、Cookie、token 或 secret，提交登录，修改数据库、报告、用量、身份或保留数据。

## 2. 生产身份链事实

### 共享 Portal

生产 `lute_portal_auth` 健康运行，源码 SHA-256 为 `d5ba39a919c51d0bbc92289c27cd51951f8c290ae8416e4d6b293d170e449f2c`。只读源码审计确认：

- Portal Session 使用 HMAC 签名和有效期检查；
- token payload 只有 `sub`、`iat`、`exp`，没有 tier/role/tenant；
- `/portal/auth` 鉴权成功只返回空 HTTP 204，不返回用户或 tier 响应头；
- 凭据文件只读挂载、权限 `0600`，当前有 1 条记录；本门禁未读取用户名或密码哈希；
- 未观察到普通用户、企业试点用户或角色授予注册表。

### Nginx 桥接

`auth_request /_portal_auth` 只把 Cookie、Host 与 Nginx 自生成的原始 URI交给 Portal。没有 `auth_request_set` 身份变量，也没有把 Portal subject/tier 转发给 `p2s-service`。skills 域客户端 `X-Original-URI` 拒绝规则继续生效，伪造探针返回 400。

### paper2skills 消费端

生产 drop-in 固定 `P2S_IDENTITY_MODE=visitor_only`。`p2s-service` 只在独立 `feishu_oauth` 模式读取 `p2s_auth`，不消费 `lute_portal_session` 或 Portal 用户/tier 头；当前 `/api/capabilities` 固定返回：

```text
current_role=visitor
authenticated=false
identity_mode=visitor_only
identity_contract=portal_visitor_fail_closed
```

因此，Portal 登录目前只控制“页面能否进入”，不能把用户映射为 `feishu_user` 或 `enterprise_pilot`。

## 3. 对抗性角色探针

以下五种请求全部保持相同 visitor-only 投影：

1. 匿名；
2. 伪造 `p2s_auth` Cookie；
3. 伪造 `lute_portal_session` Cookie；
4. 伪造常见 Portal 用户/tier 请求头；
5. 伪造 Bearer。

所有变体均为 HTTP 200、`authenticated=false`、`feishu_data_read.action_enabled=false`。无效 Portal Cookie 访问页面仍返回 302。结论是：**身份伪造失败关闭 PASS，但这不能升级为真实登录角色已验收。**

本地现有 42 项服务/页面/入口契约通过；本次使用标准库 `unittest discover` 运行，没有安装或修改依赖。

## 4. 匿名可见性与真值冲突

| 真值源宣称访客可用的表面 | 公网匿名结果 | 对账 |
|---|---:|---|
| 根入口/总览 | 302 | 不一致 |
| 证据型诊断 UI | 302 | 不一致 |
| 26 个 Agent 能力目录 | 302 | 不一致 |
| 领域页 | 302 | 不一致 |
| 主题页 | 302 | 不一致 |
| 图谱 | 302 | 不一致 |
| Playbook | 302 | 不一致 |
| Skill 列表与详情 | 200 | 一致 |
| 能力真值静态 JSON、build report | 200 | 一致 |
| `/api/capabilities` | 200 visitor-only | 一致 |

Portal 公开路径只覆盖 `/build-report.json`、`/assets/`、`/skills/` 与 `/api/`。因此 `public_knowledge` 和 `agent_catalog` 在 API 中显示 `action_enabled=true`，但多数承诺页面无法被匿名访客打开。这是明确的“真值源—入口策略”冲突。

## 5. 浏览器证据

生产浏览器验证与 HTTP 探针一致：

- 根页面、能力页和 Agent 页进入共享登录页；页面要求“超级管理员账号”，公开注册关闭；
- `/skills/index.html` 可匿名渲染，并显示“Portal 访客模式”；
- Skill 页侧栏链接到总览、诊断、Playbook、Agent、领域、主题与图谱，但点击目标会被登录页拦截，形成断裂的访客旅程。

浏览器没有登录态。未读取 Cookie、localStorage、账号或密码，未提交登录，临时标签已关闭。

## 6. 运行单元零漂移

门禁后重新核对：

| 对象 | 状态 |
|---|---|
| `p2s-service` | active/running；PID `1734095`；`NRestarts=0` |
| `lute_portal_auth` | healthy；StartedAt 不变；RestartCount `0` |
| `ai_video_nginx` | healthy；StartedAt 不变；RestartCount `0` |
| 服务/真值/drop-in/skills.conf/build | 六个 SHA-256 均与门禁前一致 |
| SQLite | integrity `ok`；`4 / 2 / 0 / 0` |
| Portal 凭据记录 | 仍为 1；未读取内容、未修改 |

## 7. 事实、推断与不确定项

### 事实

- 匿名和伪造身份输入全部失败关闭为 visitor-only。
- Portal token/响应没有 tier，Nginx 没有身份桥，`p2s-service` 固定 visitor-only。
- 真值源声明的多数访客页面被 Portal 302 拦截，仅 Skill/API/部分资产匿名公开。
- 当前没有证据证明存在普通登录或企业试点测试身份。

### 推断

- 即使使用现有 Portal 有效账号进入静态页面，`/api/capabilities` 仍会显示 visitor，因为当前服务不消费 Portal Session；该推断由生产源码、入口配置和 drop-in 三层共同支持，但本门禁没有用真实账号完成登录态运行证据。
- 当前单一共享管理员门禁适合保护内部页面，不足以承载商业产品的三角色资格模型。

### 不确定项

- Portal 后续应采用独立用户目录、企业租户目录还是外部 IdP；
- tier 的授予人、审批记录、撤销机制和审计日志；
- 匿名公开面最终应包含哪些页面；
- 现有超级管理员账号是否应继续访问 paper2skills，以及它应映射为何种产品角色。

## 8. 门禁结论与下一步

P0-6H 的只读验收执行完整，最大证据等级为 L3。安全结论是 **fail-closed PASS**；产品结论是 **role mapping NO-GO**。不能声称普通登录或企业试点已上线，也不能声称访客可以使用完整公开知识与诊断体验。

推荐下一独立门禁为 **P0-6I-A：匿名价值面最小公开候选**，范围仅限本地/隔离 staging：

1. 明确无需登录的页面清单；
2. 在 skills 专属入口生成精确 allowlist，不修改共享 Portal；
3. 增加“真值 allowed_roles 与匿名 HTTP 状态一致”契约测试；
4. 保留设置、报告历史、数据接入等敏感表面的 Portal 保护；
5. 不 reload、不部署，先输出可审阅候选与回滚设计。

之后另立 **P0-6I-B：签名身份与 tier 桥接候选**，必须先确定角色目录、授予/撤销/审计机制和三类独立测试身份。由于它涉及共享 Portal，执行前还需完成或合并评估 P0-S1 的共享鉴权头信任审计，不能直接上线。

## 9. 证据索引

- [`PORTAL_IDENTITY_CHAIN_AUDIT.json`](../../artifacts/p0-6h-portal-role-mapping-2026-08-14/PORTAL_IDENTITY_CHAIN_AUDIT.json)
- [`PUBLIC_ROLE_PROBE.json`](../../artifacts/p0-6h-portal-role-mapping-2026-08-14/PUBLIC_ROLE_PROBE.json)
- [`BROWSER_QA.md`](../../artifacts/p0-6h-portal-role-mapping-2026-08-14/BROWSER_QA.md)
- [`p0_6h_public_role_probe.py`](../../artifacts/p0-6h-portal-role-mapping-2026-08-14/p0_6h_public_role_probe.py)
