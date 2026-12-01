# P0-S1 共享 Portal 鉴权消费者只读影响审计回执

执行日期：2026-08-14  
授权范围：生产配置、Portal 契约与公网负向探针只读审计  
证据等级：L3-production-read-only  
结论：**P0-S1 PASS；P0-6I-B 生产激活 NO-GO**

## 1. 授权边界

本门禁只读取生产配置元数据和非秘密源码结构，并执行匿名、无效凭据和伪造身份的 GET/HEAD 类公网探针。未修改 `auth_gate.conf`、Portal、任一 server block、`p2s-service`、数据库、Docker 或静态站点；未 reload/restart；未读取或输出 Cookie、token、密码、密钥或 `skills-secret-headers.conf` 内容。

生产基线观察时间为 `2026-08-14T04:17:42Z`，公网矩阵完成时间为 `2026-08-14T04:23:48Z`。

## 2. 消费者盘点

生产共有四个有效 Portal auth_request 消费者：

| 域名 | 保护面 | 实现 |
|---|---|---|
| `lute-tlz-dddd.top` | `/systems.html` | 主 `nginx.conf` 内联 |
| `mkt.lute-tlz-dddd.top` | 全站 | 主 `nginx.conf` 内联 |
| `shopify.lute-tlz-dddd.top` | 全站 | 主 `nginx.conf` 内联 |
| `skills.lute-tlz-dddd.top` | 15 个继承位置 | server scope include `auth_gate.conf` |

关键结论是：只有 skills 直接 include 共享文件，另外三个消费者各自内联；但四者共用 `portal_auth:8787` 和 `ai_video_nginx`。因此修改 `auth_gate.conf` 不会自动升级全部消费者，而修改 Portal 契约或 reload 共享 Nginx 具有四站点影响面。

skills 当前有 35 个 location：20 个显式 `auth_request off`，15 个继承 Portal 门禁；`auth_request_set` 为 0，没有可信身份响应字段被捕获或传给后端。详见 [`SKILLS_AUTH_SURFACE.json`](../../artifacts/p0-s1-portal-auth-consumer-audit-2026-08-14/SKILLS_AUTH_SURFACE.json) 与 [`PRODUCTION_CONFIG_INVENTORY.json`](../../artifacts/p0-s1-portal-auth-consumer-audit-2026-08-14/PRODUCTION_CONFIG_INVENTORY.json)。

## 3. Portal 身份契约

Portal 源码结构审计确认：

- session claim 只有 `sub/iat/exp`；
- `/portal/auth` 成功返回空 204，失败返回 401；
- 没有 tier、role、tenant 或身份响应头；
- 没有角色授权目录、企业试点授予/撤销与审计路径；
- 匿名、无效 Cookie 和伪造身份头对 Portal 内部鉴权都返回 401。

现有 token 解析未观察到 claim key 集合的严格相等校验，因此“增加 claim 可能保持解析兼容”只能列为结构推断，不能当作生产兼容证据。当前登录标识可能是 email；直接把 `sub` 传给 p2s 会扩大个人数据传播面，候选应改用 audience-specific pseudonymous subject。

结构回执见 [`PORTAL_CONTRACT_AUDIT.json`](../../artifacts/p0-s1-portal-auth-consumer-audit-2026-08-14/PORTAL_CONTRACT_AUDIT.json)。

## 4. 公网对抗性矩阵

校正后的 29 项判定全部 PASS：

- 四个消费者对匿名、无效 Cookie、伪造身份头、伪造 Bearer 均未放行；
- apex 与 skills 的公开根页保持 200；
- 四个外部 `/_portal_auth` 均为 404；
- mkt/shopify 伪造 `X-Original-URI` 仍进入 Portal 302；
- skills 的有效 `/api/v1/skills/search` 对匿名及伪造 API Key 均返回后端 401；
- skills 伪造 `X-Original-URI` 返回 400；
- `/api/capabilities` 返回 `visitor / visitor_only / authenticated=false`。

另外只观察、不作可用性判定的三个 GET：飞书 schema 为 200，每日巡检和飞书回调为 405；它们证明请求抵达现有路由，不证明 POST 副作用安全或业务可用。

首次探针错误地用不存在的 `/api/v1/skills` 路由期待 Portal 302，实际得到后端 404。定位真实路由后改为 `/api/v1/skills/search?q=p0s1` 并以 API Key 401 为正确失败关闭结果；该校正没有生产变更。详见 [`FIRST_PROBE_EXPECTATION_CORRECTION.json`](../../artifacts/p0-s1-portal-auth-consumer-audit-2026-08-14/FIRST_PROBE_EXPECTATION_CORRECTION.json) 和 [`PUBLIC_CONSUMER_PROBE.json`](../../artifacts/p0-s1-portal-auth-consumer-audit-2026-08-14/PUBLIC_CONSUMER_PROBE.json)。

## 5. 活动基线与零变更证据

| 对象 | SHA-256 / 状态 |
|---|---|
| 主 `nginx.conf` | `f4bba23188178875ee8a1ae024ae1f8f2a863b6b8cf86c2ef8a3d53aaafd8cb1` |
| `auth_gate.conf` | `6a9da740db6d2b9c3b2e63ebc0f7d4285b73015482c36bbb498f7924cfca941e` |
| `skills.conf` | `d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d` |
| Portal `/app/app.py` | `d5ba39a919c51d0bbc92289c27cd51951f8c290ae8416e4d6b293d170e449f2c` |
| `ai_video_nginx` | running/healthy，restart 0 |
| `lute_portal_auth` | running/healthy，restart 0 |
| `p2s-service` | active/running，PID 1734095，NRestarts 0 |

本门禁没有生产写入。收尾时计划再次通过 `DDD.pem` 复核上述活动哈希，但当前工作区内该文件已不存在，SSH 在建立远端会话前失败，因此没有产生第二个远端后置快照。`2026-08-14T04:27:38Z` 的最终公网只读复核确认 skills 根页 200、设置页 Portal 302、capabilities 仍为 visitor-only，mkt/shopify 仍为 Portal 302；见 [`FINAL_PUBLIC_POSTFLIGHT.json`](../../artifacts/p0-s1-portal-auth-consumer-audit-2026-08-14/FINAL_PUBLIC_POSTFLIGHT.json)。证据上限仍严格保持 L3，不把缺失的第二 SSH 快照表述为已验证哈希零漂移。

## 6. 事实、推断与不确定项

### 事实

- 当前四消费者对本次负向输入保持失败关闭。
- Portal 只提供“会话有效/无效”，没有可供 p2s 使用的签名角色身份。
- 三个消费者内联 Portal auth，只有 skills include `auth_gate.conf`。
- p2s 生产能力真值仍为 visitor-only；普通登录和企业试点不可达。

### 推断

- Portal 在 204 上新增响应头可能不改变当前消费者的布尔鉴权，因为它们都未捕获响应头；仍必须做四消费者隔离和生产回归。
- 对 paper2skills 使用专用短时签名断言、假名 subject、audience 与 tier allowlist，能把身份桥从可伪造裸头收敛为可验证契约。

### 不确定项

- 没有普通登录与企业试点的独立生产测试身份，未验证真实有效会话的跨站兼容。
- 角色授予、撤销、过期、审计与断言重放控制尚未设计完成。
- 缺少最终 SSH 后置快照；当前状态以同一门禁早期基线和随后公网探针为证。

## 7. 门禁结论

P0-S1 的目标是识别共享消费者、证明当前负向失败关闭并界定身份桥影响面，这一目标已经达到，故 **P0-S1 PASS**。

但 P0-6I-B 不能直接进入生产：当前没有权威角色目录、签名 assertion schema、专用密钥轮换、Nginx 可信捕获和 p2s 验签。生产角色桥接继续 **NO-GO**。

下一独立门禁建议为 **P0-6I-B1：签名身份断言与三角色目录本地候选**。仅修改本地 Portal/p2s 镜像、测试和契约文档；不得部署、reload、修改共享 Nginx、创建生产账号或读取生产秘密。完整矩阵见 [`P0-S1_PORTAL_AUTH_CONSUMER_IMPACT_MATRIX.md`](../strategy/P0-S1_PORTAL_AUTH_CONSUMER_IMPACT_MATRIX.md)。
