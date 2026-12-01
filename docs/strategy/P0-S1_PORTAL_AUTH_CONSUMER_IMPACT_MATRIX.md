# P0-S1 共享 Portal 鉴权消费者影响矩阵

更新日期：2026-08-14  
证据等级：L3-production-read-only  
范围：Portal `auth_request` 消费面、身份断言兼容性、威胁与回滚前置设计  
结论：当前失败关闭 **PASS**；P0-6I-B 生产激活 **NO-GO**

## 1. 当前拓扑真相

“共享鉴权”并不等于四个站点都 include 同一文件。生产中只有 skills 域直接 include `auth_gate.conf`，另外三个消费者在主 `nginx.conf` 内联实现同一 Portal auth_request 契约；四者共享 Portal upstream 和同一个 Nginx 容器。

| 消费者 | 保护面 | 接入方式 | 当前匿名/伪造输入 | 身份字段消费 |
|---|---|---|---|---|
| `lute-tlz-dddd.top` | `/systems.html` | 主配置内联 | 302 到 Portal | 无 |
| `mkt.lute-tlz-dddd.top` | 全站 | 主配置内联 | 302 到 Portal | 无 |
| `shopify.lute-tlz-dddd.top` | 全站 | 主配置内联 | 302 到 Portal | 无 |
| `skills.lute-tlz-dddd.top` | 15 个继承位置 | server scope include | 页面 302；v1 API 由 API Key 返回 401 | 无 |

skills 另有 20 个 `auth_request off` 公开位置。客户端伪造 `X-Original-URI` 在 skills 域返回 400；mkt/shopify 的伪造头不会获得 bypass。四个外部 `/_portal_auth` 均为 404。

## 2. Portal 当前契约

- Session token 只有 `sub/iat/exp`；没有 `tier`、`role` 或 `tenant`。
- `/portal/auth`：有效会话返回空 204，无效会话返回 401。
- Portal 不返回身份响应头；Nginx 中 `auth_request_set` 数量为 0。
- `p2s-service` 因此无法区分普通登录用户与企业试点，继续固定 `visitor_only`。
- 当前登录入口读取 email/password，原样转发 `sub` 可能形成不必要的个人数据扩散；后续应使用面向受众的稳定假名 subject。

## 3. 对抗性威胁矩阵

| 攻击/故障 | 当前结果 | P0-6I-B 必须满足 | 失败策略 |
|---|---|---|---|
| 客户端伪造 `X-Portal-Subject/Tier/Tenant` | 四消费者仍要求 Portal 登录 | Nginx 必须清空并覆盖客户端同名头 | 不升级角色 |
| 伪造 Bearer/API Key | Portal 面 302；v1 API 401 | Portal 身份与 API Key 权限域继续分离 | 401/403 |
| 伪造 `X-Original-URI` 触发 bypass | skills 400；mkt/shopify 未绕过 | 不从客户端头决定 bypass | 400/拒绝 |
| 断言篡改、过期、错 audience | 当前无断言链 | 服务端验签 `aud/exp/version` | 公共能力降为 visitor；保护操作拒绝 |
| Portal 不可用/超时 | 保护页不能建立有效会话 | 保持 auth_request 失败关闭 | 保护页 5xx/拒绝，不放行 |
| tier 拼写或未知值 | 当前无 tier | 只接受真值源枚举 | visitor/拒绝，不宽松解析 |
| 企业权限已撤销但会话仍有效 | 当前无授权目录 | 短 TTL、撤销版本或在线授权检查 | 不允许继续企业权限 |
| 旧消费者未同步升级 | 三个消费者为内联配置 | 合同版本化；逐消费者回归 | 旧消费者仅保留布尔鉴权语义 |
| 断言密钥泄漏或轮换失配 | 当前无专用断言密钥 | 独立 assertion key、双 key 窗口、kid | 验签失败即拒绝升级 |
| 原始 email 进入 p2s 日志/DB | `sub` 可能是 email | 使用 audience-specific pseudonymous subject | 禁止原始 email 透传 |

## 4. 推荐的候选契约

Portal 不应只增加可被代理转发的裸 `X-Portal-Tier`。候选应产生短时、签名、面向 `paper2skills` 的身份断言：

```text
Portal session
  -> validate current session and role grant
  -> assertion {v, aud=paper2skills, sub=pseudonymous, tier, tenant?, iat, exp, jti?}
  -> Nginx captures only auth subrequest response
  -> Nginx clears/overwrites client identity headers
  -> p2s verifies signature + aud + exp + tier allowlist
  -> capabilities resolves visitor / feishu_user / enterprise_pilot
```

边界要求：

1. Portal session 签名密钥不得直接复用为 p2s assertion 密钥；优先使用可轮换 keypair 或专用对称密钥。
2. `/api/capabilities` 必须保持匿名可读：无断言时返回 visitor，有效断言才升级。不能直接套当前“401/204”的强制登录语义。
3. Nginx 只传输其从 subrequest 响应捕获的断言；所有客户端同名身份头必须先覆盖为空。
4. p2s 不信任裸 subject/tier 头，必须自行验签并检查 audience、expiry、contract version 和 tier 枚举。
5. 企业试点 tier 的授予、撤销、到期、审批人和审计记录必须由独立权威目录提供；Portal 现有单一管理员凭据不能替代角色系统。

## 5. 消费者兼容策略

| 变更 | apex/mkt/shopify | skills | 判定 |
|---|---|---|---|
| Portal 204 增加断言响应头 | 现有配置不捕获，布尔鉴权应保持不变 | 同左 | 可做本地兼容候选，生产仍需四消费者回归 |
| 只修改 `auth_gate.conf` 捕获断言 | 无影响，因为三者不 include | skills 可收到断言 | 不得宣称完成共享消费者升级 |
| 修改主 `nginx.conf` 统一 include | 会改变三站点共享入口 | 同容器 reload | 超出 skills 独立门禁，需单独授权与回滚 |
| p2s 启用断言验证 | 无直接后端依赖 | 能力与业务端点变化 | 必须与匿名 visitor 回退一起验收 |
| Portal 变更 session/token 解析 | 四者共用 Portal | 四者共用 Portal | 最高共享爆炸半径，必须保留旧会话兼容或明确失效窗口 |

## 6. P0-6I-B 前置验收矩阵

- [ ] 定义 `v/aud/sub/tier/iat/exp` 的正式 schema、签名算法、TTL、key rotation 和错误码。
- [ ] 角色权威目录至少支持 visitor、普通登录、企业试点三个独立测试身份；记录授予、撤销、到期和审计人。
- [ ] subject 使用假名标识；确认日志、报告和用量表不接收原始 email。
- [ ] Portal 本地候选验证旧有效 Session、无效 Session、断言生成与密钥轮换。
- [ ] p2s 本地候选覆盖缺失、篡改、过期、错 audience、未知 tier、撤销角色和重放。
- [ ] Nginx 隔离候选证明客户端身份头被覆盖，匿名 `/api/capabilities` 仍返回 visitor。
- [ ] 四消费者分别执行匿名、有效旧会话、无效会话、伪造头、Portal 超时矩阵。
- [ ] skills 三角色逐项对账 capabilities、设置、报告、API Key 和所有副作用入口。
- [ ] 生产变更拆成 Portal、skills ingress、p2s 三个可回滚单元；共享主 Nginx 变更单独授权。
- [ ] 回滚后旧消费者的登录/登出与现有有效会话行为恢复，且 visitor 真值不漂移。

## 7. 决策

当前四个消费者对匿名、无效凭据和伪造身份输入均保持失败关闭，P0-S1 只读审计本身 PASS。但生产还没有角色权威目录、签名 assertion contract、Nginx 可信捕获或 p2s 验签，因此 **P0-6I-B 生产激活 NO-GO**。

下一独立门禁建议为 **P0-6I-B1：签名身份断言与三角色目录的本地候选**。它只允许修改本地镜像、测试和文档，不部署 Portal、不修改共享 Nginx、不 reload、不创建生产账号。
