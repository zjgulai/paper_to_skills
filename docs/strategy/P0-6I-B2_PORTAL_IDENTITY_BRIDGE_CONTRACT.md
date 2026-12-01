# P0-6I-B2 Portal 身份桥隔离候选契约

日期：2026-08-14  
证据等级：L2-fixture-or-dry-run  
状态：本地候选通过；生产激活未授权、未发生

> **P0-6I-B3 运行时补充（2026-08-14）**：精确生产 Portal 源码基线、真实 Nginx 和 p2s 双 worker 已在服务器隔离端口完成三角色、伪造、Portal 故障、跨 worker replay 与四 host 旧布尔鉴权 harness，活动单元零漂移。该证据为 L4 stage-only；Portal 镜像仍缺 `cryptography`、候选 pin 与目标运行时不一致、真实账号/正式角色/key custody 未建立，因此本契约仍不可直接生产激活。

## 1. 目标与边界

本候选证明一个最小可信链可以在隔离测试中工作：Portal 在完成自身 Session 验证后，把假名 subject 交给 issuer；issuer 从权威角色目录派生角色并使用 Ed25519 私钥签发短时断言；skills 专属 Nginx 子请求只捕获 Portal 响应头并覆盖客户端同名头；`p2s-service` 使用公钥验签、复核当前授权目录并原子消费 jti。

本候选不包含生产 Portal 路由，不创建生产 subject、tenant、角色、私钥或 replay 数据库，不修改共享 `auth_gate.conf`，也不改变另外三个 Portal 鉴权消费者。

## 2. 信任链

```text
已验证 Portal Session
  -> Portal 内部假名 subject resolver
  -> portal_identity_issuer.py（私钥只在 Portal 边界）
  -> 204 + X-P2S-Identity-Assertion
  -> skills-only auth_request_set
  -> p2s portal_assertion_v2
  -> 公钥验签 + 当前角色目录复核 + SQLite 原子 replay
  -> /api/capabilities 三角色真值
```

客户端不能提供可信 identity：skills server 一旦看到客户端 `X-P2S-Identity-Assertion` 即返回 400；内部子请求再次清空该头；能力路由只转发 `$upstream_http_x_p2s_identity_assertion`。

## 3. v2 断言

- 算法固定为 `EdDSA`，类型固定为 `P2S-PORTAL-ASSERTION`，版本固定为 `2`；
- payload 精确包含 `iss/aud/sub/role/tenant/grant_version/iat/exp/jti/method/path/v`，多字段、少字段和重复 JSON key 均拒绝；
- subject 必须为 `psn_` 假名标识，tenant 必须为 `tnt_` 引用；
- 最长 TTL 120 秒，绑定真实 method 与 path；
- 每次验签重新复核当前角色、tenant、grant version、active、到期和审计事件；
- 任何缺失、篡改、撤销、重放、配置权限错误或运行时错误统一降级为 visitor，外部响应不泄漏 subject、tenant、jti 或内部拒绝原因。

## 4. 密钥与配置完整性

Portal 私钥文件契约为 `p2s-portal-ed25519-private-keys.v1`，必须是仓库外普通文件、非 symlink，权限不得超过 `0600`。`p2s-service` 只接收 `p2s-portal-ed25519-public-keys.v1` 公钥文件；服务包不包含 issuer、私钥、role directory 或 replay 数据库。

公钥与角色目录虽不保密，但属于授权完整性边界，组或其他用户可写时验签失败关闭。当前/上一把公钥可分别处于 `active/verify_only` 窗口，以支持无停机轮换；生产 key custody、签发审批和吊销操作尚未建立。

## 5. 跨 worker replay

`P2S_PORTAL_REPLAY_DB_PATH` 必须是绝对路径。父目录必须为当前服务用户所有、非 symlink、不可被组或其他用户访问；已有数据库必须为同一用户所有、普通文件、权限不超过 `0600`。

消费使用 SQLite `BEGIN IMMEDIATE` 和 `(audience, jti)` 主键保证同机多 worker 原子一次性；测试使用两个 fork 进程并发提交同一断言，结果精确为一次 `feishu_user` 与一次 visitor。该方案不证明跨主机一致性；未来若服务扩展为多主机，必须换用共享原子存储或使断言按实例绑定。

## 6. Nginx 隔离策略

候选只转换精确 SHA-256 为 `d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d` 的 `skills.conf`，并只在受管理标记内增加：

- 客户端 assertion 头拒绝；
- 内部 `/_portal_identity_optional` 子请求；
- Portal 匿名、登录重定向、鉴权拒绝或故障到内部 204 的降级；
- `/api/capabilities` 对子请求断言的捕获与覆盖。

匿名降级只适用于当前公开且只读的 `/api/capabilities`。保护页面继续使用原布尔鉴权，Portal 故障不得被该可选身份分支放行。`/api/chat`、`/api/agent` 和其他写/执行入口不接收断言，继续失败关闭。

当前机器没有本地 `nginx` 或 `openresty` 可执行文件，本门禁只完成结构解析、精确回退、幂等和静态指令断言，没有宣称 `nginx -t` 或运行时 auth_request 通过。

## 7. 四消费者兼容边界

P0-S1 的 2026-08-14 L3 只读快照记录四个生产消费者：apex systems、mkt、shopify 三者在主配置内联布尔鉴权，skills 单独 include `auth_gate.conf`。B2 转换器只读取并生成 `skills.conf` 候选，三个 legacy server block 与共享 auth gate 均不在输出范围。

这可以证明“候选设计没有编辑另外三个消费者”，不能证明真实旧 Session、Portal HTTP 响应或共享 Nginx 运行时兼容。对应生产/隔离运行矩阵仍需下一门禁验证。

## 8. 激活前置条件

1. 取得 Portal 源码或正式扩展点，实现真实 `/portal/identity`，并证明 subject 只能来自已验证 Session；
2. 在隔离运行环境验证 Portal HTTP 204/头、Nginx `auth_request_set`、p2s 验签和多 worker replay；
3. 复核目标机 Python/`cryptography`、安全目录 owner/mode、服务用户写权限和 SQLite 锁语义；
4. 使用新鲜生产 baseline 重新生成候选并执行共享 Nginx `-t`，不得复用本地候选即上线；
5. 对四消费者执行匿名、旧有效 Session、无效 Session、伪造头、Portal 重定向/超时矩阵；
6. 建立企业试点授予、审批、到期、撤销、审计和 key custody 操作制度；
7. Portal、skills ingress、p2s 三单元分别备份、激活、验收和回滚，任何写入均需新的独立授权。
