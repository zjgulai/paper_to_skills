# P0-6I-B1 签名身份断言与三角色目录本地契约

更新日期：2026-08-14  
证据等级：L2-fixture-or-dry-run  
状态：本地候选，不构成生产身份上线授权

## 1. 门禁目标

在不接触生产 Portal、共享 Nginx、账号与密钥的前提下，证明 paper2skills 可以从一个严格、短时、签名且与当前请求绑定的断言解析三角色，并在任何缺失、篡改或授权漂移时回退到 visitor。

当前生产默认 `P2S_IDENTITY_MODE=visitor_only` 保持不变；新模式必须显式设置为 `portal_assertion_v1` 才会读取断言。

## 2. 断言格式

候选使用紧凑的三段式 HMAC-SHA256 签名结构。它使用专用 assertion key，不得复用 Portal Session key、API Key 或其他业务秘密。

Header 必须精确包含：

```json
{
  "alg": "HS256",
  "kid": "candidate-active",
  "typ": "P2S-PORTAL-ASSERTION"
}
```

Payload 必须精确包含：

| 字段 | 约束 |
|---|---|
| `v` | 固定 `1` |
| `iss` | 默认 `lute-portal` |
| `aud` | 固定 `paper2skills` |
| `sub` | `psn_` 开头的假名标识，禁止 email 等原始身份 |
| `role` | `visitor / feishu_user / enterprise_pilot` |
| `tenant` | `tnt_` 开头的租户引用，不含企业原始名称 |
| `grant_version` | 与权威角色目录完全一致的正整数 |
| `iat / exp` | TTL 最长 120 秒；仅允许 5 秒未来时钟偏差 |
| `jti` | 16–128 字符的断言 ID |
| `method / path` | 与实际请求方法和不含 query 的路径完全一致 |

未知字段、重复 JSON key、未知 `kid`、过短 key、错误签名、错 issuer/audience、错路径/方法、过期、未来时间或过长 TTL 全部拒绝。

## 3. Key 与轮换

Key 只能通过仓库外 JSON 文件提供：

```text
P2S_PORTAL_ASSERTION_KEYS_FILE=/secure/path/assertion-keys.json
```

文件要求：常规文件、非 symlink、最大 256 KiB、权限不得向 group/other 开放。每个 `kid` 有 `active` 或 `verify_only` 状态与 `not_before/not_after` 窗口；这允许短暂双 key 验签窗口。

仓库不包含 key 文件、示例 secret 或生产路径。本地测试只在临时目录动态生成 32-byte fixture key。

## 4. 三角色权威目录

候选目录为 [`role_directory.candidate.json`](../../paper2skills-services/config/role_directory.candidate.json)，只包含三个假名合成身份：

| subject | role | 认证语义 |
|---|---|---|
| `psn_…001` | visitor | 即使断言有效也不提升 authenticated |
| `psn_…002` | feishu_user | 普通登录，不自动获得试点能力 |
| `psn_…003` | enterprise_pilot | 仅获得真值源声明的 pilot_only 资格 |

验证器每次核对 `active`、`role`、`tenant`、`grant_version`、grant expiry 和匹配审计事件。撤销、版本漂移、过期或缺失审计均回退 visitor。目录中没有姓名、email、open_id、真实租户或生产账号。

## 5. 请求解析与失败策略

候选请求头为：

```text
X-P2S-Identity-Assertion: <signed assertion>
```

仅签名断言生效；`X-Portal-Subject`、`X-Portal-Tier`、Cookie 或裸角色字段不会被新模式信任。

| 场景 | `/api/capabilities` 结果 |
|---|---|
| 无断言 / 配置缺失 | visitor，authenticated=false |
| 有效普通用户断言 | feishu_user |
| 有效企业试点断言 | enterprise_pilot |
| 有效 visitor 断言 | visitor，authenticated=false |
| 任意验签/授权失败 | visitor，authenticated=false |

响应不输出 subject、tenant、jti 或内部拒绝原因。Agent、Chat、MAS、飞书自动化等 `unavailable` 能力不因角色升级而开放。

## 6. 重放边界

本地候选在进程内对 `(audience, jti)` 做一次性消费，重复断言第二次回退 visitor。该实现可以证明接口契约，却不能覆盖多 worker、多实例、进程重启或跨机重放。

生产前必须改为共享、原子、带 TTL 的 replay store，或改用能提供等价一次性语义的受信入口协议。未完成前不得称为 replay-resistant production contract。

## 7. 当前实现位置

- 签发/验签与失败关闭：`paper2skills-services/portal_identity.py`
- 角色目录候选：`paper2skills-services/config/role_directory.candidate.json`
- 服务集成：`paper2skills-services/feishu_oauth.py` 与 `app.py`
- 对抗性测试：`paper2skills-services/tests/test_portal_identity_contract.py`

本地 issuer helper 只用于 fixture 和未来 Portal 镜像集成；它从角色目录派生 role/tenant/grant version，不接受调用方自报角色。

## 8. 生产阻塞项

- [ ] 生产 Portal 尚未实现 assertion issuer，也没有假名 subject 映射。
- [ ] Nginx 尚未通过 `auth_request_set` 捕获 Portal 响应并覆盖客户端同名头。
- [ ] HMAC 需要双方共享可签发 key；生产需评审是否改为非对称签名，降低 p2s 被攻陷后的伪造能力。
- [ ] replay cache 只在单进程有效，尚无共享原子存储。
- [ ] 角色目录没有生产 grant/revoke 审批后台、双人复核、审计保留与紧急吊销流程。
- [ ] 没有普通用户与企业试点的独立生产测试身份。
- [ ] 尚未对 apex、mkt、shopify 和 skills 四消费者执行有效旧会话/新会话兼容回归。
- [ ] 没有 staging 或 production 运行证据。

因此 P0-6I-B1 通过时最多只能声明“签名身份契约本地候选可工作”；不得声明 Portal 角色已接通或企业试点已上线。
