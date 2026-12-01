# P0-6I-B1 签名身份断言与三角色目录本地候选回执

执行日期：2026-08-14  
授权范围：仅本地服务镜像、契约、测试、候选包与文档  
证据等级：L2-fixture-or-dry-run  
结论：**本地候选 PASS；P0-6I-B 生产激活继续 NO-GO**

## 1. 边界与决策

本门禁没有连接生产服务器，没有读取或生成生产 key，没有修改 Portal、共享 Nginx、`auth_gate.conf`、systemd、Docker、数据库、账号或角色。`paper2skills-services/deploy/p0-6c-identity.conf` 仍精确固定 `P2S_IDENTITY_MODE=visitor_only`。

允许声明：paper2skills 本地服务候选可以验证严格签名断言，并依据当前角色目录解析 visitor、feishu_user、enterprise_pilot。  
禁止声明：生产 Portal 已接通、企业试点已开通、四站点兼容已验证或断言具备生产级跨进程防重放。

## 2. 本地候选实现

新增 [`portal_identity.py`](../../paper2skills-services/portal_identity.py)，仅在显式 `P2S_IDENTITY_MODE=portal_assertion_v1` 时生效：

- HMAC-SHA256 专用断言 key；key 只从仓库外、非 symlink、权限不超过 `0600` 的 JSON 文件读取；
- `kid` 支持 `active / verify_only` 双 key 验签窗口和有效期；
- payload 固定 `v/iss/aud/sub/role/tenant/grant_version/iat/exp/jti/method/path`，拒绝未知字段和重复 JSON key；
- TTL 最长 120 秒，允许 5 秒未来时钟偏差；绑定实际 HTTP method 与 path；
- subject 必须是 `psn_` 假名标识，tenant 必须是 `tnt_` 引用；email、未知角色与短 key 在签发端即拒绝；
- 每次验签重新核对当前角色目录的 active、role、tenant、grant version、grant expiry 与审计事件；
- 任何错误统一回退 visitor，API 响应不输出 subject、tenant、jti 或内部拒绝原因；
- 进程内 `(audience, jti)` 一次性消费，重复使用回退 visitor。

本地 Portal issuer helper 从角色目录派生 role/tenant/grant version，不接受调用方自报角色。完整字段契约见 [`P0-6I-B1_SIGNED_IDENTITY_ASSERTION_CONTRACT.md`](../strategy/P0-6I-B1_SIGNED_IDENTITY_ASSERTION_CONTRACT.md)。

## 3. 三角色目录

[`role_directory.candidate.json`](../../paper2skills-services/config/role_directory.candidate.json) 包含三个 candidate-only 合成 subject 和三个对应审计事件：

| 角色 | 验收结果 |
|---|---|
| visitor | 无断言或有效 visitor 断言均保持 `authenticated=false` |
| feishu_user | 普通知识能力可用，不获得 Skill API/飞书数据试点资格 |
| enterprise_pilot | 仅获得真值源声明的 `pilot_only` 资格；Agent、Chat、MAS 仍关闭 |

目录没有姓名、email、open_id、真实租户或生产账号。`capabilities.json` 的状态与商业承诺未升级。

## 4. 对抗性测试

修改前基线为 48/48 PASS；新增身份契约 15/15 PASS；修改后服务全量 64/64 PASS。

覆盖项包括：

- 匿名及配置缺失回退；
- 三角色能力逐项对账；
- 签名篡改、algorithm confusion、未知/多余 claim、PII subject 与超长断言；
- 过期、未来时间、过长 TTL、错 issuer/audience/method/path；
- role、tenant、grant version 不一致；
- grant 撤销、过期或缺审计；
- 同一 jti 的第二次进程内重放；
- active/verify-only key 轮换、未知 kid 和过宽 key 文件权限；
- `visitor_only` 模式忽略签名断言和裸 `X-Portal-*` 头；
- Agent、Chat、MAS、飞书入站等 unavailable 能力继续失败关闭。

系统 Python 没有 pytest，仓库现存 `venv/bin/pytest` 也缺少可用解释器入口；没有安装或修改依赖，改用这些测试原生支持的 `unittest` 执行完整套件。机器结果见 [`LOCAL_TEST_REPORT.json`](../../artifacts/p0-6i-b1-signed-identity-local-candidate-2026-08-14/LOCAL_TEST_REPORT.json)。

## 5. 发布链完整性修正

首轮实现后审计发现：既有服务打包器只收集 `app.py / feishu_oauth.py / capabilities.json / requirements.txt`，遗漏新增 `portal_identity.py` 会导致未来包启动时 import 失败。

已在本地修正：

- 完整发布与服务单元构建器都包含 `portal_identity.py`；
- rollback 对 `portal_identity.py` 采用“存在文件 / 明确不存在 marker”互斥恢复，不猜测旧状态；
- 新增发布守卫测试，确认包包含模块但 systemd 仍固定 `visitor_only`；
- rollback `bash -n` 通过。

本地服务包两次构建逐字节一致：

| 对象 | SHA-256 |
|---|---|
| `p2s-service-p0-6i-b1-local.tar.gz` | `de0910471e1ac97e5052d568ed350da13a932164e747e94208a30007401d375f` |
| `service-release-manifest.json` | `041f8abe1bbb91e6fb40df487439c124b448466719d35c2789bc30a883dc227b` |
| `SHA256SUMS` | `9f8f31184d67d3096bdf13d727de9b64bf79456428ced728b77bd74ff6e641f5` |

包内 6 个成员均有哈希，包含 `portal_identity.py` 和仍固定 visitor-only 的 `p0-6c-identity.conf`；manifest 明确 `production_authorized=false / production_applied=false`。候选包位于 [`packages/`](../../artifacts/p0-6i-b1-signed-identity-local-candidate-2026-08-14/packages/)。

## 6. 事实、推断与不确定项

### 事实

- 64 项本地服务测试通过；没有网络或生产副作用。
- 默认身份模式与所有现有 unavailable 能力保持失败关闭。
- 合成三角色可以通过严格断言与当前目录映射到预期能力。
- 仓库没有 assertion key 文件、私钥或真实身份数据。

### 推断

- audience、请求绑定、短 TTL、grant version 与当前目录复核能显著缩小裸身份头伪造和撤销滞后的风险。
- 专用对称 key 可以形成最小端到端候选，但非对称签名能进一步降低 p2s 持有签发能力的风险。

### 不确定项

- 生产 Portal 没有 issuer、假名 subject 映射和角色审批目录。
- Nginx 没有可信捕获/覆盖逻辑；四消费者的有效会话兼容未测试。
- replay cache 只在单进程有效，无法证明多 worker、重启或跨机防重放。
- 没有生产普通用户和企业试点测试身份，也没有 staging/L3/L4 证据。

## 7. 门禁结论与下一步

P0-6I-B1 已达到“本地签名身份契约候选”的 L2 目标，判定 **PASS**。它没有满足生产桥接条件，因此 P0-6I-B 生产激活仍为 **NO-GO**。

下一独立门禁建议为 **P0-6I-B2：Portal→Nginx→p2s 隔离端到端桥接候选**。建议范围仍为本地/隔离：

1. 建立 Portal issuer 镜像与假名 subject 映射；
2. 评审 HMAC 与非对称签名选择；
3. 构造只从 auth subrequest 捕获并覆盖客户端同名头的 Nginx 候选；
4. 引入跨 worker 原子 replay contract；
5. 对四消费者执行旧布尔鉴权与新 skills 身份桥兼容矩阵。

该下一门禁仍不授权生产部署、共享 Nginx reload、生产账号或密钥创建。
