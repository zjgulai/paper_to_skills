# P0-6I-B2 Portal→Nginx→p2s 隔离桥接候选回执

执行日期：2026-08-14  
授权范围：本地服务镜像、隔离契约、精确离线 `skills.conf` 候选、测试、候选包与文档  
证据等级：L2-fixture-or-dry-run  
结论：**本地候选 PASS；P0-6I-B 生产激活继续 NO-GO**

## 1. 边界

本门禁没有连接生产服务器，没有读取、复制或创建生产 key，没有修改 Portal、共享 Nginx、`auth_gate.conf`、systemd、Docker、数据库、账号或角色，也没有执行 reload/restart。生产 drop-in 仍精确固定 `P2S_IDENTITY_MODE=visitor_only`。

允许声明：Portal issuer adapter、skills-only Nginx 可信头捕获、p2s Ed25519 验签和同机跨 worker replay 已形成可测试的本地候选。  
禁止声明：真实 Portal HTTP endpoint 已实现、Nginx 运行时语法通过、四个生产消费者已兼容、普通登录/企业试点角色已上线或生产依赖已就绪。

## 2. 已实现候选

- [`portal_identity_issuer.py`](../../paper2skills-services/portal_identity_issuer.py)：只接受 Portal 已验证的假名 subject，从角色目录派生 role/tenant/grant version，使用仓库外 `0600` Ed25519 私钥签发 v2 断言；不允许调用方自报角色。
- [`portal_identity_v2.py`](../../paper2skills-services/portal_identity_v2.py)：p2s 只持有公钥，执行严格 header/payload、签名、issuer/audience、时间、method/path、当前授权目录和审计复核。
- replay store：安全绝对路径、owner/mode/symlink 检查，SQLite `BEGIN IMMEDIATE` + `(audience,jti)` 主键实现同机跨 worker 原子一次性消费。
- [`build_portal_identity_bridge_candidate.py`](../../paper2skills-services/deploy/build_portal_identity_bridge_candidate.py)：仅接受精确 baseline SHA，拒绝客户端 assertion 头，内部子请求再次清空同名头，只把 Portal 响应 assertion 注入 `/api/capabilities`，并可逐字节去除受管区回到 baseline。
- `portal_assertion_v2` 显式模式已接入能力真值；默认 `visitor_only` 不变，Chat、Agent、MAS 与其他执行入口不接收该断言。

完整信任与激活前置见 [`P0-6I-B2_PORTAL_IDENTITY_BRIDGE_CONTRACT.md`](../strategy/P0-6I-B2_PORTAL_IDENTITY_BRIDGE_CONTRACT.md)。

## 3. 对抗性验证

定向 B2 契约 13/13 PASS；修正测试运行时 PATH 后，全量服务套件 77/77 PASS。覆盖：

- 匿名、普通登录、企业试点三角色能力矩阵；
- Ed25519 篡改、当前/上一把 key 轮换、目录撤销；
- 私钥/公钥物理分离，以及公钥/角色目录可写权限失败关闭；
- 两个 fork worker 同时消费同一断言，精确一次成功、一次 visitor；
- replay 持久化、开放父目录拒绝、绝对 URI 与未知 subject 拒绝；
- 客户端伪造头拒绝、Portal 匿名/重定向/401/403/404/5xx 降级；
- Nginx 候选 exact baseline、幂等、逐字节可逆和 P0 守卫漂移拒绝；
- 三个 legacy 消费者不在候选修改范围；生产默认仍为 visitor-only。

首次全量命令中，测试内部硬编码的 `python3` 在 `paper2skills-services/` 工作目录解析为 `/usr/bin/python3`，该系统运行时缺 PyYAML，造成两项首页预览环境错误；没有产品断言失败。明确把 Python 3.12 libexec 放在 PATH 首位后，全量 77 项通过。机器回执保留了这次环境探针，未把它隐去。

当前机器没有 `nginx` 或 `openresty` 可执行文件；因此本门禁没有运行 `nginx -t`，只获得静态结构证据。详见 [`LOCAL_TEST_REPORT.json`](../../artifacts/p0-6i-b2-portal-identity-bridge-local-candidate-2026-08-14/LOCAL_TEST_REPORT.json)。

## 4. Nginx 候选与四消费者

离线候选以当前已知 baseline `d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d` 为输入，输出：

| 对象 | SHA-256 |
|---|---|
| `skills.conf.candidate` | `64f8560205330269eb10698cdace210fa9ad4c1047f6aa53dcda9b892b8f57b6` |
| `NGINX_CANDIDATE_RECEIPT.json` | `ce2046150b310dc5965827909a5649fef4d3e8ac19cb04921cb364347eee507f` |

P0-S1 的 L3 快照记录四个消费者：apex systems、mkt、shopify 三个在主配置内联，skills 单独 include auth gate。B2 没有刷新生产快照；契约测试只证明转换器修改 `skills.conf`，不修改共享主配置或 auth gate。故当前是“源范围兼容”，不是“生产运行时兼容”。逐项证据见 [`FOUR_CONSUMER_COMPATIBILITY_MATRIX.json`](../../artifacts/p0-6i-b2-portal-identity-bridge-local-candidate-2026-08-14/FOUR_CONSUMER_COMPATIBILITY_MATRIX.json)。

## 5. 可重复服务包

服务包两次独立构建逐字节一致，包含 7 个成员：`app.py`、`capabilities.json`、`feishu_oauth.py`、`portal_identity.py`、`portal_identity_v2.py`、`requirements.txt` 和仍固定 visitor-only 的 drop-in。它刻意不包含 Portal issuer、私钥、角色目录或 replay 数据库。

| 对象 | SHA-256 |
|---|---|
| `p2s-service-p0-6i-b2-local.tar.gz` | `3893c7004066d54ebf63ee740a3ecfb574b65eaf953799a8108dcda7569d6952` |
| `service-release-manifest.json` | `d3b5f8f77ef83df8916c453a32425a373a96a521f30767116422879c42356553` |
| `SHA256SUMS` | `c599f859587bf893a83d23eaad716af81a11e555ef3ed9ab709383fde5e906cf` |

manifest 明确 `production_authorized=false / production_applied=false`，并把依赖安装与生产兼容性留给后续独立门禁。候选包位于 [`packages/`](../../artifacts/p0-6i-b2-portal-identity-bridge-local-candidate-2026-08-14/packages/)。

## 6. 事实、推断、不确定项

### 事实

- 13 项 B2 定向测试与 77 项全量测试通过；没有网络或生产副作用。
- p2s 包不持有 Ed25519 私钥；客户端 assertion 不能直接进入 p2s。
- 同一 SQLite 文件上的两个本地 worker 对相同 jti 只有一次成功。
- 候选只修改 skills 配置的受管区，删除该区可逐字节恢复 exact baseline。
- 生产默认模式、能力状态和商业承诺没有升级。

### 推断

- 非对称签名把“验证”和“签发”能力分离，比 B1 的共享 HMAC 更适合 Portal→p2s 边界。
- 安全目录、原子主键和短 TTL 能显著缩小同机多 worker 重放窗口。
- skills-only 捕获能降低四消费者共享爆炸半径，但只有运行时矩阵能证明真实兼容。

### 不确定项

- 当前 workspace 没有生产 Portal 源码/正式扩展点；真实 `/portal/identity` 尚未接线。
- 本地没有 Nginx 二进制，尚无 `nginx -t` 或真实 auth_request 时序证据。
- 生产 Python 是否已有 `cryptography 46.0.4`、服务用户目录权限和 SQLite 锁语义未读证。
- 生产角色审批目录、key custody、吊销响应、普通用户与企业试点测试身份均不存在或未获证据。
- 跨主机 replay 不在 SQLite 单文件方案的证明范围内。

## 7. 门禁结论与下一步

P0-6I-B2 达到“隔离组件桥接候选”的 L2 目标，判定 **PASS**。它没有达到生产或真实 Nginx/Portal 运行时验收条件，P0-6I-B 生产激活继续 **NO-GO**。

下一独立门禁建议为 **P0-6I-B3：Portal HTTP endpoint 与隔离运行时三单元联调**。范围应为：取得 Portal 正式源码/扩展点，在隔离端口或 stage-only 环境接入 issuer；验证真实 204/响应头、Nginx `auth_request_set`、p2s 多 worker replay、运行时依赖和四消费者旧 Session 矩阵。该门禁仍不得修改活动配置、reload 共享 Nginx、创建生产角色或导入生产私钥；任何生产写入必须再单独授权。
