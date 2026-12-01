# P0-6I-A2 匿名价值面受控激活回执

执行日期：2026-08-14  
授权范围：仅激活 skills 域名的匿名公开 allowlist  
证据等级：L4 authorized-live，skills ingress only  
结论：**PASS；已激活，未触发回滚**

## 1. 授权与实际变更

本门禁只修改 `/opt/ai-video/deploy/lighthouse/skills.conf`，将其从：

- baseline：`0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162`
- 切换为 candidate：`d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d`

活动文件继续使用原 inode `479549`，mode `0644`、owner `ubuntu:ubuntu`；容器只读挂载 `/etc/nginx/skills.conf` 与宿主机哈希一致。活动配置 `nginx -t` 通过后执行一次 Nginx reload，没有 restart、recreate、Compose、镜像、网络或卷操作。

未修改共享 `auth_gate.conf`、Portal、`p2s-service`、静态树、数据库、账号、身份或任何秘密。

## 2. 备份与自动回滚

切换前保存逐字节 baseline：

`/opt/paper2skills/backups/p0-6i-a2-20260814T120343+0800/`

- 目录 mode `0700`；备份与校验清单 mode `0600`；
- `skills.conf` SHA-256 与 baseline 完全一致；
- 校验清单 SHA-256：`648e146294ebbd929eefdda8cd4fef935d82f9d20381b2fb8b64b352aefb09e9`；
- 激活脚本在任何写后失败时调用 [`rollback_public_surface.sh`](../../artifacts/p0-6i-a2-public-surface-activation-2026-08-14/rollback_public_surface.sh)，恢复 baseline、执行活动语法检查和恢复 reload，并复验基线公网矩阵。

本次激活和全部后置检查均通过，因此回滚未触发。

## 3. 首轮预检阻断

首次激活前 smoke 在任何生产写入、备份或 reload 之前主动停止。原因不是生产异常，而是验收脚本错误地要求两个“候选才会公开”的 playbook-data 资产在 baseline 已返回 200；实际 baseline 正确返回 Portal 302。

修正为“baseline=302、target=200”后，34 项激活前矩阵全部通过；活动配置在该过程始终保持 baseline。证据见 [`FIRST_PREFLIGHT_BLOCK_RECEIPT.json`](../../artifacts/p0-6i-a2-public-surface-activation-2026-08-14/FIRST_PREFLIGHT_BLOCK_RECEIPT.json)。

## 4. 公网正负矩阵

激活后 34 项机器探针全部通过：

- 10 个精确页面匿名 HTTP 200；
- 7 个内容目录的实际入口页面 HTTP 200；
- `playbook-data.js/json`、样式和 build report HTTP 200；
- `/settings.html`、`/agent-report.html`、`/auth/`、未知路径继续 Portal 302；
- `/.env`、`/.git/config`、`/reports.db` 均未公开；
- `/api/capabilities` 为 HTTP 200、`visitor/visitor_only`；
- `/api/chat` 与 `/api/agent` 继续 503 失败关闭；
- 客户端伪造 `X-Original-URI` 继续返回 400。

机器回执见 [`ACTIVATION_PUBLIC_SMOKE.json`](../../artifacts/p0-6i-a2-public-surface-activation-2026-08-14/ACTIVATION_PUBLIC_SMOKE.json)。

## 5. 生产浏览器验收

无登录态浏览器直接打开 `https://skills.lute-tlz-dddd.top/`，首屏正确显示“为母婴跨境电商团队提供证据型业务诊断”，没有进入 Portal。

浏览器继续检查诊断、Agent、能力说明、定价、领域、主题、图谱、Playbook 和 Chat：页面均在 skills 域正常渲染；Agent 83 个执行相关控件与 Chat 10 个控件保持禁用，“在线分析未开放/当前不可用”文案可见。

设置、报告历史和未知路径均进入 Portal 登录页。未提交凭据，未读取 Cookie、localStorage 或浏览器配置，临时标签已关闭。证据见 [`PRODUCTION_BROWSER_QA.json`](../../artifacts/p0-6i-a2-public-surface-activation-2026-08-14/PRODUCTION_BROWSER_QA.json)。

## 6. 稳定性与越界对账

reload 后稳定性复核：

| 对象 | 结果 |
|---|---|
| `ai_video_nginx` | running/healthy；StartedAt 不变；RestartCount `0`；master PID `1` |
| `lute_portal_auth` | running/healthy；StartedAt 不变；RestartCount `0` |
| `p2s-service` | active/running；PID `1734095`；`NRestarts=0` |
| 共享 `auth_gate.conf` | SHA `6a9da7…941e`；mtime 仍为 2026-08-09；宿主机/容器一致 |
| build / service / capabilities | 三个 SHA-256 均与门禁前一致 |
| SQLite | integrity `ok`；报告 4 / 用量 2 / 诊断 0 / 用户 0 |
| reload 后错误 | Nginx `0`；服务 `0` |

既有 `listen ... http2` 弃用警告仍存在，但活动语法通过；该共享入口维护项未混入本门禁。

完整后置证据见 [`ACTIVATION_POSTFLIGHT.json`](../../artifacts/p0-6i-a2-public-surface-activation-2026-08-14/ACTIVATION_POSTFLIGHT.json)。
激活约 5 分钟后再次执行同一 34 项目标矩阵，结果仍为 PASS，见 [`STABILITY_PUBLIC_SMOKE.json`](../../artifacts/p0-6i-a2-public-surface-activation-2026-08-14/STABILITY_PUBLIC_SMOKE.json)。

## 7. 事实、推断与不确定项

### 事实

- 匿名访客现在可以打开公开商业首页、诊断、Agent 目录和知识内容链。
- 设置、报告历史、未知路径与敏感伪路径仍未匿名公开。
- Agent/Chat 仍是只读关闭态；本门禁没有打开模型、飞书、账号或企业数据能力。
- Portal 身份仍未传输 subject/tier，后端仍统一为 visitor-only。

### 推断

- P0-6H 发现的“Skill 可见但主要导航被登录页截断”已经在匿名路径上闭合。
- 公开链路可作为后续获客与企业试点申请入口，但本次没有真实访客、转化率或客户结果证据，不能宣称商业转化已验证。

### 不确定项

- 普通登录用户与企业试点 tier 的授予、撤销、签名传输和测试身份仍未设计完成。
- 公开目录使用前缀 allowlist，未来新增内容是否应自动公开仍需发布治理约束。
- 共享 Portal 鉴权修改对其他消费者的影响范围仍需 P0-S1 独立审计。

## 8. 门禁结论与下一步

P0-6I-A2 **PASS**，匿名价值面已经以 L4 生产证据上线。P0-6 的访客可见性问题已闭合；完整三角色商业门禁仍为 **NO-GO**，不得声称普通登录或企业试点权限已上线。

推荐下一独立门禁为 **P0-S1：共享 Portal 鉴权消费者只读影响审计**。先盘点 `auth_gate.conf`、Portal auth_request 和所有 server block 消费者，建立签名身份字段、兼容性、回滚与负向矩阵；该门禁只读，不修改 Portal。P0-S1 通过后，才进入 P0-6I-B 的签名 subject/tier 桥接候选。
