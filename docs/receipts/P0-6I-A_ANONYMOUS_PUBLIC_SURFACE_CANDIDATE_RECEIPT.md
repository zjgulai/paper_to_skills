# P0-6I-A 匿名价值面最小公开候选回执

执行日期：2026-08-14  
门禁范围：本地实现、服务器隔离 staging、临时 Nginx 语法检查、生产只读零漂移复核  
结论：**候选 PASS；生产未激活**  
证据等级：L2 本地/隔离候选 + L3 生产只读

## 1. 授权与边界

本门禁只允许为 `skills.lute-tlz-dddd.top` 生成匿名价值面候选，并在独立 staging 和容器临时目录验证。未修改生效中的 `/opt/ai-video/deploy/lighthouse/skills.conf`、共享 `/etc/nginx/auth_gate.conf`、Portal、静态目录、后端、数据库、账号或身份；未执行 Nginx reload/restart，也未执行任何 Docker 生命周期、Compose、镜像、网络或卷操作。

## 2. 最小公开策略

候选只把当前真值声明为访客可用、且不包含受控数据的页面改为匿名读取：

- 精确页 10 个：`/`、`/index.html`、`/diagnostic.html`、`/agents.html`、`/capabilities.html`、`/privacy.html`、`/pricing.html`、`/ai-roadmap.html`、`/maturity-report.html`、`/chat.html`；
- 目录前缀 7 个：`/skills/`、`/domains/`、`/topics/`、`/graph/`、`/playbooks/`、`/solutions/`、`/workflows/`；
- 为这些页面依赖的生成式只读资产 `/assets/playbook-data.(js|json)` 增加匿名读取例外。

`/settings.html`、`/agent-report.html`、`/auth/`、未列出的路径和兜底 `location /` 继续受 Portal 保护。现有 API 路由、`X-Original-URI` 客户端伪造阻断和 Portal auth gate 均保持原样。

## 3. 对抗性设计与实现

新增精确候选生成器 [`build_public_surface_candidate.py`](../../paper2skills-services/deploy/build_public_surface_candidate.py)，具有以下失败关闭约束：

- 必须匹配新鲜生产 baseline 的完整 SHA-256；过期或错误哈希直接拒绝输出；
- 只允许在受标记区和既有只读数据资产块内改动；移除这些受管变更后必须逐字节恢复 baseline；
- 精确页使用 `location =`，目录使用 `location ^~`，公开块不得出现 `proxy_pass`；
- Portal include、客户端 `X-Original-URI` 防伪 guard、受保护页和兜底路由缺失时拒绝生成；
- 生成结果可幂等重建，且能精确回退到原 baseline。

新增 [`test_public_surface_candidate.py`](../../paper2skills-services/tests/test_public_surface_candidate.py) 覆盖公开范围、敏感面保护、真值对账、缺失安全边界、幂等/可逆与静态树 symlink/疑似秘密制品扫描。定向 6 项、服务全量 48 项测试全部通过；错误 baseline SHA 的负向探针退出 1 且不产生候选。

## 4. 候选与 staging 证据

| 对象 | 结果 |
|---|---|
| 生效 baseline SHA-256 | `0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162` |
| 候选 SHA-256 | `d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d` |
| 服务器 staging | `/opt/paper2skills/staging/p0-6i-a-20260814T114530+0800`，目录 `0700`、候选/证据 `0600`、验证脚本 `0700` |
| 服务器再生成 | 与上传候选逐字节一致，SHA-256 相同 |
| 临时 Nginx 检查 | `nginx -t` PASS；只使用 `/tmp/p0-6i-a-20260814T114530p0800`，结束后已删除 |
| 语法警告 | 既有 `listen ... http2` 指令已弃用；不影响本候选语法通过，未在本门禁扩 scope 修改 |
| reload/restart | 均未执行 |

完整机器证据位于 [`artifacts/p0-6i-a-public-surface-candidate-2026-08-14/`](../../artifacts/p0-6i-a-public-surface-candidate-2026-08-14/)。

## 5. 本地浏览器验收

对当前 `playbook/` 精确构建启动临时本地静态服务器，用无登录态浏览器检查 12 个公开价值页面。首页、诊断、Agent、能力说明、定价、领域、主题、图谱、Playbook、方案、工作流和 Chat 均可渲染；Agent 在线执行控件与 Chat 输入/发送继续禁用，页面明确展示“待开放/不可用”。未观察到空白页或明显横向溢出。

该证据只证明本地静态内容和匿名候选的信息结构；本地 `/api/capabilities` 不存在，页面使用静态真值 fallback，不能外推为生产接口或激活证据。临时标签和本地服务器均已关闭。

## 6. 生产零漂移

门禁后只读复核结果：

- 宿主机和容器内生效 `skills.conf` SHA-256 均仍为 baseline；
- `p2s-service` 仍为 active/running，PID `1734095`，`NRestarts=0`；
- `ai_video_nginx`、`lute_portal_auth` 均 healthy，StartedAt 与 RestartCount 不变；
- build report、服务源码、能力真值 SHA-256 不变；
- SQLite `integrity_check=ok`，计数仍为报告 4 / 用量 2 / 诊断 0 / 用户 0；
- 候选公开页在公网仍返回 302，证明候选未误激活；`/skills/` 与静态资产 200，`/api/capabilities` 为 visitor-only，Chat/Agent 503，伪造 `X-Original-URI` 为 400。

## 7. 事实、推断与不确定项

### 事实

- 匿名价值面候选已通过完整本地契约、浏览器静态验收、服务器同源再生成和隔离 Nginx 语法检查。
- 受保护页面、Portal gate、API 失败关闭和客户端 URI 防伪边界均保留。
- 候选尚未写入活动配置，公网行为没有变化。

### 推断

- 若在下一独立门禁按同一哈希候选受控切换并通过完整正负路由矩阵，匿名访客将能完成公开价值浏览链路，而设置、报告历史和未列出路径仍会进入 Portal。
- 该推断尚不等于生产结论；只有激活后的 HTTP、浏览器、日志和回滚证据才能确认。

### 不确定项

- 共享 Portal 的普通用户与企业试点 tier 仍没有签名传输、运营授予或测试身份；本候选不解决角色桥接。
- 公开目录未来新增文件是否都应自动匿名可见，需要内容发布治理继续约束。
- 既有 Nginx `listen ... http2` 弃用警告何时升级，需要共享入口维护者另行安排。

## 8. 门禁结论与下一步

P0-6I-A **stage-only PASS**。它证明“可以安全地产生并验证匿名价值面候选”，不证明匿名价值面已经上线；P0-6 总门禁仍为 **NO-GO**。

推荐下一独立门禁：**P0-6I-A2 skills 专属匿名入口受控激活**。只允许对已核验 baseline 做单文件备份与原子切换，先执行活动配置 `nginx -t`，至多一次 reload；随后验证 10 个精确页、7 个目录、资产、API、受保护页和未知路径的正负矩阵。任一失败立即用逐字节 baseline 自动回滚并复验。该门禁仍不得修改共享 `auth_gate.conf`、Portal、后端、静态树或其他 Docker。

P0-6I-B 签名身份/tier 桥接继续作为独立门禁，并受 P0-S1 共享鉴权消费者审计前置约束。
