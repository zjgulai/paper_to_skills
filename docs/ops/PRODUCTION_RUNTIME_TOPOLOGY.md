# paper2skills 生产运行拓扑与 Docker 隔离约束

> ## ⚠ 本页描述的是**已退役链路**，不是当前生产（2026-12-08 裁定）
>
> 本页 2026-08-02 盘点、后续 P0-6* 增量复核的对象都是 `101.34.52.232` /
> `skills.lute-tlz-dddd.top`。该链路自 2026-12-08 起**不再是发布目标**，站点保留可读。
> 当前唯一发布目标是 `root@81.68.192.59` / `https://skill.sagegogo.com`，
> 走仓库 `Makefile` + `deploy/compose.yml`，操作手册见
> [`deployment-runbook.md`](../../paper2skills-vault/00-项目管理/deployment-runbook.md)。
>
> **两处本页结论已不适用于当前生产，据此行动会出错：**
> 1. 「paper2skills **没有独立 Docker Compose 项目**」——**仅对旧链路成立**。当前链路就是
>    compose 项目 `paper2skills-workbench`（`p2s-api` + `p2s-web` 两个容器，网络 `p2s-net`）。
> 2. 「公开页面由共享 Portal 鉴权兜底（未知路径 302 → 登录页）」——**当前链路没有任何鉴权层**，
>    兜底是 `try_files … =404`，未知路径首跳 **404**。别拿旧页面上的鉴权判断套到新链路验收。
>
> 保留本页全文是为了让「当时为什么这样隔离」可追溯，**不得据本页执行部署或改配置**。

盘点日期：2026-08-02  
目标：腾讯云 CVM 上海 `101.34.52.232`（**已退役**）  
域名：`https://skills.lute-tlz-dddd.top/`（**已退役，仅历史站点可读**）

> **2026-08-13 P0-6B 只读复核**：拓扑与只读挂载边界仍成立；`ai_video_nginx` 为 running/healthy，`p2s-service` 为 active/running。但生产仍是 2026-08-09 构建，缺少 P0-6A 能力真值文件与 `/api/capabilities`，Nginx 仍把 Chat/Agent 直接代理到 DeepSeek。当前部署结论为 NO-GO，详见 [`P0-6B_PRODUCTION_READONLY_PREFLIGHT_RECEIPT.md`](../receipts/P0-6B_PRODUCTION_READONLY_PREFLIGHT_RECEIPT.md)。

> **2026-08-13 P0-6C 本地候选**：已形成 visitor-only 服务包、静态包、入口转换工具和逐单元回滚脚本，但未重新访问或改变本页所述生产拓扑。精确 `skills.conf` 候选仍需使用新鲜生产 baseline 与完整 SHA 生成，并在独立门禁中执行容器内语法测试；不能把脱敏夹具测试写成生产 Nginx 验证。

> **2026-08-13 P0-6D 生产隔离 staging**：新鲜生产 baseline 已重新核对，精确 `skills.conf` 候选及三个离线包仅上传到 `/opt/paper2skills/staging/p0-6d-20260813T170003+0800/`。12 个 manifest 文件、服务编译、能力真值与路由契约在服务器端通过；候选在 `ai_video_nginx` 独立临时目录中的 `nginx -t` 通过，测试后临时目录删除且未 reload。活动配置/服务/静态哈希、systemd PID 和容器启动时间在门禁前后相同。生产拓扑和公开行为尚未激活改变，详见 [`P0-6D_STAGE_ONLY_EXACT_CANDIDATE_RECEIPT.md`](../receipts/P0-6D_STAGE_ONLY_EXACT_CANDIDATE_RECEIPT.md)。

> **2026-08-14 P0-6E 服务单元激活**：`p2s-service` 已切换到 visitor-only 候选并加载能力真值；宿主机本地和私网 `/api/capabilities` 为 HTTP 200，Chat/Agent/飞书等 8 个未开放端点均为 503。预检发现 30 天启动清理会删除 4 条报告与 2 条用量，生产 drop-in 因此固定 `P2S_RETENTION_MUTATION_ENABLED=0`，数据删除留待独立门禁。首次 readiness 竞态已自动回滚，最终服务为 active/running、PID `1734095`、无 journal error。共享 `skills.conf`、静态 build、Nginx 容器启动时间均未变化，公网仍未切换到新入口。详见 [`P0-6E_SERVICE_ACTIVATION_RECEIPT.md`](../receipts/P0-6E_SERVICE_ACTIVATION_RECEIPT.md)。

> **2026-08-14 P0-6F 共享入口激活**：活动 `skills.conf` 已切换为 `0d446f…162`，公网 `/api/capabilities` 返回 visitor-only 真值，Chat/Agent 返回 503，Direct DeepSeek 路由为零。切换前发现并阻断客户端 `X-Original-URI` 绕过，skills server block 现固定返回 400。只执行 nginx reload，容器 StartedAt、RestartCount、master PID、后端 PID/哈希和数据库计数均未变化。生产静态 build 仍为旧哈希，登录角色尚未验收。详见 [`P0-6F_INGRESS_ACTIVATION_RECEIPT.md`](../receipts/P0-6F_INGRESS_ACTIVATION_RECEIPT.md)。

> **2026-08-14 P0-6G 静态单元激活**：`/opt/paper2skills/html` 已切换为树哈希 `fb63b8…4b208`，包含 1373 Skills / 25 域 / 15337 有效边与能力真值关闭态页面。首次切换因候选根目录 `0700` 被 `rsync -a` 传播到活动根而触发 403，自动回滚实际恢复旧树；规范候选根为 `0755` 后再次激活通过。当前静态目录 1561 文件、零 AppleDouble/零 symlink；宿主机/容器关键资产哈希一致。未 reload/restart Nginx、未重启服务、未修改数据库；公开 Chat/Agent 仍为 503。匿名页面继续由共享 Portal 302 保护，登录/企业试点角色尚未验收。详见 [`P0-6G_STATIC_ACTIVATION_RECEIPT.md`](../receipts/P0-6G_STATIC_ACTIVATION_RECEIPT.md)。

> **2026-08-14 P0-6H 身份与可见性只读验收**：共享 `lute_portal_auth` 的 HMAC Session 只有 `sub/iat/exp`，成功 auth_request 不返回身份或 tier；Nginx 不建立身份变量，`p2s-service` 固定 `visitor_only`。当前 Portal 匿名 allowlist 只覆盖 build report、`/assets/`、`/skills/`、`/api/`，所以 Skill 页公开但根页、诊断、Agent、领域、主题、图谱和 Playbook 均为 302，与能力真值的访客声明不一致。伪造 Cookie/身份头/Bearer 均未升级角色，运行单元与数据零漂移。详见 [`P0-6H_PORTAL_VISIBILITY_AND_ROLE_MAPPING_RECEIPT.md`](../receipts/P0-6H_PORTAL_VISIBILITY_AND_ROLE_MAPPING_RECEIPT.md)。

> **2026-08-14 P0-6I-A 匿名价值面隔离候选**：基于活动 `skills.conf@0d446f…162` 生成 `d624fe…77d` 候选，只新增 10 个精确匿名页、7 个内容目录和必要的只读 playbook-data 资产例外；设置、报告历史、Portal/auth 和兜底路由继续受保护。候选已上传到 `/opt/paper2skills/staging/p0-6i-a-20260814T114530+0800/`，服务器再生成逐字节一致，`ai_video_nginx` 临时配置 `nginx -t` PASS 后删除临时目录。未修改活动配置、未 reload/restart、未改变任何 Docker 生命周期；公网候选页仍为 302。详见 [`P0-6I-A_ANONYMOUS_PUBLIC_SURFACE_CANDIDATE_RECEIPT.md`](../receipts/P0-6I-A_ANONYMOUS_PUBLIC_SURFACE_CANDIDATE_RECEIPT.md)。

> **2026-08-14 P0-6I-A2 匿名价值面激活**：活动 `skills.conf` 已从 `0d446f…162` 切换为 `d624fe…77d`，使用原 inode 和只读容器挂载；活动 `nginx -t` 后只执行一次 reload。10 个精确页面、7 个内容目录和必要资产现匿名 200，设置、报告历史、auth、未知与敏感伪路径继续受保护；能力接口仍为 visitor-only，Chat/Agent 仍 503。Nginx/Portal StartedAt 与 RestartCount、后端 PID、静态 build、共享 auth gate 和 SQLite 均未变化。详见 [`P0-6I-A2_ANONYMOUS_PUBLIC_SURFACE_ACTIVATION_RECEIPT.md`](../receipts/P0-6I-A2_ANONYMOUS_PUBLIC_SURFACE_ACTIVATION_RECEIPT.md)。

> **2026-08-14 P0-6I-B5 单账号身份 canary**：Portal 活动镜像已加入 Ed25519 issuer 与 root-only 0600 key custody；p2s 以 `portal_assertion_v2`、service-only 公钥/角色目录和 0600 SQLite replay store 验签。公网匿名保持 visitor，唯一现有账号获得 24 小时 `feishu_user` grant，`enterprise_pilot` 未授予。活动 `skills.conf` 为 `30bdc5…4492`，拒绝客户端 assertion 并将 auth-only URI 外部请求固定为 404。一次精确 Nginx recreate 只用于修复单文件 bind mount inode 漂移；镜像保持、restart=0，其他 76 个容器 ID 不变。详见 [`P0-6I-B5_PRODUCTION_SINGLE_ACCOUNT_CANARY_RECEIPT.md`](../receipts/P0-6I-B5_PRODUCTION_SINGLE_ACCOUNT_CANARY_RECEIPT.md)。

## 结论

paper2skills **没有独立 Docker Compose 项目**。它由两部分组成：

1. 静态 Playbook 目录以只读 bind mount 接入共享的 `lighthouse` Compose 项目中的 `ai_video_nginx` 容器。
2. API 后端是宿主机上的 `p2s-service.service`，不在 Docker 中。

```mermaid
flowchart LR
    U["Public user"] -->|"HTTPS 443"| N["ai_video_nginx\nCompose: lighthouse\nshared ingress"]
    N -->|"static files, read-only"| H["/opt/paper2skills/html"]
    N -->|"signed optional identity for /api/capabilities\n10.0.0.16:8765"| P["p2s-service.service\nportal_assertion_v2"]
    A["lute_portal_auth\nEd25519 issuer"] -->|"short-lived assertion"| N
    K["/opt/paper2skills/identity\nseparate Portal/p2s custody"] --> A
    K --> P
    C["skills.conf"] -->|"included by nginx.conf"| N
```

## 已核验事实

| 对象 | 已观察状态 |
|---|---|
| 主机 | `VM-0-16-ubuntu` |
| Docker | Server `26.1.3`，Docker Root `/var/lib/docker` |
| 共享 Compose 项目 | `lighthouse` |
| Compose 文件 | `/opt/ai-video/deploy/lighthouse/docker-compose.prod.yml` |
| Compose 服务 | `rendering`、`backend`、`frontend`、`portal_auth`、`nginx` |
| 入口容器 | `ai_video_nginx`，running / healthy，对外绑定 `80` 与 `443` |
| Docker 网络 | `lighthouse_ai_video_net`，容器 IP `172.20.0.7` |
| 静态挂载 | `/opt/paper2skills/html` → `/var/www/skills:ro` |
| 路由挂载 | `/opt/ai-video/deploy/lighthouse/skills.conf` → `/etc/nginx/skills.conf:ro` |
| 主配置引用 | `/opt/ai-video/deploy/lighthouse/nginx.conf` 第 1057 行 include `skills.conf` |
| 域名路由 | `server_name skills.lute-tlz-dddd.top`，root `/var/www/skills` |
| API 服务 | `p2s-service.service` loaded / active / running |
| API 工作目录 | `/opt/paper2skills/service` |
| API 监听 | 宿主机 `0.0.0.0:8765` |
| Nginx → API | 公网 `/api/capabilities` 返回 HTTP 200；`/api/chat`、`/api/agent` 返回 HTTP 503；目标均由 `10.0.0.16:8765` 处理 |
| 静态挂载同一性 | 宿主机与容器内 `build-report.json` 的 device/inode/size 一致 |
| Nginx 语法 | `docker exec ai_video_nginx nginx -t` 通过 |
| 公网路由 | 根路径返回 `302`，跳转到统一登录页，响应 IP 为 `101.34.52.232` |

盘点时 `docker compose ls` 返回 25 个 Compose 项目。`ai_video_nginx` 是多站点共享入口，不是 paper2skills 专属容器。

## 隔离操作边界

### 静态站点发布

- 可变更范围仅为 `/opt/paper2skills/html/`。
- 静态文件更新会通过现有 bind mount 直接可见，不需要 Docker restart、recreate 或 compose up。
- 发布前必须备份该目录，并校验压缩包解压目标，不允许路径越界。

### Nginx 路由变更

- 仅可变更 `/opt/ai-video/deploy/lighthouse/skills.conf`。
- 不得因 skills 需求改动共享主 `nginx.conf`、Compose 文件或其他站点的挂载。
- 必须先备份单一文件，再执行 `docker exec ai_video_nginx nginx -t`。
- reload 会影响共享入口；只能在明确生产授权后执行。默认不得 restart/recreate；若单文件 bind mount 出现 host/container inode 漂移，只能在备份、双 SHA 和逐容器影响对账齐全的独立授权下，对精确 `nginx` 服务执行 `--no-deps --force-recreate`。

### API 后端变更

- 可变更范围仅为 `/opt/paper2skills/service/` 及 `p2s-service.service`。
- 后端发布不应调用 Docker Compose。
- 重启 `p2s-service` 属于独立生产变更门禁，需要明确授权、回滚包、健康检查与日志验收。

### 绝对禁止

- `docker compose down` 或针对整个 `lighthouse` 项目的 `up --force-recreate`；不得把单服务例外扩展为项目级操作。
- `docker system prune`、`docker volume prune`、`docker network prune`。
- 对所有容器的批量 restart/stop/remove。
- 按模糊名称或 glob 对 `/opt`、Docker volume、network 做写操作。
- 读取或输出容器完整 `Env`、`skills-secret-headers.conf` 或其他密钥文件。

## 安全观察项

1. `p2s-service` 当前监听 `0.0.0.0:8765`。需在独立安全门禁中核对腾讯云安全组与宿主机防火墙；若无必要，应限制为宿主机私网接口。
2. Nginx 使用只读挂载的 `skills-secret-headers.conf` 为部分 API 注入服务端请求头。本次刻意未读取其内容，还需要在凭据轮换门禁中完成服务端扫描与供应商吊销回执。
3. 当前公网根路径被统一登录门禁拦截。这证明路由存在，不证明登录后所有静态资产与 API 已通过安全验收。
4. P0-6F 发现 `auth_gate.conf` 的 API bypass 会读取 `X-Original-URI`；skills server block 已拒绝客户端提供该头。该局部防护不能外推为所有 Portal auth_request 消费者已完成身份桥安全验收。
5. P0-S1 随后确认有效 Portal auth_request 消费者共 4 个：只有 skills 直接 include `auth_gate.conf`，apex systems、mkt、shopify 在主配置内联。四者的匿名/伪造输入继续失败关闭，但 Portal 不输出 subject/tier，所有配置的 `auth_request_set` 为 0。后续身份桥必须同时考虑四消费者的 Portal 契约兼容性；只改 `auth_gate.conf` 不等于升级全部站点。详见 [`P0-S1_PORTAL_AUTH_CONSUMER_IMPACT_MATRIX.md`](../strategy/P0-S1_PORTAL_AUTH_CONSUMER_IMPACT_MATRIX.md)。
6. P0-6I-B1 只在本地服务镜像增加 `portal_assertion_v1` 签发/验签候选与三角色合成目录；生产 systemd drop-in 继续固定 `visitor_only`，Portal、Nginx、服务运行时和角色目录均未变更。进程内 jti cache 不是多 worker 生产防重放方案，不能据此更新本图的生产身份链路。
7. P0-6I-B5 已将生产切换为 `portal_assertion_v2`，但证据只覆盖唯一账号的 24 小时 `feishu_user` canary。真实密码 UAT、持续观察、显式 revoke、live rollback 与 `enterprise_pilot` 仍是独立门禁，不得从 canary 推断为全量商业可用。

## 初始盘点时未发生（2026-08-02）

- 未修改服务器文件、Docker 配置、Nginx 配置或 systemd unit。
- 未执行 Docker restart/reload/up/down/prune。
- 未部署站点，未重启 `p2s-service`。
- 只执行了 `docker ps/inspect/compose ls`、配置语法检查、文件元数据与 HTTP 可达性检查。
