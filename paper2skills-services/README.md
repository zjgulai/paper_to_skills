# paper2skills-services

FastAPI 后端服务（容器名 `p2s-api`），端口 8765。接口是否可用以 `capabilities.json` 为唯一真值。

> **2026-12-11 商务层下线**：本服务已从「商务后端」收敛为「能力真值 + MAS 执行」两个面。
> `app.py` 由 **1,789 行 → 340 行**（实测 `git diff --stat`：+59 / −1,508）。
> 删除的路由组：`/api/diagnosis*`、`/api/chat`、`/api/agent*`、`/api/reports*`、`/api/privacy/*`、
> `/api/feishu*`、`/api/v1/skills/*`、`/api/daily-inspect`、`/auth/*`（连同 SQLite 会话库、`DEEPSEEK_*` 调用、
> freemium 配额与 `upgrade_url`、`feishu_oauth.py`、`daily_inspect.sh`、`FEISHU_OAUTH_SETUP.md`）。
> **现存路由只有** `/healthz`、`/api/capabilities`、`/api/mas/*`；`capabilities.json` 由 13 条降到 **3 条**。
> 复活上述任何接口都需重新设计并过门禁——`tests/test_capability_truth.py` 的 `RETIRED_ROUTE_PREFIXES`
> 会把它们逐个判红。

---

## 生产环境信息

当前唯一发布目标（2026-12-08 裁定）是 **容器栈**，不是宿主机 systemd 服务：

| 项目 | 值 |
|------|-----|
| 服务器 | `root@81.68.192.59` |
| Compose 项目 / 工作目录 | `paper2skills-workbench` / `/opt/paper2skills-workbench` |
| 服务 | `p2s-api`（镜像 `paper2skills-api:$P2S_TAG`，端口 8765 **只在 `p2s-net` 内**，不对外发布） |
| 前端 | `p2s-web`（`127.0.0.1:8092→8080`，`read_only` + tmpfs），仅 `/api/` 反代到 `p2s-api:8765`（`/auth/` 反代块已随商务层删除，见 `deploy/nginx.conf:38`） |
| 进程管理 | `docker compose -f deploy/compose.yml`（回滚 = 切 `P2S_TAG` 镜像标签） |
| 日志 | `docker compose -f deploy/compose.yml logs -f p2s-api` |
| 数据库 | **容器栈内已无数据库**：SQLite 会话库、`/data/paper2skills` 卷与 `P2S_DB_PATH` 随商务层一并删除（实测 `git diff deploy/compose.yml`：`volumes:` 整段与 3 个 env 已移除；`git diff deploy/Dockerfile.api`：`RUN mkdir -p /data/paper2skills` 与 `skill-index.json` COPY 已移除）。宿主上 `/opt/paper2skills-workbench/data/` 若仍存在，属历史遗留数据，**不在发布包内、任何发布动作都不得清空或覆盖**，其去留待单独裁定 |
| 环境变量注入 | `deploy/compose.yml` 的 `environment:` 现仅 2 项（实测：`P2S_IDENTITY_MODE: visitor_only`、`SITE_URL`）；密钥不入库 |

> 下表是**已退役链路**（`skills.lute-tlz-dddd.top`，2026-12-08 起不再发布，站点仍可读）。
> `p2s-service` 与上面的 `p2s-api` 是两套独立进程，不要混用其路径与日志命令。

| 项目 | 值 |
|------|-----|
| 服务器 | `ubuntu@101.34.52.232`（SSH 别名 `tencent-lighthouse`） |
| 服务端口 | `8765` |
| 进程管理 | `systemd` (`p2s-service.service`) |
| 日志 | `journalctl -u p2s-service -f` |
| 源码路径 | `/opt/paper2skills/service/` |
| 数据库 | `/opt/paper2skills/service/reports.db` (SQLite)——**仓库侧已无该表的实现**，此为宿主机上的历史数据 |

---

## 环境变量

```bash
# P0-6C 默认/回滚身份策略（非密钥）
P2S_IDENTITY_MODE=visitor_only

# P0-6I-B5 生产单账号 canary（正式路径见受控 systemd drop-in）
# P2S_IDENTITY_MODE=portal_assertion_v2
# P2S_PORTAL_PUBLIC_KEYS_FILE=/opt/paper2skills/identity/p2s/p2s-public-keys.json
# P2S_ROLE_DIRECTORY_PATH=/opt/paper2skills/identity/p2s/role-directory.json
# P2S_PORTAL_REPLAY_DB_PATH=/opt/paper2skills/identity/p2s/runtime/replay.db

# P0-6I-B1 仅本地候选；生产不得据此启用
# P2S_IDENTITY_MODE=portal_assertion_v1
# P2S_PORTAL_ASSERTION_KEYS_FILE=/repository-external/path/assertion-keys.json
# P2S_ROLE_DIRECTORY_PATH=/path/to/reviewed/role-directory.json
# P2S_PORTAL_ASSERTION_AUDIENCE=paper2skills
# P2S_PORTAL_ASSERTION_ISSUER=lute-portal

# 能力真值与 CORS（app.py:30-52 读取）
SITE_URL=https://skill.sagegogo.com              # 进 CORS allow_origins；生产 compose 已显式设同值
P2S_CAPABILITY_TRUTH_PATH=                       # 留空即用同目录 capabilities.json
P2S_CORS_ORIGINS=                                # 逗号分隔的额外放行源；留空即不追加

# MAS 工作流根目录（app.py 读取；容器内未挂载时 _get_mas() 返回 None → 503 MAS not available）
MAS_ROOT=/opt/paper2skills/mas

# 飞书数据接入 / 每日巡检 / 企业试点 Key —— 2026-12-11 起全部无读取方
# P2S_FEISHU_APP_ID / P2S_FEISHU_APP_SECRET / FEISHU_TENANT_ACCESS_TOKEN
# FEISHU_WEBHOOK_URL / P2S_INSPECT_SECRET / P2S_API_KEY / P2S_API_KEYS
# DEEPSEEK_API_KEY / P2S_DB_PATH / P2S_FREE_MONTHLY_LIMIT
# P2S_REPORT_RETENTION_DAYS / P2S_DIAGNOSIS_RETENTION_DAYS / P2S_SKILL_INDEX
# 上述变量在 paper2skills-services 的非测试代码里已 **0 个读取方**（实测 grep），
# 配置它们不能开启任何能力；能力开关的唯一真值仍是 capabilities.json。
# （DEEPSEEK_API_KEY / CLIPROXY_* / EVOLVE_MODEL 仍被 skill-evolution 脚本读取，那是离线工具链，不是本服务。）
```

---

## 发布门禁与生产状态

任何后续生产变更仍必须依据独立门禁执行，不能依据本 README 直接部署。基础发布证据和包位于：

- `docs/receipts/P0-6C_LOCAL_RELEASE_CANDIDATE_RECEIPT.md`
- `artifacts/p0-6c-local-release-candidate-2026-08-13/packages/`
- `paper2skills-services/deploy/RELEASE_GATE.md`

> ⚠ **以下四段（P0-6C 起至 B5）取证对象是已退役链路那台宿主机上的 systemd `p2s-service` 与共享
> `skills.conf`，不是 2026-12-08 裁定后的发布目标（`/opt/paper2skills-workbench` 容器栈）。
> 它们作为门禁历史保留，不得据此执行当前部署；其中提到的 `feishu_user` canary、`enterprise_pilot`
> 等身份面已随商务层下线（B5 的 24 小时 canary 授权于 2026-08-15 到期）。**

当前三个发布单元必须保持独立：静态目录、`p2s-service`、共享 `skills.conf`。`skills.conf` 候选只能由 `build_skills_conf_candidate.py` 基于新鲜 baseline 和完整 SHA-256 生成；不得复制泛化 Nginx 示例覆盖共享入口。

P0-6I-B3 已在服务器隔离端口完成 Portal HTTP adapter、真实 Nginx、p2s 双 worker 和四 host 旧布尔鉴权 harness；合成三角色、伪造头、Portal 302/503、12 路同 jti replay 均通过，活动单元零漂移。生产 systemd 仍必须保持 `visitor_only`。Portal 活动镜像缺少 `cryptography`，目标机 50.0.0 与候选 pin 46.0.4 不一致，真实 Session/角色/key custody 未验证，因此 stage 回执不得作为生产激活依据。详见 `docs/receipts/P0-6I-B3_PORTAL_RUNTIME_STAGE_RECEIPT.md`。

P0-6I-B4 已生成 Portal/p2s/skills 三个独立生产形态候选并在服务器隔离环境通过：Portal 采用精确源码变换和离线哈希 wheel context，p2s 依赖统一到目标运行时 `cryptography 50.0.0`，subject key 支持 active/transition 双读与冲突失败关闭，三个 rollback unit 预检通过。88 项本地契约、真实密码 Session、双 worker replay、精确 `skills.conf` 的 Nginx 语法和全容器/镜像零漂移均通过。正式密钥/角色/备份/canary 尚未授权，生产仍保持 `visitor_only`。详见 `docs/receipts/P0-6I-B4_THREE_UNIT_PRODUCTION_CANDIDATE_RECEIPT.md`。

P0-6I-B5 已在授权生产门禁中完成正式 key/role custody、三份实体备份与唯一现有账号的 `feishu_user` 24 小时 canary。公网匿名仍为 visitor，canary 为 feishu_user，伪造 assertion=400、重放降级、四个旧 Portal 消费者保持匿名 302 / 有效 Session 200；`enterprise_pilot` 未授予。因单文件 bind mount inode 被替换，门禁按精确 `nginx --no-deps --force-recreate` 重挂载一次，逐容器对比确认该步只有 `ai_video_nginx` ID 改变；后续脚本已固定原 inode 写入和 host/container 双 SHA。详见 `docs/receipts/P0-6I-B5_PRODUCTION_SINGLE_ACCOUNT_CANARY_RECEIPT.md`。

上传、服务重启、共享 Nginx reload/recreate 和静态目录写入始终需要独立明确门禁。不得对 Compose 项目或其他 Docker 批量操作；单文件 bind mount 只有在确认 inode 漂移、备份完整且获得生产授权时，才可对精确 `nginx` 服务执行 `--no-deps --force-recreate`。

---

## API 路由速查（2026-12-11 商务层下线后全量）

`app.py` 现注册 **7 条**路由，实测 `grep -n "@app\.\(get\|post\)" app.py`：

| 方法 | 路径 | 用途 | 鉴权 / 失败关闭 |
|------|------|------|------|
| GET | `/healthz` | 容器健康探针，只回 `status` / `service` / `identity_mode`，不披露密钥 | 无 |
| GET | `/api/capabilities` | 返回角色化能力真值（现为 3 条：`public_knowledge` / `agent_catalog` / `mas_execution`）；真值源缺失、结构非法、`capabilities` 为空或 `default_role` 不在 `roles` 内 → **503 `capability_truth_unavailable`** | `portal_assertion_v2`；无效/无授权统一回落 visitor |
| POST | `/api/mas/run` | 排队触发一次 MAS 工作流（后台执行，回 `run_id`） | 先查 `mas_execution`；真值 `unavailable` → **503**，MAS 未挂载 → 503 `MAS not available`，未知工作流 → 400 |
| GET | `/api/mas/run/{run_id}` | 查询该 run 的状态与结果 | 同上；不在内存表 → 404 |
| POST | `/api/mas/approve/{run_id}` | HITL 通过后恢复 run | 同上；`resume` 失败 → 400 |
| POST | `/api/mas/reject/{run_id}` | HITL 拒绝后终止 run | 同上 |
| GET | `/api/mas/workflows` | 列出可用工作流、运行时模式与待审批项 | 同上 |

> **`/api/mas/*` 目前是失败关闭的**：`capabilities.json` 把 `mas_execution` 记为 `unavailable`，
> 所以七个路由里只有 `/healthz` 与 `/api/capabilities` 实际可服务。**不要据此声称 Agent 在线执行**。
> 503 响应体固定含 `capabilities_url` 指向 `/agents.html`（该页在站点上确实存在，是目录页而非执行页）。

### 已删除、且被测试钉住不得复活的路由

| 路由组 | 删除前状态 | 复活需过什么 |
|---|---|---|
| `/api/diagnosis`、`/api/diagnosis/{id}/confirm` | 证据绑定诊断 + 人工边界确认 | 需重新设计数据授权契约与 SQLite 存储；`tests/test_capability_truth.py` 的 `RETIRED_ROUTE_PREFIXES` 直接判红 |
| `/api/chat`、`/api/agent`、`/api/agent/check-limit`、`/api/agent/record-usage` | 固定 503，从未调用模型 | 同上（含 `DEEPSEEK_*` 出网链路） |
| `/api/reports`（POST/GET/DELETE） | 需 `remote_sync_consent=true` + session key | 需重新定义报告存储、保留期与删除路径 |
| `/api/privacy/status`、`/export`、`/data`、`/account` | 匿名会话导出/删除 | **注意**：这些路由删除后，站点不再有服务端删除面；隐私承诺需按新现实重写，不得沿用旧 `privacy.html` 文案 |
| `/api/feishu-data`、`/api/feishu-data/schema`、`/api/feishu-callback`、`/api/feishu-event` | 试点只读拉表 / 卡片回调 / 事件订阅 | 需飞书自建应用凭据注入 + 字段白名单设计（`requests` 依赖已随之下线） |
| `/api/v1/skills/search`、`/api/v1/skills/{id}` | Bearer Key 企业试点 | 需重新引入 Key 体系与 `P2S_SKILL_INDEX` 装载 |
| `/api/daily-inspect` | cron 巡检，`P2S_INSPECT_SECRET` 鉴权 | `daily_inspect.sh` 已 `git rm` |
| `/auth/login`、`/auth/callback`、`/auth/me` | 503 / visitor 匿名身份 | `feishu_oauth.py` 已删；身份模式仍由 `portal_identity*.py` 处理，但不再有登录入口 |

---

## 只读运维命令

**发布目标（容器栈，`root@81.68.192.59`）**：

```bash
# 日志
docker compose -f deploy/compose.yml logs --tail 50 p2s-api
docker compose -f deploy/compose.yml logs -f p2s-api

# 进程与镜像（回滚点是镜像标签，不是目录）
docker compose -f deploy/compose.yml ps
docker image ls paper2skills-api
docker inspect --format '{{json .Config.Image}}' p2s-api

# 只读接口回读（在宿主机上，8765 不在公网发布）
curl -sS http://127.0.0.1:8765/healthz
curl -sS http://127.0.0.1:8765/api/capabilities | head -c 400
```

**已退役链路（`ubuntu@101.34.52.232` 宿主机 systemd，2026-12-08 起不再发布）**：

```bash
journalctl -u p2s-service -n 50          # 只读日志
sudo systemctl status p2s-service         # 只读状态
sqlite3 /opt/paper2skills/service/reports.db ".tables"   # 历史库；仓库侧已无该表实现
```

重启、接口 POST、Nginx reload、文件替换或清理均不属于只读操作，必须使用对应的独立门禁与回执。

---

## 回滚 SOP

⚠ **旧版本节写的 `systemctl stop` + `cp app.py.bak` 属已退役链路，且其备份源 `app.py.bak` 对应的仓库实现已删除，照此操作会把一个已下线商务版 app.py 推回线上——不得执行。**

发布目标链路的回滚 = 切回上一个不可变镜像标签。`make deploy` 在覆盖任何东西之前会给在跑容器打 `pre-<STAMP>` 标签（`Makefile:117`），并把旧 `deploy/` 打包备份，回滚命令由同一次发布打印出来（`Makefile:143`）：

```bash
# 只回滚应用（未改 compose/nginx 时）
ssh -i "$P2S_SSH_KEY" -o IdentitiesOnly=yes root@81.68.192.59 \
  'cd /opt/paper2skills-workbench && P2S_TAG=pre-<STAMP> docker compose -f deploy/compose.yml up -d --no-build --force-recreate'

# 本批若同时改了 compose.yml / nginx.conf，先解回滚包再执行上面那条
ssh -i "$P2S_SSH_KEY" -o IdentitiesOnly=yes root@81.68.192.59 \
  'tar -xzf <BACKUP_DIR>/deploy.pre-<STAMP>.tar.gz -C /opt/paper2skills-workbench'
```

> **本批特别提醒**：2026-12-11 商务层下线改了 `deploy/compose.yml`（去掉 3 个 env + `volumes:`）与
> `deploy/nginx.conf`（去掉 `/auth/` 块）。**这批已于 2026-12-11 21:11 发布**（不可变标签
> `d8be2d0826d8`，回滚点 `pre-20261211-211110`，旧 `deploy/` 已备份到
> `/opt/paper2skills-workbench-backups/deploy.pre-20261211-211110.tar.gz`）。
> 正因为改了 compose 与 nginx，**回滚必须先解那个备份包再切 `P2S_TAG`**——只切标签会把
> 新 compose 配旧镜像或反之。

---

## 定时任务与每日巡检（仓库侧实现已删除）

`paper2skills-services/daily_inspect.sh` 已于 2026-12-11 `git rm`，`/api/daily-inspect` 路由与
`P2S_INSPECT_SECRET` 读取方同时不存在。**因此本节原先的操作步骤（编辑脚本 `SKUS_JSON`、
用 `curl -X POST …/api/daily-inspect` 手工触发、`push_feishu_text()` 群通知）在仓库内已不可执行**，
不再作为可照做的流程保留。

仍成立的两条事实：
- 退役链路宿主机上是否还挂着 `0 9 * * * /opt/paper2skills/service/daily_inspect.sh` **未复核**——
  仓库内唯一一次只读复查是 `docs/receipts/P0-3_CREDENTIAL_REMEDIATION_RECEIPT.md:98`。该脚本副本在宿主机上，
  与本仓库那份不同步；要不要停，属单独授权项。
- 发布目标侧（`81.68.192.59`）本来就没调度器：`p2s-api` 容器不带 cron，`deploy/compose.yml` 也没有 cron 服务。
  只读核对方式：

```bash
ssh -i "$P2S_SSH_KEY" -o IdentitiesOnly=yes root@81.68.192.59 'crontab -l'
```
