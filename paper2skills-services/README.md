# paper2skills-services

FastAPI 后端服务候选（`p2s-service`），端口 8765。接口是否可用以 `capabilities.json` 为唯一真值；Agent、MAS、飞书自动化和登录当前均不得表述为在线能力。

---

## 生产环境信息

当前唯一发布目标（2026-12-08 裁定）是 **容器栈**，不是宿主机 systemd 服务：

| 项目 | 值 |
|------|-----|
| 服务器 | `root@81.68.192.59` |
| Compose 项目 / 工作目录 | `paper2skills-workbench` / `/opt/paper2skills-workbench` |
| 服务 | `p2s-api`（镜像 `paper2skills-api:$P2S_TAG`，端口 8765 **只在 `p2s-net` 内**，不对外发布） |
| 前端 | `p2s-web`（`127.0.0.1:8092→8080`，`read_only` + tmpfs），`/api/` `/auth/` 反代到 `p2s-api:8765` |
| 进程管理 | `docker compose -f deploy/compose.yml`（回滚 = 切 `P2S_TAG` 镜像标签） |
| 日志 | `docker compose -f deploy/compose.yml logs -f p2s-api` |
| 数据库 | 容器内 `/data/paper2skills/reports.db`，宿主卷 `/opt/paper2skills-workbench/data/`（**不在发布包内，任何发布动作都不得清空或覆盖**） |
| 环境变量注入 | `deploy/compose.yml` 的 `environment:`；密钥不入库 |

> 下表是**已退役链路**（`skills.lute-tlz-dddd.top`，2026-12-08 起不再发布，站点仍可读）。
> `p2s-service` 与上面的 `p2s-api` 是两套独立进程，不要混用其路径与日志命令。

| 项目 | 值 |
|------|-----|
| 服务器 | `ubuntu@101.34.52.232`（SSH 别名 `tencent-lighthouse`） |
| 服务端口 | `8765` |
| 进程管理 | `systemd` (`p2s-service.service`) |
| 日志 | `journalctl -u p2s-service -f` |
| 源码路径 | `/opt/paper2skills/service/` |
| 数据库 | `/opt/paper2skills/service/reports.db` (SQLite) |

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

# 飞书数据接入（企业试点候选）
P2S_FEISHU_APP_ID=xxx                            # 飞书自建应用 App ID
P2S_FEISHU_APP_SECRET=xxx                        # 飞书自建应用 Secret
FEISHU_TENANT_ACCESS_TOKEN=xxx                   # 静态 Token（有 App ID/Secret 时自动刷新）

# 当前不要配置为可用承诺
# DEEPSEEK_API_KEY / FEISHU_WEBHOOK_URL / FEISHU_APP_ID / FEISHU_APP_SECRET
# 分析、自动推送和飞书登录仍为 unavailable；配置存在也不能绕过 capabilities.json。

# 鉴权
P2S_INSPECT_SECRET=xxx                           # 每日巡检接口鉴权密钥
P2S_API_KEY=p2s_xxx                              # 单个企业试点 API Key；未配置时 API 失败关闭
P2S_API_KEYS=p2s_xxx,p2s_yyy                     # 可选：逗号分隔的轮换 Key 列表

# 可选
P2S_DB_PATH=/opt/paper2skills/service/reports.db
P2S_FREE_MONTHLY_LIMIT=10                        # 历史字段；Agent unavailable 时不生效、不展示
P2S_REPORT_RETENTION_DAYS=30                     # 服务端报告保留天数
P2S_DIAGNOSIS_RETENTION_DAYS=30                  # 诊断元数据保留天数
P2S_SKILL_INDEX=/opt/paper2skills/html/assets/skill-index.json
MAS_ROOT=/opt/paper2skills/mas
```

---

## 发布门禁与生产状态

任何后续生产变更仍必须依据独立门禁执行，不能依据本 README 直接部署。基础发布证据和包位于：

- `docs/receipts/P0-6C_LOCAL_RELEASE_CANDIDATE_RECEIPT.md`
- `artifacts/p0-6c-local-release-candidate-2026-08-13/packages/`
- `paper2skills-services/deploy/RELEASE_GATE.md`

当前三个发布单元必须保持独立：静态目录、`p2s-service`、共享 `skills.conf`。`skills.conf` 候选只能由 `build_skills_conf_candidate.py` 基于新鲜 baseline 和完整 SHA-256 生成；不得复制泛化 Nginx 示例覆盖共享入口。

P0-6I-B3 已在服务器隔离端口完成 Portal HTTP adapter、真实 Nginx、p2s 双 worker 和四 host 旧布尔鉴权 harness；合成三角色、伪造头、Portal 302/503、12 路同 jti replay 均通过，活动单元零漂移。生产 systemd 仍必须保持 `visitor_only`。Portal 活动镜像缺少 `cryptography`，目标机 50.0.0 与候选 pin 46.0.4 不一致，真实 Session/角色/key custody 未验证，因此 stage 回执不得作为生产激活依据。详见 `docs/receipts/P0-6I-B3_PORTAL_RUNTIME_STAGE_RECEIPT.md`。

P0-6I-B4 已生成 Portal/p2s/skills 三个独立生产形态候选并在服务器隔离环境通过：Portal 采用精确源码变换和离线哈希 wheel context，p2s 依赖统一到目标运行时 `cryptography 50.0.0`，subject key 支持 active/transition 双读与冲突失败关闭，三个 rollback unit 预检通过。88 项本地契约、真实密码 Session、双 worker replay、精确 `skills.conf` 的 Nginx 语法和全容器/镜像零漂移均通过。正式密钥/角色/备份/canary 尚未授权，生产仍保持 `visitor_only`。详见 `docs/receipts/P0-6I-B4_THREE_UNIT_PRODUCTION_CANDIDATE_RECEIPT.md`。

P0-6I-B5 已在授权生产门禁中完成正式 key/role custody、三份实体备份与唯一现有账号的 `feishu_user` 24 小时 canary。公网匿名仍为 visitor，canary 为 feishu_user，伪造 assertion=400、重放降级、四个旧 Portal 消费者保持匿名 302 / 有效 Session 200；`enterprise_pilot` 未授予。因单文件 bind mount inode 被替换，门禁按精确 `nginx --no-deps --force-recreate` 重挂载一次，逐容器对比确认该步只有 `ai_video_nginx` ID 改变；后续脚本已固定原 inode 写入和 host/container 双 SHA。详见 `docs/receipts/P0-6I-B5_PRODUCTION_SINGLE_ACCOUNT_CANARY_RECEIPT.md`。

上传、服务重启、共享 Nginx reload/recreate 和静态目录写入始终需要独立明确门禁。不得对 Compose 项目或其他 Docker 批量操作；单文件 bind mount 只有在确认 inode 漂移、备份完整且获得生产授权时，才可对精确 `nginx` 服务执行 `--no-deps --force-recreate`。

---

## API 路由速查

| 方法 | 路径 | 用途 | 鉴权 |
|------|------|------|------|
| GET | `/api/capabilities` | 返回角色化能力真值；匿名 visitor，B5 唯一 canary 可为 feishu_user | `portal_assertion_v2`；无效/无授权统一失败关闭 |
| POST | `/api/diagnosis` | 证据绑定诊断；缺数、冲突、超时或模型失败时明确降级 | 请求内数据授权契约 |
| POST | `/api/diagnosis/{id}/confirm` | 记录人工边界确认；不代表结论审批或自动执行授权 | 诊断 ID + 明确确认 |
| POST | `/api/agent` | 固定失败关闭，不调用模型；等待独立 Agent 契约 | 当前真值为 unavailable |
| POST | `/api/chat` | 固定失败关闭，不调用模型；等待独立 Chat 契约 | 当前真值为 unavailable |
| POST | `/api/agent/check-limit` | Agent 不可用时同步失败关闭 | 当前真值为 unavailable |
| POST | `/api/agent/record-usage` | Agent 不可用时不记录用量 | 当前真值为 unavailable |
| POST | `/api/reports` | 显式同意远端同步后保存 Agent 报告；默认 30 天清理 | `remote_sync_consent=true` + session key |
| GET  | `/api/reports` | 按 session key 查询未过期报告 | session key |
| DELETE | `/api/reports/{id}` | 删除属于指定 session key 的报告 | session key |
| GET | `/api/privacy/status` | 查询当前存储默认值、保留期与处理者边界 | 无 |
| GET | `/api/privacy/export` | 导出当前匿名 session 的报告与用量记录 | session key |
| DELETE | `/api/privacy/data` | 删除当前匿名 session 的报告与用量记录 | session key |
| DELETE | `/api/privacy/account` | 登录能力关闭时固定失败；仅未来显式 OAuth 模式可删除账号资料 | 当前 unavailable |
| GET  | `/api/feishu-data` | 企业试点只读拉取飞书多维表格 | 服务端显式配置的 Bearer Key + 字段白名单 |
| GET  | `/api/feishu-data/schema` | 查看字段模板 | 无 |
| GET  | `/api/v1/skills/search` | 企业试点搜索 Skill | 服务端显式配置的 Bearer Key |
| GET  | `/api/v1/skills/{id}` | 企业试点 Skill 详情 | 服务端显式配置的 Bearer Key |
| POST | `/api/daily-inspect` | cron 每日巡检 | 必须配置非空 `P2S_INSPECT_SECRET` |
| POST | `/api/feishu-callback` | 当前固定失败关闭，不创建外部消息或模型任务 | 当前真值为 unavailable |
| POST | `/api/feishu-event` | 当前固定失败关闭，不读取文档或调用模型 | 当前真值为 unavailable |
| POST | `/api/mas/run` | 当前固定失败关闭，不触发工作流 | 当前真值为 unavailable |
| GET  | `/api/mas/run/{id}` | 当前固定失败关闭 | 当前真值为 unavailable |
| POST | `/api/mas/approve/{id}` | 当前固定失败关闭 | 当前真值为 unavailable |
| POST | `/api/mas/reject/{id}` | 当前固定失败关闭 | 当前真值为 unavailable |
| GET  | `/api/mas/workflows` | 当前固定失败关闭 | 当前真值为 unavailable |
| GET  | `/auth/login` | 当前固定 503；等待身份与 tier 映射独立门禁 | capability unavailable |
| GET  | `/auth/callback` | 当前固定 503，不交换 token | capability unavailable |
| GET  | `/auth/me` | visitor-only 模式返回匿名身份 | 不信任 `p2s_auth` Cookie |

---

## 只读运维命令

```bash
# 查看日志（实时）
journalctl -u p2s-service -f

# 查看最近 50 条日志
journalctl -u p2s-service -n 50

# 检查服务状态
sudo systemctl status p2s-service

# 查看数据库
sqlite3 /opt/paper2skills/service/reports.db ".tables"
sqlite3 /opt/paper2skills/service/reports.db "SELECT count(*) FROM agent_reports;"
```

重启、接口 POST、Nginx reload、文件替换或清理均不属于只读操作，必须使用对应的独立门禁与回执。

---

## 回滚 SOP

```bash
# 1. 停止服务
sudo systemctl stop p2s-service

# 2. 恢复上一版本（从备份）
cp /opt/paper2skills/service/app.py.bak /opt/paper2skills/service/app.py

# 3. 重启
sudo systemctl start p2s-service

# 4. 验证
curl http://localhost:8765/api/mas/workflows
```

---

## cron 每日巡检

> **本仓库对定时器的证据只落在已退役链路上**，且自 2026-12-08 起脚本默认请求
> `https://skill.sagegogo.com`（唯一发布目标）。在动手前必须回服务器实查，不要照抄下表。

退役链路（`101.34.52.232`）上曾有的配置——`docs/receipts/P0-3_CREDENTIAL_REMEDIATION_RECEIPT.md:98`
是仓库内唯一一次只读复查记录：

```bash
# crontab -l 查看
0 9 * * * /opt/paper2skills/service/daily_inspect.sh
```

脚本路径：`/opt/paper2skills/service/daily_inspect.sh`（宿主机 systemd 链路的服务副本，
**不是**本仓库这份 `paper2skills-services/daily_inspect.sh`；两者互不同步）

当前链路（`81.68.192.59`）是否配有 crontab，本仓库**没有留证据**。核对方式（只读）：

```bash
ssh -i "$P2S_SSH_KEY" -o IdentitiesOnly=yes root@81.68.192.59 'crontab -l'
```

`p2s-api` 容器自身不带调度器，`deploy/compose.yml` 也没有 cron 服务，所以若这里显示为空，
巡检就不会自动发生——需要手工触发时直接调接口（`app.py:1088`）：

```bash
curl -sS --fail -X POST https://skill.sagegogo.com/api/daily-inspect \
  -H "Content-Type: application/json" \
  --data-binary "{\"secret\":\"$P2S_INSPECT_SECRET\",\"skus\":[{\"id\":\"SKU-001\",\"name\":\"硅胶婴儿餐具\",\"dos\":28,\"acos\":32}]}"
```

⚠ 接口是**异步**的：回 `{"code":0,...}` 只表示任务已入队，实际产出走 `push_feishu_text()`
群通知；`skus` 传空数组同样会推一条「无数据」告警，**不要用空列表做连通性探针**。
另外 `P2S_INSPECT_SECRET` 未配置时直接 401（fail closed），不会执行巡检。

修改巡检 SKU 列表：编辑脚本的 `SKUS_JSON` 变量，格式：
```json
[{"name":"暖奶器","id":"SKU-001","dos":28,"acos":32},...]
```
