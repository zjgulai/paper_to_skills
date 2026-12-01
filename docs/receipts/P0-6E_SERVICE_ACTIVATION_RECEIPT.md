# P0-6E 服务单元受控激活回执

执行日期：2026-08-14（Asia/Shanghai）  
证据等级：`L4-authorized-live-service-only`  
门禁结论：**服务单元激活 PASS；P0-6 总门禁与公网入口仍为 NO-GO**

## 1. 授权与边界

本门禁只授权 `/opt/paper2skills/service/`、对应 SQLite 一致性备份和 `p2s-service.service` 的 visitor-only drop-in。允许在精确备份与自动回滚保护下重启服务。

明确排除且未发生：`skills.conf` 替换、Nginx reload/restart、静态活动目录写入、Docker 容器变更、依赖安装/升级、历史数据删除。

## 2. 激活前对抗性发现

### 回滚无法恢复“文件原本不存在”

P0-6C 回滚脚本强制要求备份中存在 `capabilities.json`，但新鲜生产基线证明该文件原本不存在。原脚本因此无法恢复真实缺失状态。已改为互斥状态：存在文件则恢复文件；存在 `no-existing-capabilities.marker` 则精确删除候选文件。systemd drop-in 使用相同缺失标记策略。

### 旧候选会在启动时删除生产记录

只读 SQLite 预检发现旧候选启动时会立即清理：

- 4/4 条历史 `agent_reports`；
- 2/2 条旧月份 `session_usage`；
- `diagnosis_runs` 当时尚不存在。

本门禁没有该数据删除授权，因此旧候选被阻断。新候选增加 `P2S_RETENTION_MUTATION_ENABLED`，默认值和生产 drop-in 均固定为 `0`。30 天阈值及清理实现仍保留，但真实删除必须进入独立数据操作门禁。

### 依赖未锁定

原 `requirements.txt` 是无版本约束的 FastAPI/Uvicorn/Requests。新服务包锁定为当前生产已安装版本：FastAPI 0.138.0、Starlette 1.3.1、Uvicorn 0.49.0、Requests 2.34.2；本门禁没有执行 pip/uv 安装或升级。

## 3. 新候选与测试

- 服务包：`p2s-service-p0-6e-20260814.tar.gz`
- 包 SHA-256：`bb9edf43d6800d9e9f28dd409d55102deabaf58715ba329f3ebbfb0860d126cb`
- 成员：`app.py`、`feishu_oauth.py`、`capabilities.json`、`requirements.txt`、`p0-6c-identity.conf`
- Python 3.12 + 生产同版本依赖：`41 passed`
- 生产 Python 3.10 编译与依赖版本对账：PASS
- staging：`/opt/paper2skills/staging/p0-6e-20260814T100042+0800/`
- staging manifest SHA-256：`cbebb75373b09bef73f552f510e6fcdffd26e3ab46b5fe24b7a81bf8f60e47c1`

## 4. 生产基线与备份

激活前活动基线：

| 对象 | 状态 / SHA-256 |
|---|---|
| `app.py` | `5ceda964f1a368ec1fe43d3f3d85ae49f2d16fd9a3295bac82b4ad0940e32900` |
| `feishu_oauth.py` | `4a091650a92d197c715d011ef48dc0fe7a8338b3a18a2ce11520409941688b3d` |
| `capabilities.json` | 不存在 |
| identity drop-in | 不存在 |
| `reports.db` | 40,960 bytes；`4cc3ed194e69922a6d6c46b592588565e9ff3d57a5f8cdd3f17a36a7167bef40` |
| `p2s-service` | active/running；PID `1442451` |

回滚备份：`/opt/paper2skills/backups/p0-6e-20260814T100042+0800/`，mode 0700。SQLite 使用在线一致性 backup API，`integrity_check=ok`，4 条报告、2 条用量、0 个用户完整；备份清单 SHA-256 为 `d89aea9928ccbaecf7aa84824b99a96ae970e9305a7d61f923ed4b0bfc3cf537`。

在线 SQLite 备份的物理字节哈希不同于源文件，但回滚后活动数据库与备份逐字节相同，逻辑表结构、完整性和行计数相同。

## 5. 执行过程与自动回滚证明

首次激活时，脚本在 systemd 已报告 active、但 Uvicorn 尚未监听 8765 的约 1 秒窗口内开始 smoke，收到 `connection refused`。错误 trap 自动执行完整回滚：

- app/OAuth 恢复旧哈希；
- 数据库恢复至受校验备份；
- `capabilities.json` 和 identity drop-in 恢复为不存在；
- 旧服务重新 active/running；
- 4 条报告和 2 条用量保持完整。

journal 证明故障是 socket readiness 竞态，不是候选 import 或运行异常。readiness 探针随后增加最多 5 秒的连接重试；回滚状态重新验收后，执行本门禁内最后一次激活并通过。

## 6. 最终生产状态

复核时间：2026-08-14 10:06:21（Asia/Shanghai）。

| 对象 | 最终状态 / SHA-256 |
|---|---|
| `app.py` | `1663c6f921a7df9234be27ff8a5256ec542da0b63d498d6aa20ea171af22915d` |
| `feishu_oauth.py` | `cab7dc89ffe40420bf2aab00cfedc73a2ee7dcc70f8bc1bf7950f1c039173790` |
| `capabilities.json` | `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068` |
| identity drop-in | `616e1c060841a900e59e97f6fdee5e7f88e34859871bed43412b8448bff7babd` |
| `p2s-service` | active/running；PID `1734095`；`NRestarts=0` |
| 私网 `/api/capabilities` | HTTP 200 |

最终稳定 smoke 连续通过：

- `/api/capabilities` 返回 visitor、`visitor_only`、未登录和 `portal_visitor_fail_closed`；
- Chat、Agent、飞书登录、OAuth callback、飞书 callback/event、Agent 查额/记账共 8 个端点均为 HTTP 503 `capability_unavailable`；
- `retention_mutation_enabled=false`；
- 4 条旧报告、2 条旧用量全部保留；新建空 `diagnosis_runs` 表，0 行；
- 数据库 `integrity_check=ok`；
- 成功激活后的 journal 无 Traceback、ERROR、CRITICAL 或 Exception。

## 7. 隔离边界证明

- 活动 `skills.conf` 仍为 `bd91937c8aaf8e814d6f27405d0c5d4753d289e979a7a1664bee0582159c5a62`。
- 静态 `build-report.json` 仍为 `0724df27cd0bc7c29790394f6d4d375befced09d966a500fbaae5bc9e22e56a1`，公网仍返回 1373 Skills / 25 域 / 15337 边。
- `ai_video_nginx` 仍为 running/healthy，启动时间仍为 `2026-08-11T02:06:49.371229405Z`。
- 没有执行 Nginx reload、容器 restart、Compose 或静态发布。

## 8. 事实、推断与未确定项

### 事实

- 能力真值与 visitor-only 服务已在生产宿主机激活。
- 服务端 8 个无后端支撑/未授权入口已真实失败关闭。
- 首次 readiness 失败触发了完整自动回滚，第二次激活后稳定 smoke 通过。
- 历史数据没有被删除；30 天生产删除当前明确未激活。

### 推断

- 当前服务单元具备进入共享入口切换门禁的条件。
- 503 和代码路径证明这些探针没有进入模型/飞书副作用函数；本门禁没有供应商侧网络日志，因此不把它表述为外部供应商审计证明。

### 未确定

- 公网 Nginx 仍使用旧路由，Chat/Agent 直连入口尚未关闭，`/api/capabilities` 尚未切到新服务。
- 静态页面仍为旧生产构建，页面角色提示尚未与新服务做公网逐项对账。
- 30 天清理何时、以何种审批和备份策略删除当前 4+2 条历史记录。
- Portal 登录身份何时能提供签名、抗重放的企业角色映射。

## 9. 下一独立门禁建议

建议 **P0-6F：共享入口受控切换**，只允许：

1. 重新核对活动 `skills.conf` 完整哈希仍为 P0-6D baseline；
2. 创建单文件时间戳备份并复验回滚脚本；
3. 原子安装已通过临时 `nginx -t` 的精确候选；
4. 在活动配置上再次 `nginx -t` 后只执行 `nginx -s reload`，不 restart/recreate 容器；
5. 验证 `/api/capabilities` 指向新服务，Chat/Agent 返回 503，旧 Direct DeepSeek 路由消失；
6. 验证匿名 Portal 边界与已登录浏览器行为，失败则只回滚 `skills.conf` 并 reload。

P0-6F 不包含静态目录发布或数据保留删除。

## 10. 证据索引

- [`SERVICE_ACTIVATION_POSTFLIGHT.json`](../../artifacts/p0-6e-service-activation-2026-08-14/SERVICE_ACTIVATION_POSTFLIGHT.json)
- [`P0-6E-GATE-MANIFEST.json`](../../artifacts/p0-6e-service-activation-2026-08-14/P0-6E-GATE-MANIFEST.json)
- [`service-release-manifest.json`](../../artifacts/p0-6e-service-activation-2026-08-14/packages/service-release-manifest.json)
- [`p0_6e_service_smoke.py`](../../artifacts/p0-6e-service-activation-2026-08-14/p0_6e_service_smoke.py)
- [`rollback_service.sh`](../../paper2skills-services/deploy/rollback_service.sh)

