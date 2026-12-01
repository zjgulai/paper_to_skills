# P0-6F 共享入口受控切换回执

日期：2026-08-14  
目标：腾讯云 CVM 上海 `101.34.52.232` / `https://skills.lute-tlz-dddd.top/`  
证据等级：L4 production ingress-only  
本单元结论：**PASS**  
P0-6 总门禁：**NO-GO**

## 1. 授权与边界

本门禁仅授权：

1. 为 `/opt/ai-video/deploy/lighthouse/skills.conf` 创建单文件精确备份；
2. 原位安装经隔离语法测试的候选；
3. 在活动配置上执行 `nginx -t`；
4. 语法通过后只执行一次 `docker exec ai_video_nginx nginx -s reload`；
5. 失败时只恢复该文件并 reload。

明确未授权且未发生：静态站点发布、`p2s-service` 源码或 unit 变更、服务 restart、Docker restart/recreate/compose 操作、其他站点配置变更、数据库写入或删除、密钥读取或导出。

## 2. 新鲜基线与前置门禁

切换前重新观察到：

| 对象 | 基线 |
|---|---|
| 活动 `skills.conf`（宿主机与容器） | `bd91937c8aaf8e814d6f27405d0c5d4753d289e979a7a1664bee0582159c5a62` |
| `p2s-service` | active/running；PID `1734095`；`NRestarts=0` |
| 数据行数 | `agent_reports=4`、`session_usage=2`、`diagnosis_runs=0`、`users=0` |
| Nginx 容器 | healthy；StartedAt `2026-08-11T02:06:49.371229405Z`；master PID `1` |
| 生产静态构建 | `0724df27cd0bc7c29790394f6d4d375befced09d966a500fbaae5bc9e22e56a1` |
| P0-6F stage / backup | 均不存在 |

候选哈希为 `0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162`。候选在容器独立 `/tmp/p0-6f-20260814T102808p0800/` 中通过 `nginx -t`，测试后临时目录精确清理；活动配置哈希和 master PID 未改变。完整服务契约测试为 `42 passed`，仅有 Starlette TestClient 的已知 httpx 弃用警告。

## 3. 对抗性审计发现与阻断

### 已确认脆弱点

切换前的共享 `/etc/nginx/auth_gate.conf` 使用客户端可控的 `X-Original-URI` 判断 API 豁免，并把 `$request_uri` 传给 Portal auth。生产只读探针确认：

- 正常匿名访问 `/` 返回 `302` 登录跳转；
- 对同一路径伪造 `X-Original-URI: /api/v1/health` 时返回 `200`。

这证明客户端头可以绕过 skills 域的 Portal 页面门禁。直接激活 P0-6D 原候选因此被阻断。

### 本门禁内的最小修复

由于共享 `auth_gate.conf` 不在本门禁授权范围内，只在 skills server block、引入 auth gate 之前新增精确拒绝：

```nginx
if ($http_x_original_uri != "") { return 400; }
```

转换器增加唯一性与幂等测试。活动后公网复验：伪造头固定返回 `400`；正常匿名根路径仍返回 `302`；三个能力真值路由不转发客户端 `Authorization`；配置中 `api.deepseek.com` 出现次数为 `0`。

### 未扩大的安全结论

共享 `auth_gate.conf` 本身没有修改。skills 域已关闭当前绕过，不代表其他引用该文件的站点自动安全；其他站点是否受影响仍是独立共享入口安全审计项。仓库反向搜索未发现合法消费者主动设置该客户端头，但这不等于全服务器范围证明。

## 4. 执行与回滚准备

备份创建在：

`/opt/paper2skills/backups/p0-6f-20260814T102808+0800/`

- 目录权限 `0700`；
- `skills.conf` 与校验清单权限 `0600`；
- 备份哈希等于活动基线；
- 激活后再次执行 `sha256sum -c` 通过。

候选通过 `sudo cp` 原位覆盖活动文件，保留 bind mount inode。活动 `nginx -t` 通过后仅发送 reload 信号。自动回滚处理器和回滚脚本已做 shell 语法、精确路径、门禁值、备份哈希与目标哈希校验；由于本次激活一次成功，生产回滚路径没有被实际触发，不能写成完成了一次真实回滚演练。

## 5. 生产后验结果

| 证据 | 最终状态 |
|---|---|
| 宿主机活动配置 SHA-256 | `0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162` |
| 容器活动配置 SHA-256 | 同上 |
| bind mount 同一性 | host/container inode 均为 `479549` |
| 活动 Nginx 语法 | PASS；只有既有 `listen ... http2` 弃用警告 |
| Nginx 生命周期 | StartedAt 不变；healthy；RestartCount `0`；master PID `1` |
| 后端生命周期 | PID `1734095`、`NRestarts=0`、源码/真值/drop-in 哈希均不变 |
| 数据行数 | `4 / 2 / 0 / 0`，与切换前一致 |
| 公网 `/api/capabilities` | HTTP `200`；`current_role=visitor`；`identity_mode=visitor_only` |
| 公网 `/api/chat` | HTTP `503`；`chat_analysis=capability_unavailable` |
| 公网 `/api/agent` | HTTP `503`；`agent_analysis=capability_unavailable` |
| 伪造 `X-Original-URI` | HTTP `400` |
| 正常匿名根路径 | HTTP `302` 到统一登录页 |
| 生产静态构建 | 哈希不变；本门禁未发布静态文件 |

公网冒烟在激活脚本内、独立后验阶段和稳定性阶段共通过三次，三份结构化结果一致；截至 `2026-08-14T02:40:34Z`，reload 后 Nginx error 级日志为 0 行，`p2s-service` error 级日志为 0 行，两个运行单元的重启计数仍为 0。

## 6. 浏览器证据边界

Codex in-app browser 当前没有已登录会话。新建临时标签访问 skills 根路径后进入主域登录页，页面显示账号、密码输入和“公开注册已关闭”。未读取 Cookie、localStorage、浏览历史或账号密码，也未提交登录。

浏览器客户端阻止 API JSON 顶层导航，页面求值沙箱也不暴露 `fetch`，因此浏览器不能追加接口级证据；这不覆盖两次独立公网 HTTP 冒烟。**已登录用户与企业试点角色映射仍未验证。** 临时标签已清理。

## 7. 事实、推断与不确定项

### 事实

- P0-6F 入口单元已经在生产激活；Chat/Agent 不再直连 DeepSeek，公网能力真值可达并失败关闭。
- 共享 nginx 容器未 restart/recreate，后端服务未 restart，数据库和静态目录未改变。
- skills 域已拒绝客户端提供的 `X-Original-URI`。

### 推断

- 在当前路由与后端候选不漂移的条件下，公开 Chat/Agent 不会调用模型或增加用量；该推断同时受 42 项契约测试、配置扫描和公网 503 回执支持。
- 原位复制后 host/container inode 不变，说明现有只读 bind mount 关系未被破坏。

### 不确定项

- 其他站点是否也因共享 `auth_gate.conf` 信任 `X-Original-URI` 而受影响；
- 登录用户和企业试点用户的真实签名角色映射；
- 静态 `/capabilities.html` 和关闭交互后的页面是否已在公网可见；当前仍是旧静态构建；
- 30 天数据清理何时以何种独立审批执行。

## 8. 门禁结论与下一步

**P0-6F 共享入口单元 PASS。** 但 P0-6 总门禁仍是 **NO-GO**，因为生产静态站点仍未发布 P0-6A 候选，`/capabilities.html` 尚不可用，匿名价值页仍被 Portal 登录门禁拦截，登录/企业试点角色没有生产验收。

推荐下一产品门禁为 **P0-6G：静态站点单元受控发布**，只允许：

1. 重新构建并复验静态候选与引用完整性；
2. 对 `/opt/paper2skills/html` 创建可恢复备份；
3. 使用 staging 解包与路径穿越检查后切换静态目录；
4. 不改服务、不改 Nginx、不 reload/restart Docker；
5. 验证 `/capabilities.html`、Chat/Agent 关闭态、定价承诺与旧构建回滚。

另立 **P0-S1：共享 Portal auth 头信任审计**，范围必须明确覆盖所有引用 `auth_gate.conf` 的 server block；不得与 P0-6G 静态发布混合执行。

## 9. 证据索引

- [`INGRESS_ACTIVATION_POSTFLIGHT.json`](../../artifacts/p0-6f-ingress-activation-2026-08-14/INGRESS_ACTIVATION_POSTFLIGHT.json)
- [`INGRESS_PUBLIC_SMOKE_POSTFLIGHT.json`](../../artifacts/p0-6f-ingress-activation-2026-08-14/INGRESS_PUBLIC_SMOKE_POSTFLIGHT.json)
- [`NGINX_TEMP_SYNTAX_RECEIPT.json`](../../artifacts/p0-6f-ingress-activation-2026-08-14/NGINX_TEMP_SYNTAX_RECEIPT.json)
- [`P0-6F-GATE-MANIFEST.json`](../../artifacts/p0-6f-ingress-activation-2026-08-14/P0-6F-GATE-MANIFEST.json)
- [`HARDENED_CANDIDATE_RECEIPT.json`](../../artifacts/p0-6f-ingress-activation-2026-08-14/HARDENED_CANDIDATE_RECEIPT.json)
- [`skills.conf.candidate`](../../artifacts/p0-6f-ingress-activation-2026-08-14/skills.conf.candidate)
- [`p0_6f_public_smoke.py`](../../artifacts/p0-6f-ingress-activation-2026-08-14/p0_6f_public_smoke.py)
- [`activate_ingress.sh`](../../artifacts/p0-6f-ingress-activation-2026-08-14/activate_ingress.sh)
- [`rollback_ingress.sh`](../../artifacts/p0-6f-ingress-activation-2026-08-14/rollback_ingress.sh)
