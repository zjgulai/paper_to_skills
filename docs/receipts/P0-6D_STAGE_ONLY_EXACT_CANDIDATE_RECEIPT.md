# P0-6D 生产隔离 staging 与精确入口候选回执

执行日期：2026-08-13（Asia/Shanghai）  
证据等级：`L4-authorized-live-stage-only`  
门禁结论：**P0-6D stage-only PASS；生产激活继续 NO-GO**

## 1. 授权与执行边界

本门禁只授权：读取新鲜生产基线、基于该基线生成无密钥精确入口候选、上传到独立 staging、在 staging 内验包，以及在共享 Nginx 容器的独立 `/tmp/p0-6d-*` 中执行不 reload 的配置语法测试。

本门禁未授权且未发生：活动文件替换、`p2s-service` restart、Nginx reload/restart、静态活动目录写入、AppleDouble 删除、Compose 变更或其他 Docker 资源操作。

## 2. 对抗性审计发现与修复

首次使用新鲜生产 `skills.conf` 生成精确候选时，门禁发现 P0-6C 转换器会复用现网 `proxy_pass` 的完整 `/api/feishu-callback` URI。若继续使用，该 URI 会让新增的 `/api/capabilities`、`/api/chat`、`/api/agent` 错投到 callback。

上传在此处被暂停。转换器随后改为通过 URL 解析只继承 `scheme://host:port`，并以包含 callback URI 的生产形态夹具补充回归测试。修复后全量服务/入口契约测试为 `40 passed`，最终三个目标路由均精确指向 `http://10.0.0.16:8765`，保留原始请求路径。

## 3. 新鲜生产基线

采集时间：2026-08-13 17:00:05（Asia/Shanghai）。

| 活动对象 | 门禁前 SHA-256 / 状态 |
|---|---|
| `/opt/ai-video/deploy/lighthouse/skills.conf` | `bd91937c8aaf8e814d6f27405d0c5d4753d289e979a7a1664bee0582159c5a62` |
| `/opt/paper2skills/service/app.py` | `5ceda964f1a368ec1fe43d3f3d85ae49f2d16fd9a3295bac82b4ad0940e32900` |
| `/opt/paper2skills/service/feishu_oauth.py` | `4a091650a92d197c715d011ef48dc0fe7a8338b3a18a2ce11520409941688b3d` |
| `/opt/paper2skills/service/capabilities.json` | 不存在 |
| `/opt/paper2skills/html/build-report.json` | `0724df27cd0bc7c29790394f6d4d375befced09d966a500fbaae5bc9e22e56a1` |
| `p2s-service` | active/running，PID `1442451` |
| `ai_video_nginx` | running/healthy，启动时间 `2026-08-11T02:06:49.371229405Z` |

门禁前 `/opt/paper2skills/staging` 尚不存在；磁盘可用空间为 73,050,740 KB。

## 4. 精确候选与 staging

- staging：`/opt/paper2skills/staging/p0-6d-20260813T170003+0800/`
- 精确 `skills.conf` 候选：6,642 bytes，SHA-256 `bb903a67389bf38a157feb45dacba5b3654b24d4f7b8d1b40a7cc1398134ab81`
- 最终 staging manifest：12 个受约束文件，SHA-256 `d727eea4144d9b1d8da07f3dd631167e4766964fd8e83a1f6cb20a4fd1fc67a0`
- 服务器端验证回执 SHA-256：`b269b7932a1dddfc33e90e3442658c86072bab5f66c74d416e6c1c8e407ede35`
- `activation_authorized=false`，`production_active_paths_unchanged=true`

服务器端验证结果：

- 12/12 manifest 文件大小和 SHA-256 一致；
- static/service/operator-tooling 三包分别含 1561/5/6 个成员；
- 三包没有绝对路径、父目录穿越、符号/硬链接或 AppleDouble；
- 服务包 `app.py` 与 `feishu_oauth.py` 编译通过；
- 能力真值 schema 为 `2026-08-13.v2`，`feishu_login=unavailable`；
- 三个目标入口没有 Direct DeepSeek、字面 Bearer/sk 密钥或目标路由 Authorization 注入；
- 既有 `/api/v1/` 的客户端 Authorization 转发未被误删。

## 5. 共享 Nginx 临时语法测试

只在 `ai_video_nginx:/tmp/p0-6d-20260813T170003p0800/` 中复制临时主配置和候选 `skills.conf`，把临时主配置的单一 include 改向临时候选后执行：

```text
nginx: the configuration file ... syntax is ok
nginx: configuration file ... test is successful
```

结果为 PASS。现有配置同时给出 `listen ... http2` 已弃用警告；这是已有兼容性告警，不阻断本次语法结果。测试后临时目录已删除，没有执行 reload。

## 6. 活动路径不变性

活动不变性回执采集时间：2026-08-13 17:08:56（Asia/Shanghai）；所有 staging 写入结束后的最终只读复核时间：17:13:17。

- 四个活动文件的 SHA-256 与门禁前逐项相同；`capabilities.json` 仍不存在。
- `p2s-service` PID 仍为 `1442451`，状态仍为 active/running。
- `ai_video_nginx` 仍为 running/healthy，启动时间未变化。
- 公网 `build-report.json` 返回 HTTP 200，SHA-256 与活动文件相同，仍为 1373 Skills / 25 域 / 15337 有效边。
- staging 之外没有执行写入；生产页面和 API 行为仍保持旧版本。

## 7. 事实、推断与不确定项

### 事实

- 新鲜生产 baseline 已获取，精确候选已生成并通过真实共享 Nginx 环境的临时 `nginx -t`。
- 离线包、能力真值和目标路由契约已在生产主机的隔离 staging 中通过校验。
- 本门禁没有激活任何候选，活动路径和运行进程保持不变。

### 推断

- 该候选具备进入“服务单元激活”独立门禁的技术前置条件。
- 语法通过证明配置可被当前 Nginx 解析，不证明 reload 后的公网路由、角色权限或回滚窗口一定通过。

### 未确定

- 服务候选安装和 restart 后，宿主机本地 `/api/capabilities`、失败关闭接口与日志是否全部通过。
- 入口候选原子替换和 reload 后，公网三条路由是否按能力真值返回且不再直连模型提供方。
- 静态候选上线后，访客、登录用户、企业试点用户的页面与后端权限是否逐项一致。
- 飞书/模型供应商历史凭据是否已在管理面完成吊销；本门禁不提供该证据。
- `paper2skills-services/requirements.txt` 当前没有版本约束；收尾测试证明最新 FastAPI/Starlette 已出现 `httpx2` 依赖漂移。现有 40 项契约在 Python 3.12、FastAPI 0.115.14、httpx 0.28.1 下通过，但依赖锁定需在服务激活前单独补齐或明确沿用现网环境，不能在 P0-6E 中无审计升级依赖。

## 8. 下一独立门禁建议

建议 **P0-6E：服务单元受控激活**，范围仅限 `/opt/paper2skills/service/` 与必要的 systemd drop-in：

1. 再次核对当前服务文件哈希、PID、磁盘和 staging manifest；
2. 生成可回滚的精确时间戳备份；
3. 只安装 service 包与能力真值，固定 `P2S_IDENTITY_MODE=visitor_only`；
4. 编译后单次 restart `p2s-service`，验证宿主机本地能力真值、Chat/Agent 503、飞书登录/未验签事件失败关闭和日志；
5. 任一验收失败立即只回滚服务单元。

P0-6E 不包含 `skills.conf` 替换、Nginx reload 或静态目录发布；它们必须继续拆成后续独立门禁。

## 9. 证据索引

- [`P0-6D-STAGE-MANIFEST.json`](../../artifacts/p0-6d-stage-only-2026-08-13/P0-6D-STAGE-MANIFEST.json)
- [`ACTIVE_PATH_UNCHANGED.json`](../../artifacts/p0-6d-stage-only-2026-08-13/ACTIVE_PATH_UNCHANGED.json)
- [`NGINX_SYNTAX_TEST.json`](../../artifacts/p0-6d-stage-only-2026-08-13/NGINX_SYNTAX_TEST.json)
- [`skills.conf.candidate`](../../artifacts/p0-6d-stage-only-2026-08-13/exact-ingress/skills.conf.candidate)
- [`EXACT_CANDIDATE_RECEIPT.json`](../../artifacts/p0-6d-stage-only-2026-08-13/exact-ingress/EXACT_CANDIDATE_RECEIPT.json)
- [`SKILLS_CONF_REDACTED_DIFF.patch`](../../artifacts/p0-6d-stage-only-2026-08-13/exact-ingress/SKILLS_CONF_REDACTED_DIFF.patch)
- [`PACKAGE_RECEIPT.md`](../../artifacts/p0-6c-local-release-candidate-2026-08-13/PACKAGE_RECEIPT.md)
