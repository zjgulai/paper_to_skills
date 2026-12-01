# P0-6B 生产只读部署前核验回执

执行日期：2026-08-13（Asia/Shanghai）  
证据等级：`L3-production-read-only`  
门禁结论：**NO-GO / BLOCKED，不允许进入生产部署**

## 1. 授权与执行边界

用户明确同意执行 P0-6A 回执建议的下一独立门禁。本批只授权生产只读核验：SSH 身份、宿主机服务、Docker 隔离边界、Nginx 路由、生产文件指纹、公开响应与 dry-run 差异。

本批没有上传、写入、删除、备份、解压、重启、reload、Docker exec 或外部业务 POST。使用 paper2skills 专属 Ed25519 身份和严格主机指纹校验；未使用共享 RSA。

结束时再次核对生产构建、服务源码和 `skills.conf` 哈希，以及 systemd PID、容器启动时间；均与开始观察值一致，形成未变更自证。

## 2. L3 已证实事实

### 拓扑与健康

- 目标确认为 `ubuntu@VM-0-16-ubuntu`。
- `ai_video_nginx` 属于共享 `lighthouse` Compose，running / healthy；paper2skills 只有两个只读 bind mount。
- `p2s-service.service` active / running，监听宿主机 `0.0.0.0:8765`。
- 静态目录 77 MiB，磁盘剩余 70 GiB；容量不是当前阻断项。
- 共享入口还承载多个其他站点，任何 restart/recreate 都越界。

### 生产尚未部署 P0-6A

- 生产构建仍是 `2026-08-09T08:59:50`；公开与宿主机 `build-report.json` 哈希一致。
- 生产缺少 `capabilities.html`、静态能力 JSON、服务端能力 JSON。
- 公网 `/api/capabilities` 返回 404。
- 生产关键静态页与 P0-6A 候选哈希全部不同。

### 生产风险仍实际存在

- `/api/chat` 和 `/api/agent` 仍由 Nginx 直接代理 DeepSeek，绕过 P0-6A 服务端 503。
- callback/event 路由位于 Portal API 旁路范围，旧服务仍可创建外部消息或模型后台任务。
- Skill/飞书数据 API 仍只验证 Key 的前缀和长度；任意符合形状的 Key 会通过。
- MAS 路由仍存在且未接能力真值；本批未发送可能触发工作流的请求。
- 1530 个生产 HTML 文件携带 `/api/feishu-callback`，Agent/Chat 仍携带旧运行逻辑与演示数据。

### 角色权限未接通

- 生产页面由共享 Portal 认证保护。
- P0-6A 服务使用自己的 `p2s_auth`/飞书 OAuth tier 解析三角色，Portal 没有向该服务映射身份或 tier。
- 生产 `FEISHU_APP_ID`、`FEISHU_APP_SECRET` 与持久 `JWT_SECRET` 均未配置。
- 因此即使部署当前 `/api/capabilities`，Portal 登录用户仍会被服务解析为 visitor；“飞书登录用户 / 企业试点用户”不能声明为生产可用角色。

## 3. 为什么是 NO-GO

仅替换静态目录会隐藏按钮，但无法关闭 Nginx 直连模型和旧服务接口。仅替换服务也无法关闭由 Nginx 直接代理的 Chat/Agent。当前没有经过评审的 `skills.conf` 候选，也没有 Portal→paper2skills 角色映射契约。

所以当前最高支持的结论是：

- 本地 P0-6A 候选为 L2 自动测试/本地浏览器证据；
- 当前生产观测为 L3，证实生产仍是旧版本；
- 没有 L4 部署证据，不得表述为已上线、生产安全、角色已对齐或可交付。

## 4. 差异与部署风险

Checksum dry-run 结果：1543 个文件内容变化、5 个新增；远端 1565 个独有文件全部是 `._*` AppleDouble 元数据。若后续使用 `--delete`，会发生 1565 项删除，必须在 live gate 中明确授权，不能把 dry-run 当成清理授权。

必须拆为三个发布单元：

1. 宿主机服务：`app.py`、`feishu_oauth.py`、`capabilities.json`。
2. 共享入口：只改 `skills.conf`，让 Chat/Agent 进入本地失败关闭处理器并增加 capabilities 路由。
3. 静态站：在后端与入口关闭后再同步。

推荐顺序与回滚详见 [`DEPLOYMENT_DELTA_AND_ROLLBACK_PLAN.md`](../../artifacts/p0-6b-production-readonly-2026-08-13/DEPLOYMENT_DELTA_AND_ROLLBACK_PLAN.md)。

## 5. 事实、推断与不确定项

### 事实

- 生产服务、静态页与 Nginx 路由均未包含完整 P0-6A 变更。
- 专属 SSH 身份、共享容器挂载、systemd 服务、公开构建文件和生产源码均已于本批重新只读核验。
- 当前依赖版本与候选代码的基础语法要求兼容；这不是部署成功证明。

### 推断

- 最近 Nginx worker 启动时间晚于主配置 mtime，说明发生过 reload 的可能性高；但本批没有读取 reload 日志，因此不升级为确定事实。
- 现有 Portal 可作为统一身份源，但在没有签名头、tier 映射和服务端验证契约前，不能直接等同于 P0-6A 三角色模型。

### 未确定

- 登录后的 Portal 账号实际 tier、角色来源和企业试点授予流程。
- callback/event 的正式飞书验签与租户绑定方案。
- 共享 Nginx 变更窗口、现场复核人和允许的回滚时限。
- 是否授权删除 1565 个 AppleDouble 元数据文件。

## 6. 下一独立门禁建议

建议下一门禁为 **P0-6C：本地部署包与共享入口关闭候选**，仍不操作生产：

1. 明确选择“接入 Portal 身份”或“所有生产用户暂按 visitor 失败关闭”。
2. 将飞书登录入口纳入能力真值；生产未配置时隐藏/禁用。
3. 生成只修改 `skills.conf` 的最小候选，禁止 Chat/Agent 直连 DeepSeek，并增加 `/api/capabilities`。
4. 增加 Nginx 路由静态契约测试和 Portal/角色负向测试。
5. 生成 static/service/nginx 三包、签名清单、备份命名与逐单元回滚脚本。

P0-6C 通过后，才可另行申请包含 `p2s-service` restart、共享 Nginx reload、静态写入与可选 AppleDouble 清理的 L4 生产门禁。

## 7. 证据索引

- [`PRODUCTION_FACTS.md`](../../artifacts/p0-6b-production-readonly-2026-08-13/PRODUCTION_FACTS.md)
- [`ROUTE_RISK_MATRIX.md`](../../artifacts/p0-6b-production-readonly-2026-08-13/ROUTE_RISK_MATRIX.md)
- [`HASH_COMPARISON.md`](../../artifacts/p0-6b-production-readonly-2026-08-13/HASH_COMPARISON.md)
- [`READONLY_BOUNDARY.md`](../../artifacts/p0-6b-production-readonly-2026-08-13/READONLY_BOUNDARY.md)
