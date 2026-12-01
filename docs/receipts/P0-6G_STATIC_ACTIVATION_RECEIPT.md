# P0-6G 静态站点单元受控发布回执

日期：2026-08-14  
目标：腾讯云 CVM 上海 `101.34.52.232` / `https://skills.lute-tlz-dddd.top/`  
证据等级：L4 production static-only  
本单元结论：**PASS**  
P0-6 总门禁：**NO-GO**

## 1. 授权与边界

本门禁只授权：重建静态候选、为 `/opt/paper2skills/html` 建立精确备份、在隔离 staging 安全解包与复验、删除 dry-run 已证明过时的文件、切换静态目录，以及失败时恢复该备份。

明确未授权且未发生：`p2s-service` 源码/unit/env/restart，任何 Nginx 配置修改或 reload/restart，Docker lifecycle/compose/image/network/volume 操作，数据库/报告/用量/身份/保留策略写入，以及密钥读取或输出。

## 2. 候选与质量门禁

首次构建发现 14 条 `dup_ps`，因此没有进入上传。生成器真值源补齐 14 个唯一 `problem_solved` 覆盖后重新构建，最终：

| 验证项 | 结果 |
|---|---|
| 构建 | 1373 Skills / 25 域 / 15337 有效边 |
| 服务契约 | `42 passed`；仅 Starlette TestClient 已知 httpx 弃用警告 |
| 静态引用 | 1537 个 HTML、86668 条引用、0 缺失 |
| 候选契约 | 1561 文件；0 AppleDouble；0 symlink；26 个 Agent 全部只读；Chat/Agent 无发送链 |
| 商业承诺反扫 | 无自助付款、自动开通、固定套餐、无限配额或 SLA 承诺 |
| 内容遗留 | 20 个历史 workflow 仍缺 measurement step，保留为 P0-7 内容治理债务 |

候选压缩包 SHA-256 为 `cc668c00436fb6bdf171570109b34d522a25402ccc88ba97e13365666b28a349`，安全成员、清单哈希与两次可重复打包均通过。远端 rsync dry-run 仅删除 1565 个 AppleDouble，非 AppleDouble 删除为 0；新增 `README.md`、`capabilities.html`、`privacy.html`、`assets/capabilities.json`、`assets/capability-gate.js`。

## 3. 备份与对抗性执行

精确备份位于 `/opt/paper2skills/backups/p0-6g-20260814T105059+0800/`：目录 `0700`、归档 `0600`，归档 SHA-256 为 `3939e9a39d97472834587debf0bdf64a538cc8de15b8caa3d40ca0ee74f30547`。安全成员检查、解压树哈希与激活后 `sha256sum -c` 均通过。

第一次激活在公网 smoke 阶段收到 `/build-report.json=403`，脚本立即自动回滚，活动树恢复到基线 `41629057e44ed0f9df54d57a0be34d25a836a93f26ad23c63a4d5f728c7d5373`。只读定位确认：staging 父目录按安全要求是 `0700`，但候选根目录也继承为 `0700`；`rsync -a source/ destination/` 又把该权限传播给活动根目录，使 Nginx worker 无法穿越。

发布工具修正为：同步前只把候选根目录规范为 `0755`，并在同步后断言活动根仍为 `0755`。候选内容哈希不变，修正版工具重新写入门禁清单并复验。第二次激活通过。

## 4. 生产后验

| 证据 | 最终状态 |
|---|---|
| 活动树 | `fb63b854f5776e38b3343826cbb4581e9707ddf01feb21356d9d738112d4b208`；1561 文件；71387480 bytes |
| 目录权限 | `/opt/paper2skills/html` 为 `0755 ubuntu:ubuntu` |
| 垃圾/链接 | AppleDouble `0`；symlink `0` |
| build | `4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823`；1373 / 25 / 15337 |
| host/container | `build-report.json`、`capabilities.html`、能力真值关键资产哈希一致 |
| `p2s-service` | active/running；PID `1734095`；`NRestarts=0`；源码/真值/drop-in 哈希未变 |
| Nginx | `ai_video_nginx` healthy；StartedAt 不变；RestartCount `0`；未 reload/restart |
| `skills.conf` | `0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162`，未变 |
| SQLite | integrity `ok`；行数 `agent_reports=4`、`session_usage=2`、`diagnosis_runs=0`、`users=0` |
| 成功后日志 | service warning-or-higher `0`；Nginx error-like `0` |

## 5. 公网与浏览器验证

独立公网 smoke 证明：

- 四个关键静态资产均为 HTTP 200 且哈希等于候选；
- `/api/capabilities=200`，`current_role=visitor`，`identity_mode=visitor_only`；
- `/api/chat=503`、`/api/agent=503`；
- 客户端伪造 `X-Original-URI` 返回 400；
- 匿名根路径与 `/capabilities.html` 仍返回 302 到共享 Portal 登录页。

本地候选的能力矩阵、Chat、Agent、定价、设置五页完成语义验收，并对能力矩阵做桌面视觉复核。公网浏览器访问 `/capabilities.html` 实际落到共享 Portal 登录页；未读取 Cookie/localStorage/账号密码，也未提交登录。

## 6. 事实、推断与不确定项

### 事实

- P0-6G 静态单元已经在生产激活，能力真值页与关闭态资源已进入活动挂载。
- Chat/Agent 公开 API 继续失败关闭；服务、入口、Docker 与数据库均未漂移。
- 自动回滚在第一次权限异常中实际触发并精确恢复，随后修正版成功激活。

### 推断

- 在当前静态哈希、入口配置和后端服务不漂移的前提下，用户不会从 Chat/Agent 页面触发在线模型调用；该推断由页面扫描、42 项契约测试和公网 503 共同支持。
- 公开关键资产 200 且 host/container 哈希一致，说明只读 bind mount 已加载新候选。

### 不确定项

- 已登录用户与企业试点用户的签名身份/tier 映射尚未做生产验收；
- 是否应把知识与诊断价值页恢复为匿名可见仍是产品与 Portal 策略决策；
- 企业试点 Bearer Key、字段白名单、书面数据范围和真实交付尚未验收；
- 20 个历史 workflow 的 measurement step 仍缺失；
- 共享 `auth_gate.conf` 的其他站点消费者仍待 P0-S1 独立安全审计。

## 7. 门禁结论与下一步

**P0-6G 静态站点单元 PASS。** P0-6 总门禁仍为 **NO-GO**：匿名价值页仍被 Portal 拦截，且普通登录与企业试点角色没有生产证据。

推荐下一独立门禁为 **P0-6H：Portal 可见性与角色映射验收**。先只读确认共享 Portal 向 paper2skills 提供的可信身份字段、签名边界和 tier 映射，再用明确授权的访客/普通登录/企业试点测试身份逐项验证页面与 API；若需要改变匿名公开策略或共享 Portal 配置，必须另立写入授权，不能在验收门禁中顺带修改。

另行保留 **P0-S1：共享 Portal auth 头信任审计**，不得与 P0-6H 混合执行。

## 8. 证据索引

- [`STATIC_ACTIVATION_POSTFLIGHT_FINAL.json`](../../artifacts/p0-6g-static-activation-2026-08-14/STATIC_ACTIVATION_POSTFLIGHT_FINAL.json)
- [`STATIC_PUBLIC_SMOKE_POSTFLIGHT.json`](../../artifacts/p0-6g-static-activation-2026-08-14/STATIC_PUBLIC_SMOKE_POSTFLIGHT.json)
- [`BROWSER_QA.md`](../../artifacts/p0-6g-static-activation-2026-08-14/BROWSER_QA.md)
- [`STATIC_CANDIDATE_CONTRACT.json`](../../artifacts/p0-6g-static-activation-2026-08-14/STATIC_CANDIDATE_CONTRACT.json)
- [`STATIC_INTERNAL_LINKS.json`](../../artifacts/p0-6g-static-activation-2026-08-14/STATIC_INTERNAL_LINKS.json)
- [`STATIC_PACKAGE_VERIFICATION.json`](../../artifacts/p0-6g-static-activation-2026-08-14/STATIC_PACKAGE_VERIFICATION.json)
- [`P0-6G-GATE-MANIFEST.json`](../../artifacts/p0-6g-static-activation-2026-08-14/P0-6G-GATE-MANIFEST.json)
- [`activate_static.sh`](../../artifacts/p0-6g-static-activation-2026-08-14/activate_static.sh)
- [`rollback_static.sh`](../../artifacts/p0-6g-static-activation-2026-08-14/rollback_static.sh)
