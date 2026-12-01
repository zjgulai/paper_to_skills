# P0-6I-B6 三单元回滚、显式撤权与 24 小时观察启动回执

日期：2026-08-14  
当前结论：**三单元回滚与 revoke/reactivate 已完成；B6 总门禁仍 IN PROGRESS**  
证据等级：L2 本地契约 + L4 授权生产演练与观察启动

## 1. 授权与边界

本门禁仅执行 B5 明确建议的四类工作：

- Skills、p2s-service、Portal 三个独立单元逐一真实 rollback → 验收 → reactivate；
- 唯一 `feishu_user` grant 显式 revoke 后验证 visitor 降级，再以新 grant version 恢复；
- 启动覆盖 grant 生命周期终点的 30 分钟周期观察；
- 为用户本人完成真实密码登录 UAT 准备可见浏览器页面。

本门禁没有创建第二账号、授予 `enterprise_pilot`、重置或读取密码、打开 Agent/Chat/MAS、承诺 SLA，或变更其他 Docker 服务。

## 2. 三单元演练结果

| 单元 | 回滚态 | 复活态 | 数据与旁路影响 |
|---|---|---|---|
| Skills | 活动配置恢复 `d624fe73…877d`；有效 Session 在公网能力 API 降级 visitor；四个旧消费者均 200 | host/container 均恢复 `30bdc564…4492`；canary 恢复 `feishu_user` | Nginx healthy；无容器重建；reports.db 不变 |
| p2s-service | 精确恢复 B5 前 8 个文件、drop-in 与同 SHA 数据库；公网 canary 为 visitor；四消费者均 200 | app 恢复 `226e241f…57e`；`portal_assertion_v2` 生效；canary 为 `feishu_user` | `reports.db` SHA、integrity 和四表行数均不变；无 Docker ID 变化 |
| Portal | B6 精确回滚镜像中的 `/app/app.py` 为 `d5ba39a9…49f2c`；容器内健康通过；公网 canary 为 visitor；四消费者均 200 | image `9bf798e8…c28a`、source `86313d5e…5d04`、healthy、restart=0；canary 为 `feishu_user` | 精确对账只允许且只发生 `lute_portal_auth` ID 变化；78→78，无新增/缺失容器 |

最终生产快照见 [`STATE_AFTER_ROLE_REACTIVATE.json`](../../artifacts/p0-6i-b6-production-observation-2026-08-14/remote-receipts/STATE_AFTER_ROLE_REACTIVATE.json)。

## 3. 对抗性发现与修复

### 3.1 B5 Portal 备份并不等于真实运行态

B5 备份保存的旧 image ID 为 `dc2d9161…53c65`，但该镜像原生 `/app/app.py` SHA 实测为 `59cab2a7…a2d5`；B5 前活动容器的运行源码却是 `d5ba39a9…49f2c`。这证明旧容器 writable layer 中存在未进入 image archive 的应用文件变更。

因此，第一次只恢复旧 image 的 Portal 演练不能算“精确恢复”。B6 使用早前从生产容器只读复制并 SHA 绑定的 `portal_app.baseline.py`，在旧基础镜像上构建专用 exact-rollback image；最终回滚 action 明确记录 `writable_layer_baseline_restored=true`。证据见 [`PORTAL_EXACT_ROLLBACK_ACTION.json`](../../artifacts/p0-6i-b6-production-observation-2026-08-14/remote-receipts/PORTAL_EXACT_ROLLBACK_ACTION.json)。

### 3.2 即时探针可能制造相反结论

Skills reload 后旧/新 Nginx worker 短时并存，立即取样曾分别得到不同角色。验收器已改为有界收敛轮询，并记录 `stabilization_attempts`；不再用单个瞬时样本代替稳定态。

### 3.3 权限、健康与人工常量问题

- B5 回滚脚本需 root 穿越 0700 备份目录；没有放宽 custody 权限，改为整段以 root 执行。
- Portal endpoint 已响应时 Docker health 仍可能是 `starting`；B6 复活脚本同时等待 endpoint 与 Docker health 收敛。
- p2s 回滚矩阵实际通过后，一处手抄旧 app SHA 错误触发自动复活；最终使用 B5 状态回执中的完整 SHA 重新对账，没有把假失败当成产品失败。

## 4. 显式 revoke 与恢复

- revoke 后：唯一 grant `active=false`；同一有效 Portal Session 在公网能力 API 变为 visitor；四个旧消费者仍为 200。
- reactivate 后：grant version 从 1 增为 **2**，两份角色目录逐字节一致；角色恢复 `feishu_user`。
- 到期时间保持 **2026-08-15 18:37:19 +08:00**；没有延长授权。
- `enterprise_pilot` grant 仍为 0；账号/subject 未写入回执。

动作回执见 [`ROLE_REVOKE_ACTION.json`](../../artifacts/p0-6i-b6-production-observation-2026-08-14/remote-receipts/ROLE_REVOKE_ACTION.json) 与 [`ROLE_REACTIVATE_ACTION.json`](../../artifacts/p0-6i-b6-production-observation-2026-08-14/remote-receipts/ROLE_REACTIVATE_ACTION.json)。

## 5. 数据与 Docker 对账

`reports.db` 演练前后均为 `ee30d515…b466`、integrity=ok；行数保持：`agent_reports=4`、`diagnosis_runs=0`、`session_usage=2`、`users=0`，未读取行内容。

生产容器总数为 78→78；以 Portal 精确演练前后逐名 ID 对比，只有目标容器 `lute_portal_auth` 变化，新增容器名 0、缺失容器名 0。Skills 和 p2s 演练没有重建 Docker 容器。

## 6. 24 小时观察状态

首个周期样本在 2026-08-14 19:19 +08:00 通过：

- 匿名 visitor；canary `feishu_user`；replay 首次 `feishu_user`、第二次 visitor；
- Portal、Nginx healthy，restart=0；p2s active，NRestarts=0；
- 三单元与 `reports.db` 哈希精确；replay DB integrity=ok；
- 从 grant 开始至样本时点，p2s access journal 聚合为 0 个 4xx、0 个 5xx。

当前任务已创建自动观察 `p0-6i-b6-24`，每 30 分钟仅执行脱敏只读样本，到自然到期后验证 visitor 降级并停止。由于本门禁包含受控回滚和显式 revoke 窗口，最终只能称为“24 小时生命周期观察”，不能称为无中断可用性或 SLA 证明。

## 7. 真实密码登录 UAT

2026-08-14 19:26 +08:00，用户本人在正式登录页输入现有账号与密码并点击登录；Codex 没有读取、填充或记录账号、密码、Cookie 或浏览器存储。

- 15 分钟脱敏 Nginx 聚合记录到恰好 1 次 `POST /portal/session → 200`，401 为 0；未读取请求体或请求头；
- 浏览器从登录页跳转到 `https://skills.lute-tlz-dddd.top/settings.html`；
- 页面主状态显示“当前角色：飞书登录用户”；5 个企业试点配置按钮全部 disabled；
- `enterprise_pilot` 没有授予。

功能链路结论为 **PASS**，但发现 P1 展示一致性缺陷：共享顶栏仍显示“Portal 访客模式”，与页面主角色状态矛盾。该问题不改变后端授权结论，但会误导用户；本门禁只记录问题，没有越权部署新前端修复。结构化证据见 [`REAL_PASSWORD_LOGIN_UAT.json`](../../artifacts/p0-6i-b6-production-observation-2026-08-14/REAL_PASSWORD_LOGIN_UAT.json)。

## 8. 当前尚未完成

1. **24 小时时间条件**：尚未到 2026-08-15 18:37:19 +08:00，不能提前宣称观察完成。
2. **自然到期证据**：显式 revoke 已通过，但自然时钟到期后的 assertion 停发与 visitor 降级仍待自动观察捕获。

因此，当前只可结论为：**三单元回滚与显式撤权分项 PASS；P0-6I-B6 总门禁仍 IN PROGRESS；全量开放、企业试点与商业 SLA 仍 NO-GO。**
