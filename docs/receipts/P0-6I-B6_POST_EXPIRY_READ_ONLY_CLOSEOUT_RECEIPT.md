# P0-6I-B6 到期后生产只读收口回执

日期：2026-08-15  
门禁结论：**PASS_LIFECYCLE_OBSERVATION_GA_NO_GO**  
本次新增证据等级：**L3-production-read-only**  
全量开放：**NO-GO**

## 1. 授权与执行边界

用户明确授权的唯一范围是：使用已配置、仓库外的 SSH 身份，对 P0-6I-B6 做到期后生产只读检查并采集脱敏 L3 回执。

本次没有显式执行：

- 写远端文件或追加自动观察 ledger；
- 重启服务、部署、reload 或重建容器；
- 修改 role/grant、延长到期时间或授予 `enterprise_pilot`；
- 输出账号、subject、Cookie、identity assertion、密钥路径或秘密内容；
- 消费 identity assertion 或写 replay DB；
- 读取 `reports.db` / replay DB 行内容。

生产 GET 会正常进入 access journal；最后一条 pre-expiry 样本记录的 p2s 200 计数为 297，本次观察时为 299。该增长不排他归因给本次探针，也不作为“零远端字节变化”声明。可确认未变化的是 B6 观察 ledger、`reports.db`、replay DB、角色目录和目标配置/源码。

SSH 使用 `BatchMode=yes`、严格 host-key 校验与 `IdentitiesOnly=yes`。专用身份文件权限为 `0600`，其路径和内容未写入回执。

## 2. 既有生命周期观察

远端既有 `CANARY_OBSERVATIONS.jsonl` 包含 **48 条**脱敏样本，全部为 `pre_expiry` 且全部 PASS：

- 首样本比 grant 启动晚 2,506 秒；末样本距到期 1,025 秒；
- 首末跨度 82,869 秒；
- 相邻样本中位间隔 1,800 秒，最大间隔 1,858 秒；超过 2,100 秒的间隔为 0；
- 旧 ledger 在本次探针前后均为 86,775 bytes、48 条记录；
- 前后 SHA-256 均为 `345aae3abd561e12dd6e6c7e25bd25a2d98b43253d6087caff22729620f05fbc`。

这支持“按约 30 分钟节奏完成 grant 有效期内生命周期观察”，不支持无中断可用性或 SLA。

## 3. 新鲜 post-expiry L3 观察

观察时间：`2026-08-15T23:12:44.066187+08:00`  
配置到期：`2026-08-15T18:37:19+08:00`

| 检查 | 结果 |
|---|---|
| 时钟已越过 `expires_at` | PASS |
| 匿名 `/api/capabilities` | `200 / visitor / authenticated=false` |
| 有效 canary Session 到期后 | `200 / visitor / authenticated=false` |
| Portal identity endpoint | `204`，没有签发 assertion |
| assertion 消费/replay 请求 | 未执行 |
| Portal / Nginx / p2s | healthy / healthy / active |
| 三单元 restart count | 0 / 0 / 0 |
| p2s 从 grant 开始的 5xx | 0 |
| `enterprise_pilot` grant | 0 |
| Portal / p2s / skills 哈希 | 与 B6 预期值精确一致 |
| `reports.db` | 探针前后 SHA 一致，仍为 `ee30d515…b466` |
| replay DB | integrity=ok，探针前后均 2 行，未读行内容 |
| role directories | 两份 SHA 相同 |

14 项机器检查全部为 true，探针退出码为 0。远端既有 helper 仅在内存使用 server-side Session 材料生成 canary Cookie；账号、Cookie、secret 与 assertion 值均未进入终端输出或回执。

结构化回执：[`POST_EXPIRY_L3_READ_ONLY_RECEIPT.json`](../../artifacts/p0-6i-b6-production-observation-2026-08-14/POST_EXPIRY_L3_READ_ONLY_RECEIPT.json)，SHA-256 `f6d448cd91d75d5239369af9f5bafeda042859d8142cbcded5fe80479643d3f4`。

## 4. 关键解释

角色目录中的 `active` flag 仍为 true，但其 `expires_at` 已过；生产运行时正确按到期规则把有效 canary Session 降级为 visitor，并停止签发 identity assertion。因此本次证明的是**运行时自然到期控制生效**，不是显式 revoke 或角色目录写入。

既有显式 revoke/reactivate、三单元 rollback/reactivate 和真实密码 UAT 仍由早前 L4 回执支持；本次没有重新执行这些动作。

## 5. Gate 决策

### 已支持的结论

- B6 的 24 小时 grant 生命周期观察已完成：48 条有效期内 PASS 样本，加一条新鲜 post-expiry L3 收口观察。
- 自然到期后的 canary visitor 降级已确认。
- 自然到期后 Portal assertion 停发已确认。
- 本次探针没有产生可检测的 `reports.db`、replay DB 或观察 ledger 漂移；普通 GET 访问日志按生产机制记录。
- P0-6I-B6 可标记为 `PASS_LIFECYCLE_OBSERVATION_GA_NO_GO`。

### 不支持的结论

- 不证明 24 小时无中断可用性或商业 SLA。
- 不授权全量开放、第二账号或 `enterprise_pilot`。
- 不证明网站、Agent、Chat、MAS 或商业套餐已经生产可用。
- 不把 L3 只读观察升级为 L4 live action。

## 6. 事实、推断与未知项

### 事实

- 48 条 pre-expiry 样本全 PASS；新鲜 post-expiry 探针 14/14 PASS。
- 到期 canary 为 visitor，authenticated=false，identity assertion 不存在。
- 目标服务健康、重启数为 0，关键哈希与数据库检查未漂移。

### 推断

- 当前运行时的 expiry 检查在所测单账号、单时点和既有配置下按设计工作。

### 未知项

- 更长周期、更多账号、密钥轮换、异常时钟和高并发下的行为未由本次证明。
- 一般可用性、企业试点和 SLA 仍需独立产品、容量、安全与商业门禁。

## 7. 最终边界

B6 收口是生产生命周期证据的完成，不是部署许可。没有业务、配置、数据库、角色或回执写入；普通访问日志不属于“零状态变化”声明。`general_availability` 保持 `NO-GO`。
