# P0-6I-B5 正式身份托管、三单元备份与单账号生产金丝雀回执

日期：2026-08-14  
门禁结论：**B5 单账号生产金丝雀 PASS；全量角色开放仍 NO-GO**  
证据等级：L2 本地契约 + L4 授权生产激活

## 1. 授权、目标与停止边界

本门禁在用户明确授权后执行，只覆盖：

- 为 Portal → Nginx → p2s 身份桥创建正式密钥、subject key、角色目录与防重放运行目录；
- 将唯一现有 Portal 账号按最小权限授予 `feishu_user` 24 小时 canary；
- 实体化 Portal、p2s、skills 三个独立回滚单元；
- 依次激活 Portal 镜像、p2s 身份模式和 skills 单文件入口；
- 验证匿名、单账号、伪造输入、重放和四个旧 Portal 消费者。

本门禁没有：

- 重置、读取或记录账号密码；
- 输出或下载账号标识、Cookie、assertion、私钥、subject secret 或 Session secret；
- 创建或授予 `enterprise_pilot`；
- 打开 Chat、Agent、MAS 或其他无后端承诺；
- 启用报告/诊断保留删除；
- 执行真实回滚演练或扩展到第二个账号。

## 2. 切换前事实基线

| 单元 | 基线 |
|---|---|
| Portal 源码 | `d5ba39a9…49f2c` |
| Portal 镜像 | `sha256:dc2d9161…53c65` |
| p2s app | `1663c6f9…915d` |
| skills.conf | `d624fe73…877d` |
| reports.db | `ee30d515…b466`，integrity=ok，4 个表 |
| 身份模式 | `visitor_only` |
| Portal 账号库存 | 1 个唯一规范化账号；标识未进入回执 |

完整脱敏状态见 [`STATE_BEFORE.json`](../../artifacts/p0-6i-b5-production-canary-2026-08-14/remote-receipts/STATE_BEFORE.json)。

## 3. 三个独立回滚单元

服务器路径：`/opt/paper2skills/backups/p0-6i-b5-20260814T102750Z/`

| 单元 | 已实体化内容 | 独立恢复边界 |
|---|---|---|
| Portal | 原 Compose、原 image ID、61 MB 总备份中的旧镜像归档 | 只重建 `portal_auth` |
| p2s | 8 个文件的 present/absent 状态、原 drop-in、新 B5 drop-in absent marker、`reports.db` | 只 stop/start `p2s-service` |
| skills | 原 `skills.conf` 逐字节副本 | 只 `nginx -t` + reload |

三份 `SHA256SUMS` 已在激活后再次通过，旧 Portal image 仍可 inspect。回滚脚本错误 gate 均以 64 失败关闭，语法检查通过。**没有执行 live rollback drill**，因此这里只证明“备份与脚本可校验”，不声称已证明真实回滚耗时或恢复成功率。

备份清单：[`backup-manifest.json`](../../artifacts/p0-6i-b5-production-canary-2026-08-14/remote-receipts/backup-manifest.json)。

## 4. 正式 key / role custody

| 材料 | 托管边界 |
|---|---|
| Portal Session secret、Ed25519 private key、subject key、角色目录 | `/opt/paper2skills/identity/portal`，root:root 0700，文件 0600，只读挂载进 Portal |
| p2s public key、角色目录、replay runtime | `/opt/paper2skills/identity/p2s`，ubuntu:ubuntu 0700，文件 0600，runtime 0700 |
| 公共父目录 | root:root 0711；只允许穿越到各自 custody 子目录，不允许列目录 |

角色目录只保存 `psn_...` 假名，不保存原始账号标识；Portal 与 p2s 角色目录 SHA 完全一致。授权事实：

- 账号数：1；角色：`feishu_user`；grant version：1；`enterprise_pilot` grant：0；
- canary 到期：**2026-08-15 18:37:19 +08:00**；
- Ed25519 signing key 到期：2026-09-13 18:37:19 +08:00；
- subject key 到期：2026-11-12 18:37:19 +08:00；
- 旧 Session secret 从 Portal 容器环境移除，改由 0600 文件读取；既有 Session 契约保持。

临时生成目录已在验收后精确删除；正式托管文件保留。脱敏材料回执：[`identity-material.json`](../../artifacts/p0-6i-b5-production-canary-2026-08-14/remote-receipts/identity-material.json)。

## 5. 三单元激活结果

### Portal

- 从 B4 精确 context 离线重建，活动镜像 `sha256:9bf798e8…c28a`；
- 活动 `/app/app.py` SHA `86313d5e…5d04`，label=`p0-6i-b5-authorized-canary`；
- 健康、running、restart=0；identity 与 htpasswd 均为只读挂载；
- 第一次活动探针错误检查未发布的宿主机 8787，产生假阴性；容器实际一直 healthy。修正为容器内 loopback 后通过。

### p2s-service

- 第一次前置检查在 stop 之前阻断：identity 父目录 0700 令 ubuntu 无法穿越；服务 PID 与活动文件未变化；
- 父目录修正为 0711 no-listing，两个 custody 子目录继续 0700、文件继续 0600；
- p2s app SHA `226e241f…57e`，`portal_assertion_v2` 生效且只出现一次；
- `P2S_RETENTION_MUTATION_ENABLED=0` 保持；匿名直连仍为 visitor。

### skills / Nginx

- 初次使用 `install` 替换单文件 bind mount inode，造成宿主机已是候选、容器仍读旧 SHA；reload 假通过被 host/container 双 SHA 检查发现；
- 按项目既定运维约束，只对 Compose `nginx` 服务执行 `--no-deps --force-recreate` 重新挂载；镜像 ID 保持 `sha256:812d47f8…559`，restart=0。前后容器清单证明该步只有 `ai_video_nginx` ID 改变；
- 随后的 skills 激活/回滚脚本改为原 inode 内写入，并强制核对 host/container 双 SHA；
- 对抗性验证发现 `internal` 产生的 404 被 location 内 `error_page 404 → 204` 捕获，外部可探测为空 204；确认无 assertion 泄漏后，在候选生成器加入只匹配外部原始 URI 的 404 guard；
- 修改后 88/88 本地契约通过，活动 host/container `skills.conf` 均为 `30bdc564…4492`，Nginx syntax PASS。

## 6. 最终生产金丝雀矩阵

| 场景 | 结果 |
|---|---|
| 匿名 `/api/capabilities` | 200 / visitor / unauthenticated |
| 唯一 canary Session | 200 / feishu_user / authenticated |
| 无效 Session | 200 / visitor |
| 客户端伪造 assertion | 400 |
| Portal 直接签发 | 204，assertion 存在但未记录 |
| assertion 首次使用 | feishu_user |
| 同一 assertion 重放 | visitor |
| 内部 identity URI（匿名/有效 Session） | 404 / 404，不可外部访问 |
| apex systems、mkt、shopify、skills settings | 匿名 302；有效 Session 200 |
| 根页 / capabilities 页面 | 200 / 200 |
| enterprise_pilot | 未授予 |

完整脱敏矩阵：[`public-canary-matrix.json`](../../artifacts/p0-6i-b5-production-canary-2026-08-14/remote-receipts/public-canary-matrix.json)。

本次没有账号密码，且没有为了测试而重置密码。金丝雀 Session 由服务器端保留的 Session secret 在内存中生成，证明“现有账号映射、签发、转发、验签与角色真值”链路，但**不证明真实密码登录 UX/UAT**。

## 7. 数据、公开面与清理

- `reports.db` 前后 SHA 均为 `ee30d515…b466`；4 表行数逐项一致，integrity=ok，未读取行内容；
- replay DB 为独立 0600 文件，integrity=ok；其中只保存短 TTL 的 assertion jti；
- 公网构建保持 1373 Skills / 25 域 / 15337 有效边；根页、capabilities、pricing、diagnostic、agents 均为 200；
- Portal 与 Nginx 最终均 healthy、restart=0；p2s active/running；
- 临时 B5 容器为 0，临时端口 28887/28083/28084 均释放；
- Docker event 历史查询返回 0 条，故不把它作为“无其他 Docker 变化”的证据；Nginx 重挂载步骤另有切换前后 77 容器逐名 ID 对比。

最终状态：[`STATE_AFTER.json`](../../artifacts/p0-6i-b5-production-canary-2026-08-14/remote-receipts/STATE_AFTER.json)；数据对账：[`STATE_COMPARISON.json`](../../artifacts/p0-6i-b5-production-canary-2026-08-14/remote-receipts/STATE_COMPARISON.json)。

## 8. 结论分层

### 已证事实

- Portal → Nginx → p2s 的 Ed25519 v2 身份桥已在生产对唯一现有账号生效；匿名和无效输入仍失败关闭；
- `feishu_user` 可达，`enterprise_pilot` 未授予；Chat/Agent/MAS 等无后端能力仍不可用；
- 正式 key/role custody、三份实体备份与独立回滚脚本存在且可校验；
- 四个旧 Portal 消费者维持原布尔 Session 行为；业务数据库零字节/行数漂移。

### 推断

- 该链路具备继续进行有界 canary 观察与密码 UAT 的工程基础。此推断不等于多账号、企业试点或 SLA 已可用。

### 尚未确认

- 用户真实密码登录没有测试；
- canary 尚未持续观察满 24 小时；
- 三个 rollback unit 尚未做真实回滚/再激活演练；
- grant 到期后的自动降级、显式 revoke 与 key rotation 尚未在生产演练；
- enterprise_pilot 的审批主体、账号、数据授权和商业承诺仍未建立。

因此：**P0-6I-B5 的“正式托管 + 三备份 + 单账号 canary 激活”目标 PASS；不得对外宣称全量登录、企业试点或智能体在线执行已开放。**

## 9. 下一独立门禁建议

建议下一门禁为 **P0-6I-B6：24 小时 canary 观察、真实密码 UAT、到期/revoke 与三单元回滚演练**。只在新的明确授权下执行：绑定责任人完成一次真实登录；观察 4xx/5xx、replay 与资源指标；到期或显式 revoke 后验证 visitor 降级；在维护窗口逐单元真实 rollback→验收→reactivate。该门禁仍不自动授权 `enterprise_pilot`、第二账号、全量开放或商业 SLA。
