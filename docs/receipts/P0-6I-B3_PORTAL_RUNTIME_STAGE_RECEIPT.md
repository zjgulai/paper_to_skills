# P0-6I-B3 Portal HTTP endpoint 与隔离三单元运行时联调回执

执行日期：2026-08-14  
远端隔离目录：`/opt/paper2skills/staging/p0-6i-b3-20260814T065121Z`  
证据等级：L4-authorized-live-stage-only + L3-production-read-only  
结论：**隔离运行时 PASS；生产身份桥激活继续 NO-GO**

## 1. 授权与边界

本门禁使用项目专属 SSH 身份和严格 known-host 校验连接 `101.34.52.232`。允许的远端写入只发生在独立 staging 目录、三个 loopback 高位端口和唯一命名的临时 Nginx 容器。

没有修改活动 Portal、`p2s-service`、`skills.conf`、`auth_gate.conf`、主 Nginx、systemd、静态目录、数据库、账号或角色；没有 reload/restart/recreate 任一共享容器。所有签名 key、subject key、Session secret、合成角色目录和 replay 数据库均在 stage 内临时生成，未写入回执，运行结束后逐一删除。

## 2. 生产只读发现

生产 Portal 源码从 `lute_portal_auth:/app/app.py` 只读复制到 staging，SHA-256 为 `d5ba39a919c51d0bbc92289c27cd51951f8c290ae8416e4d6b293d170e449f2c`：

- 使用标准库 `ThreadingHTTPServer`；
- Session token 为 `sub/iat/exp` + HMAC，`verify_token()` 只返回布尔值；
- `/portal/auth` 有效 Session 返回 204、无效返回 401；
- Portal 容器有 `passlib 1.7.4`，但没有 `cryptography`；
- p2s 宿主运行时为 Python 3.10.12、FastAPI 0.138.0、Uvicorn 0.49.0、`cryptography 50.0.0`；B2 包固定要求 46.0.4，存在明确版本漂移。

详见 [`RUNTIME_DEPENDENCY_MATRIX.json`](../../artifacts/p0-6i-b3-portal-runtime-stage-2026-08-14/RUNTIME_DEPENDENCY_MATRIX.json)。

## 3. Portal HTTP adapter

新增 [`portal_identity_http.py`](../../paper2skills-services/portal_identity_http.py)：

- 只接受 Portal 已验证的源 subject，不接受角色、tenant 或 grant 自报；
- 用仓库外 `0600` subject key 做带域分离的 HMAC 假名化，原始 subject 不进入断言、角色目录或回执；
- 假名 subject 再交给 B2 Ed25519 issuer，从权威目录派生 role/tenant/grant version；
- 匿名、未知 subject、开放 key 权限、URI/签发错误全部返回无 assertion 的 204。

stage adapter 以精确生产源码为基类，保留原 `/portal/auth` 与 Session HMAC 逻辑，只增加 `/portal/identity`。宿主没有 `passlib`，因此未纳入本门禁的密码登录端点使用“始终拒绝”占位类；本批只验证已有签名 Session，不得宣称 `/portal/session` 登录表单兼容已通过。

## 4. 真实三单元运行矩阵

隔离运行单元：

1. Portal stage：`127.0.0.1:28787`，精确源码基线 + HTTP adapter；
2. p2s stage：`127.0.0.1:28765`，B2 包、`portal_assertion_v2`、两个 Uvicorn worker；
3. Nginx stage：`127.0.0.1:28081`，现有 `nginx:alpine` 镜像、`--pull=never --read-only --rm`、host network、唯一容器名。

真实 HTTP 结果：

| 场景 | 结果 |
|---|---|
| Portal `/portal/identity` | 204；存在三段式 assertion；token 未记录 |
| skills 匿名 | 200 / visitor |
| 合成普通 Session | 200 / feishu_user |
| 合成企业试点 Session | 200 / enterprise_pilot |
| 无效 Session | 200 / visitor |
| 客户端伪造 assertion | 400 |
| Portal 302 | 200 / visitor |
| Portal 503 | 200 / visitor |
| 同一 jti 12 路并发 | 1 次 feishu_user、11 次 visitor |
| Uvicorn worker | 实际观察到 2 个独立 worker PID |

Replay SQLite 在清理前有 43 条一次性消费记录，只读取行数，未读取字段。机器回执见 [`runtime-matrix.json`](../../artifacts/p0-6i-b3-portal-runtime-stage-2026-08-14/remote-receipts/runtime-matrix.json) 和 [`replay-store.json`](../../artifacts/p0-6i-b3-portal-runtime-stage-2026-08-14/remote-receipts/replay-store.json)。

## 5. 四消费者兼容矩阵

基于 P0-S1 刷新的四消费者拓扑，stage Nginx 以四个真实 host 名复现旧布尔 auth_request 契约。四者结果一致：

- 匿名：401；
- 无效旧格式 Session：401；
- 合成有效旧格式 Session：200；
- legacy 路由不把新 identity assertion 转发给业务上游。

这证明精确 Portal Session 验证源码与新增 endpoint 可以在隔离 harness 中共存。Session secret、用户和 Nginx server block 是合成/stage 配置，不是客户账号或活动配置，因此不能表述为“真实生产登录用户已经验收”。

## 6. 两次阻断与修复

首轮被只读容器保护阻断：Nginx 默认 `fastcgi_temp` 尝试写 `/var/cache/nginx`。修正为所有临时路径指向隔离 `/tmp` 后，`nginx -t` 通过。

第二轮已进入矩阵，伪造头按预期返回 400，但证据驱动错误强制解析非 JSON 响应而阻断。改为依据 `Content-Type` 解码后第三轮通过。两次失败均触发相同 cleanup trap，端口、临时容器和秘密目录全部释放；首轮失败日志被保留。详见 [`ATTEMPT_LOG.json`](../../artifacts/p0-6i-b3-portal-runtime-stage-2026-08-14/ATTEMPT_LOG.json)。

## 7. 零漂移与收尾

前后快照逐项一致：

- 6 个活动服务/Nginx 文件 SHA-256；
- `p2s-service` ActiveState/SubState/MainPID；
- `lute_portal_auth` 与 `ai_video_nginx` 容器 ID、StartedAt、RestartCount；
- 全部 Docker 容器 ID/name/image 集合哈希。

临时 Nginx 已删除，28765/28787/28081 均空闲，secret runtime 目录已删除，`.pyc` 和空 `__pycache__` 也已清理。公网后置复核仍为 visitor-only：skills 根页 200、设置页 302、能力 API 200 visitor，其他三个 Portal 消费面继续 302。见 [`ZERO_DRIFT.json`](../../artifacts/p0-6i-b3-portal-runtime-stage-2026-08-14/remote-receipts/ZERO_DRIFT.json)、[`cleanup.txt`](../../artifacts/p0-6i-b3-portal-runtime-stage-2026-08-14/remote-receipts/cleanup.txt) 与 [`PUBLIC_POSTFLIGHT.json`](../../artifacts/p0-6i-b3-portal-runtime-stage-2026-08-14/PUBLIC_POSTFLIGHT.json)。

## 8. 事实、推断与不确定项

### 事实

- 精确 Portal 源码基线、真实 Nginx、真实 p2s 双 worker 已在服务器隔离运行并完成 HTTP 链路。
- 三角色、伪造、Portal 重定向/故障、同 jti 并发和四 host 旧布尔鉴权 harness 通过。
- 活动生产单元零漂移，临时 Docker/端口/秘密文件均清理。
- Portal 活动镜像缺少 Ed25519 依赖；p2s 运行版本与候选 pin 不一致。

### 推断

- `/portal/identity` 可作为不改变旧 `/portal/auth` 语义的最小扩展点。
- skills-only `auth_request_set` 可以把新增角色能力限制在 `/api/capabilities`，降低共享消费者爆炸半径。
- 当前代码在 `cryptography 46` 与 `50` 的本地/远端运行证据下 API 兼容，但这不能替代统一依赖锁定。

### 不确定项

- 真实生产 Session、普通账号、企业试点账号和密码登录链未获授权测试。
- subject key 轮换会改变假名，需要角色目录迁移/双读策略。
- 生产 key custody、企业角色审批、撤销时限和审计责任人仍未建立。
- stage Nginx 是四 host 兼容 harness，不是活动主配置的逐字节副本。
- SQLite 仍只证明同机双 worker，不证明未来多主机 replay 一致性。

## 9. 门禁结论与下一步

P0-6I-B3 达到“服务器隔离三单元运行时联调”的目标，判定 **PASS**。证据上限是 L4 stage-only，不支持生产身份桥已上线或企业试点可用。

下一独立门禁建议为 **P0-6I-B4：Portal/p2s/skills 三单元生产候选包与回滚预检**。范围应包括：Portal 镜像加入并锁定 Ed25519 依赖；统一 `cryptography` 版本；实现无占位类的正式 endpoint；设计 subject key 轮换与角色目录迁移；生成三个互不耦合的精确候选、备份和自动回滚；仍只进入隔离 staging，不激活活动文件、不 reload、不创建生产角色或私钥。
