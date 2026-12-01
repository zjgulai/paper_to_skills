# P0-6I-B4 Portal / p2s / skills 三单元生产候选与回滚预检回执

日期：2026-08-14  
门禁结论：**B4 隔离候选 PASS；生产激活 NO-GO**  
证据等级：L2 本地 + L3 生产只读 + L4 授权远端 staging-only

## 1. 授权与停止边界

本门禁只授权：

- 从现役容器和活动文件读取 Portal 源码、p2s 运行时与 `skills.conf` 基线；
- 生成 Portal、p2s、skills 三个互不耦合的候选单元；
- 在 `/opt/paper2skills/staging/p0-6i-b4-20260814T071117Z` 使用合成账号、临时端口和临时镜像做验证；
- 生成三份独立回滚脚本并做语法/前置条件检查。

本门禁未授权且未执行：

- 替换或重启 `lute_portal_auth`；
- 修改或重启 `p2s-service`；
- 替换活动 `skills.conf`，或 reload/restart 共享 Nginx；
- 创建正式私钥、subject key、生产角色、生产账号或权限授予；
- 将能力真值从 `visitor_only` 提升为已认证可用。

## 2. 新鲜生产基线（事实）

| 单元 | 新鲜只读证据 |
|---|---|
| Portal 源码 | `d5ba39a919c51d0bbc92289c27cd51951f8c290ae8416e4d6b293d170e449f2c` |
| Portal 活动镜像 | `sha256:dc2d9161…53c65` |
| skills.conf | `d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d` |
| p2s 运行时 | FastAPI 0.138.0 / Starlette 1.3.1 / Uvicorn 0.49.0 / requests 2.34.2 / cryptography 50.0.0 |
| 活动模式 | 公网 `/api/capabilities` 仍为 `visitor_only`、`authenticated=false` |

活动基线位于 [`ACTIVE_STATE_BEFORE.json`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/remote-receipts/ACTIVE_STATE_BEFORE.json)。未读取任何生产密钥内容。

## 3. 三个候选单元

### 3.1 Portal 镜像候选

- 精确 SHA 转换器只对已知生产源码应用四个受管区域：中立身份模块导入、Session secret 文件加载、`verified_subject()`、`/portal/identity`。
- 保留 `/portal/auth`、`/portal/session` 和原 `verify_token()` 布尔契约。
- `portal_identity.py` 与 `portal_identity_v2.py` 的 FastAPI 导入改为 `TYPE_CHECKING`，Portal 运行时不再依赖 FastAPI。
- Portal 依赖统一为 `cryptography==50.0.0`；3 个 musllinux wheel 均以 SHA-256 锁定，并以 `--network=none --require-hashes` 安装。
- 生产源码候选 SHA：`86313d5e…5d04`。
- 离线 build context 双构建逐字节一致，包 SHA：`a1ea6244…769d`，11 个成员，不含运行时秘密。
- 远端临时镜像 ID：`sha256:4447654d…c16e`；验证结束后已删除。

包与成员清单见 [`portal-image-manifest.json`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/portal/packages-a/portal-image-manifest.json)。

### 3.2 p2s-service 候选

- 包含 9 个精确成员：`app.py`、能力真值、OAuth 适配、4 个身份模块、`requirements.txt`、B4 systemd drop-in。
- B4 drop-in 显式选择 `portal_assertion_v2`，但只作为候选文件，未安装。
- `requirements.txt` 与目标机 5 个实际运行版本完全一致。
- 两次本地构建逐字节一致，包 SHA：`fd2099e1…18cb`。
- 远端安全解包拒绝绝对路径、`..`、非普通文件和成员集漂移；9/9 成员哈希通过。

远端结果见 [`service-preflight.json`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/remote-receipts/service-preflight.json)。

### 3.3 skills.conf 候选

- 从活动 `skills.conf` 精确 SHA 生成，候选 SHA：`64f85602…57b6`。
- 只为 skills 的 `/api/capabilities` 加入可选 Portal identity subrequest。
- 客户端自带 assertion 被 400 拒绝；只转发 Portal subrequest 返回头。
- Portal 3xx/4xx/5xx 的结构性降级仍为匿名 visitor；三个 legacy inline Portal 消费者不被修改。
- 使用真实 `nginx:alpine`、现役主配置/证书/include 和候选 `skills.conf` 做临时 `nginx -t`，结果成功；未对活动容器执行 reload。

证据见 [`skills-candidate.json`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/skills/skills-candidate.json) 与 [`skills-nginx-syntax.txt`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/remote-receipts/skills-nginx-syntax.txt)。现存一条 Nginx `listen ... http2` 弃用 warning，来自共享主配置，不是 B4 候选新增错误。

## 4. subject key 轮换与失败关闭

subject key 文件升级为 `p2s-portal-subject-keys.v2`：

- 必须恰有一把 `active`，并与 `active_kid` 一致；
- 可有零到多把处于有效时间窗的 `transition`；
- active 用于新假名，transition 只用于角色目录迁移期间兼容旧假名；
- 新旧假名同时有 grant 时，`role / tenant / grant_version` 必须一致；
- 任一冲突、多 active、错误 schema、短 secret、开放权限或失效 active key 均不签发 assertion；
- 新旧 grant 一致时优先 active；只有旧 grant 时在 transition 窗口内继续工作。

定向测试覆盖：dual 映射、transition-only、冲突、多 active、未知 subject 和 0644 私钥文件，均符合失败关闭预期。

## 5. 远端合成运行矩阵（事实）

临时端口：Portal 28887、p2s 28865、Nginx 28082。全部仅绑定 staging 进程/容器，结束后释放。

| 场景 | 结果 |
|---|---|
| 真实 htpasswd 登录 | 200，收到 Session Cookie；Cookie 未落盘到回执 |
| 错误密码 | 401 |
| Portal `/portal/identity` | 204，三段式 assertion 存在；token 未记录 |
| 匿名 | 200 / visitor |
| active + transition 同 grant | 200 / feishu_user，优先 active |
| 仅 transition grant | 200 / enterprise_pilot |
| 新旧 grant 冲突 | 200 / visitor |
| 已登录但无 grant | 200 / visitor |
| 无效 Session | 200 / visitor |
| 客户端伪造 assertion | 400 |
| 同一 jti 12 路并发、2 workers | 1 次 feishu_user，11 次 visitor |
| 4 个旧 Portal 消费者 | 匿名 401；旧有效 Session 200；不转发身份 |

完整脱敏矩阵见 [`runtime-matrix.json`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/remote-receipts/runtime-matrix.json)。测试只使用 `.invalid` 合成身份；回执不含密码、Cookie、assertion、私钥或 subject secret。

## 6. 对抗性阻断与修正

1. 服务器 wheel 下载在有界尝试后仍过慢；两个精确临时容器被停止并删除，退出 137。改为本机下载目标平台 wheel、核对哈希，再在服务器离线构建。
2. 第一次 Portal readiness 失败时容器因 `--rm` 已消失，缺乏精确 traceback；该次仅记“证据不足”，没有猜测根因。
3. 第二次明确发现 cap-drop 后的容器 root 无法穿过 UID 1000、0700 的 staging 目录；改为以 staging 所有者 UID/GID 运行，未放宽权限或恢复 capability。
4. 第三次产品行为已正确返回伪造头 400，但测试 harness 错把非 JSON 错误体强制解析为 JSON；修正证据解析器后第四次全绿。

各次失败均触发容器、镜像、端口和合成秘密清理。记录见 [`ATTEMPT_LOG.json`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/ATTEMPT_LOG.json)。

## 7. 三单元回滚预检

| 单元 | 已验证 | 尚未执行 |
|---|---|---|
| Portal | 活动 image ID 存在、compose `portal_auth` 可解析、回滚脚本语法通过 | 未备份含环境配置的 compose；未做 recreate/rollback |
| p2s | 候选包/运行时通过，8 个文件状态 + drop-in 的恢复脚本语法通过；所有 present/absent 歧义检查均前置于 `systemctl stop` | 未实体化生产备份；未 stop/start 服务 |
| skills | baseline/candidate 精确，回滚脚本语法通过，候选 `nginx -t` 通过 | 未备份到 activation backup；未 install/reload |

三个脚本使用不同 literal gate 和不同精确备份目录，不能由一个授权变量联动执行。预检见 [`rollback-preflight.json`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/remote-receipts/rollback-preflight.json)；p2s 停服前置检查加固见 [`rollback-p2s-hardening.txt`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/remote-receipts/rollback-p2s-hardening.txt)。

## 8. 测试、清理与零漂移

- 本地契约：88/88 PASS。本机 cryptography 为 46.0.4，因此本地结果只证明跨版本 API 兼容；目标精确 50.0.0 由远端 service/Portal runtime 回执证明。
- Portal 离线 context 和 p2s tar 均双构建逐字节一致。
- 临时 Portal/Nginx 容器已删除，临时 Portal 镜像已删除，三个端口已释放，合成运行目录已删除。
- 门禁前后：7 个活动文件哈希、Portal 源码 SHA、p2s MainPID、Portal/Nginx 容器 ID/启动时间/重启数、全容器集合、全镜像集合全部一致。
- 公网仍为 1373 Skills / 25 域 / 15337 有效边，身份模式仍为 `visitor_only`。

清理与零漂移证据：[`cleanup.txt`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/remote-receipts/cleanup.txt)、[`ZERO_DRIFT.json`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/remote-receipts/ZERO_DRIFT.json)、[`PUBLIC_POSTFLIGHT.json`](../../artifacts/p0-6i-b4-production-candidates-2026-08-14/PUBLIC_POSTFLIGHT.json)。

## 9. 结论分层

### 已证事实

- 三个生产形态候选均已生成；Portal 与 p2s 包可复现，skills 候选可精确回退到 baseline。
- Portal 正式 endpoint、真实密码 Session、subject 双 key 迁移、p2s 双 worker replay 与真实 Nginx 候选语法均在合成 staging 通过。
- 三个 rollback unit 的脚本、当前基线和未来备份前置条件已逐项对账。
- 生产零变更，现网继续 visitor-only。

### 推断

- 三单元已具备进入“小流量生产激活准备”的工程基础；这是基于隔离运行时、精确基线和回滚预检的工程推断，不是生产可用性事实。

### 尚未确认 / 阻塞生产激活

- 正式 Ed25519 私钥、subject key 的 owner/custody/轮换负责人和存放路径；
- 正式角色目录、grant/revoke 审批与审计事件来源；
- 三个 activation backup 尚未在服务器实体化并签哈希；
- 尚未执行单真实账号 canary、活动服务切换或真实回滚演练；
- 临时候选镜像已按本门禁要求删除，下一门禁必须从精确 context 重建并重新核对 image ID。

因此：**P0-6I-B4 PASS；P0-6I-B 生产身份桥仍为 NO-GO。**

## 10. 下一独立门禁建议

**P0-6I-B5：正式 key/role custody + 三单元备份实体化 + 单账号 canary 激活。**

建议顺序：先只读复核新鲜 SHA → 创建三份逐字节备份与 SHA256SUMS → 由责任人提供一名 canary 账号的正式 grant → 从精确 Portal context 重建镜像 → Portal、p2s、skills 按单元逐一激活/验收，每一步均可独立回滚。该门禁需要新的明确生产写入、服务 restart/Nginx reload 和正式密钥授权；B4 不自动继承这些权限。
