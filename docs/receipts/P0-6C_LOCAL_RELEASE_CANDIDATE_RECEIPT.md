# P0-6C 本地发布候选与入口关闭回执

执行日期：2026-08-13（Asia/Shanghai）  
证据等级：`L2-fixture-or-dry-run`  
门禁结论：**P0-6C 本地候选 PASS；生产激活继续 NO-GO**

## 1. 授权与边界

本门禁承接 P0-6B，只在当前工作区实现身份策略、共享入口转换契约、离线发布包与回滚工具。没有访问公网或生产服务器，也没有上传、备份、覆盖、删除、重启、Docker 操作或 Nginx reload。

## 2. 已完成事实

### 身份与能力真值

- `P2S_IDENTITY_MODE` 默认且生产候选固定为 `visitor_only`。
- Portal 尚无签名角色契约时，所有请求均为 visitor；有效企业 tier Cookie 也不能升级。
- `feishu_login` 已进入单一能力真值并标记 `unavailable`。
- 登录、OAuth 回调和账号删除在该模式下失败关闭；不会交换 Feishu token。
- 静态页显示“Portal 访客模式”，不生成 `/auth/login` 链接或 `/auth/me` 请求。

### 共享入口候选

- 新增基于完整 baseline SHA-256 的 `skills.conf` 最小转换器。
- 转换目标是将 `/api/capabilities`、`/api/chat`、`/api/agent` 指向现有 paper2skills 服务上游，移除 Direct DeepSeek 和 Authorization 头。
- 转换器保留 Portal auth gate 与不相关路由；缺少前置条件时拒绝生成。
- 三项脱敏 Nginx 路由契约测试通过。

### 发布与回滚

- 生成静态、服务、operator-tooling 三个可重复离线包及成员级 manifest。
- 三包与 manifest 的 `SHA256SUMS` 全部通过；重复构建结果一致。
- 服务包解压后编译通过；Tar 路径、成员类型和凭据文件后缀检查通过。
- 服务、共享 Nginx、静态目录各有独立回滚脚本；脚本包含未来独立授权文字和精确备份路径守卫。
- 原 GitHub workflow 的 SSH、`StrictHostKeyChecking=no`、远端 `rm -rf` 和直接生产发布步骤已移除；现在仅构建并上传 CI 候选 artifact。

## 3. 验证结果

- 自动化测试：40/40 PASS。
- 全量构建：1373 Skills / 25 域 / 15337 有效边。
- 静态引用：1537 HTML / 86668 引用 / 0 缺失。
- 登录链接与身份请求反向扫描：0。
- Chat/Agent/MAS/飞书 callback 可执行 fetch 反向扫描：0。
- 包校验、可重复构建、安全解包、服务编译与回滚脚本语法：PASS。
- 14 条既存 `dup_ps` 内容告警未变化，继续属于 P0-7，不提升为本门禁完成证据。

## 4. 事实、推断与不确定项

### 事实

- 本地候选的默认角色、能力真值、页面入口、服务端和离线包已经对齐。
- 脱敏生产形态夹具证明转换器能关闭两条模型直连并增加能力路由。
- 本门禁没有生产连接或生产副作用。

### 推断

- 如果新鲜生产 `skills.conf` 满足已观测结构，转换器应能生成最小差异；这仍需以实际 baseline 和完整 SHA 重新证明。
- visitor-only 能避免当前 Portal/tier 未映射导致的越权，但会让所有生产用户暂时无法获得试点 UI 资格；这是有意的失败关闭取舍。

### 未确定

- 当前生产 `skills.conf` 是否自 P0-6B 后发生漂移。
- 基于新鲜 baseline 生成的精确候选 diff 与 Nginx 语法结果。
- systemd drop-in 候选的生产安装、daemon-reload 与服务重启后的真实身份模式。
- 三包在生产 staging 目录的上传哈希、磁盘余量和权限。
- 已登录 Portal 页面在三单元激活后的公网负向行为。

## 5. 支持与禁止的结论

支持：P0-6C 本地发布候选、负向权限契约和离线包为 L2 PASS。

禁止：不得表述为精确生产 Nginx 候选已生成、`nginx -t` 已通过、部署就绪、生产风险已关闭或能力真值已上线。

## 6. 下一独立门禁建议

建议 **P0-6D：生产 stage-only 与精确入口候选**：

1. 只读获取新鲜 `skills.conf`、服务和静态基线的完整哈希；
2. 在本地临时受限文件中生成去除直连密钥的精确候选与 diff；
3. 仅上传到 `/opt/paper2skills/staging/p0-6d-<timestamp>/`，不覆盖 active path；
4. 对 staging 包和候选执行服务器端哈希、权限、编译和 JSON 检查；
5. 若能在不替换 active 配置的前提下构造容器临时语法测试，则记录 `nginx -t`；否则保持为 P0-6E 激活前阻断项。

P0-6D 不允许 service restart、Nginx reload、静态目录写入或 AppleDouble 删除。三单元激活必须再申请 P0-6E。

## 7. 证据索引

- [`IDENTITY_ROLE_DECISION.md`](../../artifacts/p0-6c-local-release-candidate-2026-08-13/IDENTITY_ROLE_DECISION.md)
- [`INGRESS_CANDIDATE_CONTRACT.md`](../../artifacts/p0-6c-local-release-candidate-2026-08-13/INGRESS_CANDIDATE_CONTRACT.md)
- [`PACKAGE_RECEIPT.md`](../../artifacts/p0-6c-local-release-candidate-2026-08-13/PACKAGE_RECEIPT.md)
- [`TEST_AND_BUILD_LOG.md`](../../artifacts/p0-6c-local-release-candidate-2026-08-13/TEST_AND_BUILD_LOG.md)
- [`PRODUCTION_UNCHANGED_BOUNDARY.md`](../../artifacts/p0-6c-local-release-candidate-2026-08-13/PRODUCTION_UNCHANGED_BOUNDARY.md)
- [`release-manifest.json`](../../artifacts/p0-6c-local-release-candidate-2026-08-13/packages/release-manifest.json)
