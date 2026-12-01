# P0-8E-PF Skill Graph 本地只读候选刷新回执

执行时间：`2026-08-23T12:15:29+08:00`  
门禁结果：`PASS_L2_LOCAL_RELEASE_PREFLIGHT_ONLY`  
晋级状态：`BLOCKED_PENDING_EXPLICIT_LOCAL_HOST_ACTIVATION_AND_RISK_ACCEPTANCE`  
新候选 ID：`p2s-sg-local-b17224294e491f41`

## 1. 结论

本批只修复一个 High 级证据完整性问题：已激活历史候选 `p2s-sg-local-f59d2a4db1734c8d` 的 15 个 bound inputs 中，14 个仍与当前文件匹配，只有 `adapter_source` 的 SHA-256 已漂移。本批用当前 15 个 exact pins 双次生成新的 append-only、inactive、local-readonly preflight candidate；没有覆盖历史 artifacts，也没有写入 Host 配置。

新候选是审阅证据，不是新的 Host 激活回执。它没有执行注册、部署、重启、生产读取、公开能力变更、模型调用、数据库操作或外部调用。

## 2. 稳定复现与单一根因假设

### 修改前复现

- 比较历史已激活候选的全部 15 个 bound-input pins 与当前文件 bytes。
- 结果：`14/15` 匹配；唯一漂移标签为 `adapter_source`。
- 历史 pin：`8a80dd5580b0b0dd6a58e9a2741f7c4a51a632fb3f61c37364a52e54fc2c5673`。
- 当前 pin：`e62a6d95a0bacdaceb57aa46cef5be4b35f9f094a643c2deb685f32473162216`。

### 根因假设

当前 preflight 证据失配只由 adapter 源码发生既有变更、但历史候选 pin 不可变引起；图数据、R3 shadow、owner queue、capability truth、MCP server 与 preflight compiler/CLI 没有同步漂移。

### 最小修改与同路径复验

- 没有修改 adapter、MCP server、图数据、Host 配置或历史候选。
- 只在 `artifacts/p0-8e-pf-local-only-adapter-refresh-2026-08-23/` 新增两组生成输出和本回执。
- 同一路径复验结果：新候选 `15/15` 当前文件 SHA-256 匹配，唯一旧漂移被新 exact pin 吸收；结果为“改善”。

## 3. 生成证据

| 项目 | 结果 |
|---|---|
| Graph build | `p2s-sg-4f69e8ecba20bffe` |
| Graph content SHA-256 | `4f69e8ecba20bffe4ddf2bc6c4a596cee1f2c3bbcda699e3830a690559109d11` |
| 新候选 | `p2s-sg-local-b17224294e491f41` |
| 当前 bound inputs | `15/15 PASS` |
| 双次确定性输出 | `5/5` 文件逐字节一致 |
| 内部 `content_sha256` | `5/5 PASS` |
| Candidate state | `review_only` |
| Activation | `activation_allowed=false`；`registration_performed=false` |
| Host target | `null` |
| Capability diff | `operations=[]`；`public_capability_truth_change_required=false` |
| 外部副作用 | `false` |

两组输出目录：

- `candidate/`
- `determinism-verify/`

`candidate/` 文件 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `capability-truth-diff.json` | `600b0dbd31b87f575adc237db7b3b9dd0fffe4336de629875220f95de582929f` |
| `preflight-report.json` | `4d59aac2875059529d92f0efb4ea803676b91946e8b53a62c73c55d77c603b5a` |
| `rollback-plan.json` | `4e9c1b30b53e9ba15dd183a085b22ed578d60b260338e26522d6ce9baab6ab1e` |
| `route-matrix.json` | `cd570082f321eeb591014b0d9a737b9f63227f952dda8b4891381ac0992b9e31` |
| `skill-graph-local-registration-candidate.json` | `188649244fbde0b1f867201934f0bbc1a96e024486c99517a31348a56e960a79` |

## 4. 新鲜验证

| 验证 | 结果 |
|---|---:|
| 生成前 P0-8E-PF contract | `9 passed in 2.18s` |
| adapter + stdio + preflight 定向回归 | `24 passed in 2.29s` |
| 相关 Python Pyright | `0 errors / 0 warnings / 0 informations` |
| 统一契约套件 | `351 passed, 115 subtests passed in 111.08s` |
| 当前 inputs / 确定性 / 内部摘要 | `15/15` / `5/5` / `5/5` |
| 历史 artifacts tree digest | `7/7` 与 `16/16` 文件保持原摘要 |
| `.codex/config.toml` | SHA-256 `a1ff758c47876dc2e72eeb77f0ce91f1142028c8544d123b2677b6f8e5bb3ab7`；未变 |
| 本地 `paper2skills-services/capabilities.json` | SHA-256 `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`；未变 |

首次静态检查命令把 `pyright` 错指向隔离 Python runtime 的 `bin/`，返回 `no such file or directory`。未改代码、未装依赖；定位到现有 Node 工具链后对相同文件复跑通过。该失败属于验证命令路径错误，不是产品回归。

## 5. 边界复核

### 已确认事实

- 本批生成前后，历史 preflight artifact 目录保持 `7` 个文件、tree SHA-256 `7c39084c0f2cee3641c9586f9cad8dfa92dc9b49cff1be82cdc7cbbfd7d19712`。
- 历史 Host activation artifact 目录保持 `16` 个文件、tree SHA-256 `16db7a75dbd89eaccf798ee2d5e4561fe5c7f3d7fcff4e9ca3ffb38a1edf4ce8`。
- `.codex/config.toml` 和本地 capability truth 文件未改。
- 新候选未注册、未激活；没有复制历史 interop receipt 来冒充当前 adapter 的新鲜 Host 验收。
- 当前目录及已检查祖先目录没有 Git metadata，因此无法提供 branch、dirty state、commit、diff 或 Git 回滚证据。

### 合理推断

- 新候选解决了当前源码 bytes 与 preflight candidate 之间的 exact-pin 失配，适合进入独立的 Host re-verification 门禁。
- timeout 后自动退出进程若没有 supervisor restart/backoff 证据，可能造成重启风暴或丢失最终回执，因此本批不把它当作 High 小补丁处理。

### 未验证或未完成

- 没有用新候选启动新 Host 会话，也没有验证当前 adapter 的 fresh initialize/list/call；历史 Host activation receipt 仍只证明其当时固定 bytes。
- 没有访问生产，因而只确认本地 capability truth 文件未变，不能把本回执表述为新鲜生产不变证明。
- Git provenance 恢复仍是 High change-governance blocker；必须由 owner 提供 canonical remote 或可信 clone 路径并授权 sibling fresh clone 对账，禁止在当前目录 `git init` 伪造历史。
- 可复现 Python 环境、timeout supervisor lifecycle、已运行 worker cancellation 仍是 Medium 风险，分别需要依赖安装/runtime truth 或独立架构门禁。

## 6. 副作用声明

本批没有读取 `.env`、token、私钥、密码、客户数据或生产数据；没有 SSH、网络调用、Host 配置写入、注册、部署、重启、公开能力变更、数据库写入、外部发送、commit 或 merge。
