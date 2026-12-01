---
title: paper2skills 开放能力平台 W0 来源、分支、容量与生产基线实施计划
date: 2026-09-01
status: w0_capacity_route_decision_recorded_no_go_external_device_not_visible_pending_capacity_green_target_source_promotion_and_host_baseline
spec: ../specs/2026-09-01-open-capability-platform-design.md
evidence_grade: L3-public-read-only-plus-L2-local-metadata
production_status: observed_unchanged_no_mutation
w0a_completed: true
w0a_authorization_sha256: 9c9490e5b9b687d1af4703f74862344f4637ae4f57ac4ac61222f9f6ad3c4f81
w0_owner_decisions_completed: true
w0_owner_decisions_authorization_sha256: bb627b6cca5faf4056929849e8ffbd876bb4144f44f0bdf898965858ab95b127
w0_owner_decision_set_id: p2s-open-w0-owner-decisions-69339fe8838a71d2
w0_owner_decision_set_content_sha256: 778f670166287b8ce19a09b7043a48c5441ff2b9f7d02977a6a2ef76c481eced
w0c_capacity_route_decision_completed: true
w0c_authorization_sha256: 3713bf5b0c7b7262777579e1c54b77ee842bdefadefecbf9fe33c60e6e7c88b1
w0c_decision_id: p2s-open-w0-capacity-route-3713bf5b0c7b7262
w0c_decision_content_sha256: 1a7549e87a7381e4f2e8b7ec737cb8af3fe9a0f23b84355db83edc32da1d18b7
w0c_capacity_green: false
implementation_authorized: false
branch_creation_authorized: false
worktree_creation_authorized: false
source_copy_authorized: false
commit_authorized: false
cleanup_authorized: false
host_access_authorized: false
database_access_authorized: false
deployment_authorized: false
---

# paper2skills 开放能力平台 W0 来源、分支、容量与生产基线实施计划

## 1. 目标与当前结论

本计划只覆盖已批准总设计中的 W0：来源、分支、容量和生产只读基线。

W0 的目标不是开发 Chat、Agent、MAS、Skill API、身份、Postgres 或飞书能力，而是先建立一个可审计、可回滚、容量充足且与当前生产状态绑定的唯一实现基线。

当前结论为：

- `NO_GO_W0_CAPACITY_ROUTE_DECIDED_NOT_GREEN_EXTERNAL_DEVICE_NOT_VISIBLE_PENDING_TARGET_SOURCE_PROMOTION_AND_HOST_BASELINE`。
- W0-A 已按 2026-09-02 精确授权完成本地/公网只读基线、source manifest 和 owner review queue；没有记录 owner decisions。
- 后续 `W0 owner decisions record-only` 已按独立授权完成：5/5 rule groups 和 793/793 exact rows 均已记录 owner decision，10/10 `defer` 已逐项裁决为 3 条 `retain_current_candidate` 与 7 条 `preserve_evidence_outside_target`；这不执行任何裁决。
- 当前功能目录仍不是 Git 工作树；canonical checkout 仍为干净 `main`，固定 HEAD/tree 未漂移。
- 新鲜 source manifest 已完成双份确定性生成；owner queue 覆盖的 `35,270` 个 classified paths 已全部裁决，pending/defer 为 `0`。W0-C 新增的 gate evidence 仍须在 source promotion 前刷新 manifest binding。
- W0-C 的五个一秒间隔本地容量样本均未达到固定 guard，最小可用 `6,669,250,560` bytes、最小缺口 `2,651,504,436` bytes；连续五轮 `diskutil` 均未发现 external disk 或 external physical disk。
- 公网 7 个 allowlist 路径完成两轮 GET/HEAD 基线，GET 全部 200；能力真值与本地 `capabilities.json` 一致。公网仍保留企业试点/商业文案，Agent/Chat 在线执行仍未开放。
- 生产未被修改；Host、数据库、cleanup、archive、Git mutation、source copy、commit、Provider、飞书和部署仍未授权、未执行。

### 1.1 W0-A execution receipt summary（2026-09-02）

- Local baseline: `PASS_L2_LOCAL_BASELINE_FROZEN`。
- Source manifest: `35,270` union paths / `2,946` review entries；相对 2026-08-23 queue 为 `98 added / 0 removed / 2 changed / 2,846 unchanged`。两项 changed paths 为 `AGENTS.md` 与剩余风险总记录。
- Owner review queue: `793` exact rows + `5` rule groups；prior exact replay recommendations `60`；owner decisions recorded `0`；uncovered `0`；`defer` recommendations `10`。
- Capacity: `0/5`，minimum free `7,399,641,088` bytes，guard `9,320,754,996` bytes；external physical disk `0`。
- Public baseline: `14 GET + 14 HEAD`，两轮稳定；`/api/capabilities` 为 GET `200` / HEAD `405`；public/local capability-status diff `0`。
- Test limitation: `python3 -m pytest -q mas/tests/test_git_provenance_manifest.py` 未运行成功，原始错误为 `/opt/homebrew/opt/python@3.12/bin/python3.12: No module named pytest`；按授权没有安装依赖。编译器双次内存 determinism、candidate/verify byte identity 和真实全量运行均通过，但不得表述为 pytest contract 已通过。
- Evidence root: `artifacts/p0-open-capability-w0-source-capacity-2026-09-01/`。

### 1.2 W0 owner decisions execution receipt summary（2026-09-02）

- Gate result：`PASS_L2_LOCAL_W0_OWNER_DECISIONS_RECORDED`。
- Decision set：`p2s-open-w0-owner-decisions-69339fe8838a71d2`；内部 content SHA-256 `778f670166287b8ce19a09b7043a48c5441ff2b9f7d02977a6a2ef76c481eced`。
- 5 个 rule groups 按冻结的 rule ID、path count、path-set SHA 和 proposed policy 原样确认；793 条 exact rows 中，783 条非 defer recommendation 被确认，10 条 defer 通过只读证据逐项裁决。
- Frozen W0-A classified paths 的 decision coverage 为 `35,270/35,270`；pending rule groups、pending exact rows 与 unresolved defer 均为 `0`。
- `capabilities.json` 与两份 active Skill Graph L2 evaluation inputs 选择 `retain_current_candidate`；7 个历史 identity/Nginx/rollback gate snapshots 选择 `preserve_evidence_outside_target`。
- Candidate 与 determinism-verify 的 JSON/CSV/summary 为 `3/3` byte-identical；源 review queue SHA 未变。
- 所有 decision 仍要求 source promotion 前重算 hash；source copy、Git target、Host、数据库、cleanup、archive、commit、Provider、飞书和部署均未授权、未执行。

### 1.3 W0-C capacity route decision receipt summary（2026-09-02）

- Gate result：`PASS_L2_LOCAL_W0_CAPACITY_ROUTE_DECISION_RECORDED`；capacity 本身仍为 `NO_GO_W0_CAPACITY_NOT_GREEN_EXTERNAL_DEVICE_NOT_VISIBLE`。
- Decision：`p2s-open-w0-capacity-route-3713bf5b0c7b7262`；内部 content SHA-256 `1a7549e87a7381e4f2e8b7ec737cb8af3fe9a0f23b84355db83edc32da1d18b7`。
- 本地连续五个样本为 `0/5`；minimum free `6,669,250,560` bytes，fixed guard `9,320,754,996` bytes，minimum shortfall `2,651,504,436` bytes；`statvfs` 与 `df -kP` 为 `5/5` 一致。
- 外部卷只读发现共五轮；`diskutil external` / `external physical` 均为 `0 / 0`。`VOLUME_ROOT` 唯一入口是解析到本机同设备的 symlink，不是 external target。
- Pre-receipt postcheck 再取五个同设备样本仍为 `0/5`，minimum free `6,564,708,352` bytes、minimum shortfall `2,756,046,644` bytes；五轮 external physical disk count 仍全为 `0`。样本下降只证明容量继续波动，不做成因归因。
- 唯一推荐路线：先重新连接或提供一个能被 macOS 识别的独立外部物理卷，再执行单独授权的 external-worktree capacity/write preflight。该推荐不是 target 选择或创建授权。
- Candidate 与 determinism-verify 的 JSON/summary 为 `2/2` byte-identical；未创建 sentinel，未执行 cleanup、delete、move、archive、source copy、Git target、Host、数据库、commit、Provider、飞书或部署。

## 2. 证据分层

### 2.1 已确认事实

以下仅为 2026-09-01 编写计划时的新鲜只读观察，不是 W0 完成回执：

- 功能目录 `FUNCTIONAL_ROOT` 不是 Git repository。
- canonical checkout `CANONICAL_ROOT` 为干净的 `main`，HEAD 为 `dc4912a065b42eadd36303e9b865de78dba2a47c`，tree 为 `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`，worktree count 为 `1`。
- 已批准设计文件当前 SHA-256 为 `cdc68862eb8a0c9248d855f09b0fb3a4aecae028b6bc2c7f8b52c02022d0e9e9`；该文件在 canonical HEAD 中不存在。
- 当前 `AGENTS.md` SHA-256 为 `856b2fe79fd2bce47055e3a786162df8edb4dd1b98f21ba7aee9f69de34112d1`，与 canonical checkout 中版本不同。
- 编写计划期间的两个只读容量样本从 `1,677,766,656` bytes 降至 `1,249,775,616` bytes；既有固定 guard 为 `9,320,754,996` bytes，后一个样本 shortfall 为 `8,070,979,380` bytes。该变化只证明容量易波动，不能据此归因。
- 2026-09-01 的 broader aggregate capacity attribution 已把 Codex operational data 识别为当前最强相关 scope，但没有证明因果，也没有产生 cleanup candidate。
- Codex 2026-07 lifecycle review 得到 `1,895` 个 archive candidates、`16,346,578,944` allocated bytes；copy-only external archive 后续检查没有发现 macOS 可见的合格外部卷，因此复制没有开始，本地 source 未删除、未移动、未压缩。
- 当前生产公开能力仍以 `paper2skills-services/capabilities.json` 和新鲜生产只读检查为证据；设计讨论没有改变生产。
- 2026-09-02 W0-C 的五个本地样本最低为 `6,669,250,560` bytes，均低于 `9,320,754,996` bytes guard；五轮 `diskutil` 均未发现 external physical disk。

### 2.2 合理推断

- 当前首要 blocker 是来源未统一和容量 guard 失败，而不是业务功能实现难度；计划编写期间约 `427,991,040` bytes 的可用空间下降进一步排除了使用单点读数放行。
- 将 `.git` 注入功能目录会掩盖已有 provenance 问题，并制造新的长期维护风险，不应采用。
- 直接降低固定 guard、使用 sparse/no-checkout 或只看单次 `df` 高点，会制造假通过。
- 仅完成 2026-07 copy-only archive 不会释放本地空间；任何本地 source 删除仍需新的精确授权。
- 在项目默认“不使用 worktree，除非用户特别指定”的约束下，canonical checkout 上的新 topic branch 是低额外磁盘方案；若用户明确选择且外部卷合格，external-volume worktree 的隔离性更好。
- 在本地 guard 为 `0/5` 且不授权 destructive capacity action 的当前边界下，提供 macOS 可见的独立外部物理卷，是唯一推荐的非破坏性容量路线。

### 2.3 未验证项

- 当前功能目录相对 canonical HEAD 的完整新鲜 path/hash delta。
- 既有 B1/B2 owner decisions 对今天 source universe 的覆盖率。
- 先前描述的外部卷为什么未出现在当前 `diskutil` 和 mount surface。
- 未来外部卷的真实写入、sentinel 删除、filesystem durability、encryption 与 target collision 是否通过。
- 当前 Host 上活动静态包、`p2s-service`、`skills.conf` 和 Portal identity bridge 的新鲜版本哈希。
- 用户是否明确选择推荐的 external-volume worktree 路线及 exact target root。

## 3. 已冻结的设计与工程决策

W0 执行不得重新打开以下已确认决策：

- 平台方向为免费开放能力平台，不再以套餐、企业试点或升级墙做商业分层。
- 匿名公开知识与只读能力、匿名受限沙箱、登录后的私有数据与真实动作三层边界保持不变。
- 许可证状态不因“免费开放使用”自动改变。
- `playbook/` 是生成输出，不直接手改。
- 当前功能目录是候选来源快照，不是 Git 真值源。
- canonical HEAD 是 Git 基线；不得在功能目录执行 `git init`。
- 环境文件、凭据、`.env` 和数据库内容不进入 source manifest，也不得为完成 W0 而读取。
- 固定容量 guard 继续使用 `9,320,754,996` bytes，必须连续五个样本全部通过。
- 生产能力逐项发布；W0 结束前 Chat、Agent、MAS、飞书和写入能力继续失败关闭。

## 4. W0 门禁序列

```text
W0-A 本地/公网只读基线
  -> W0-B source manifest 与 owner decisions
  -> W0-C1 容量路线只读裁决（已完成）
  -> W0-C2 选定路线 preflight 并转绿
  -> W0-D 目标位置与分支创建
  -> W0-E allowlist 来源提升与本地验证
  -> W0-F Host 只读版本冻结
  -> W0 完成回执
  -> 才允许编制并执行 W1
```

每个箭头都是 fail-closed 条件。前一门禁通过不自动授权后一门禁。

## 5. 授权边界

| 门禁 | 可做 | 明确不可做 | 当前授权 |
|---|---|---|---|
| 计划编写 | 新建本计划、更新设计审阅状态和项目索引 | 执行 W0 | 已授权 |
| W0-A | 本地项目只读探针、公开 HTTP GET/HEAD、写本地 metadata-only evidence；本次精确授权另含 source manifest 与 owner review queue preparation | Host、数据库、cleanup、Git mutation、POST canary、owner decision | 已授权并完成 |
| W0-B | 记录 owner decisions | 复制、删除、分支、commit | 已授权并完成；仅 metadata |
| W0-C1 | 刷新本地/外部卷 metadata-only baseline 并记录唯一推荐路线 | sentinel、cleanup、delete、move、archive、source copy、Git mutation | 已授权并完成；仅 metadata/evidence |
| W0-C2 | 对 owner 指定的 exact external volume 做容量、路径、碰撞和 bounded write preflight | branch/worktree/ref、source copy、cleanup、Host、生产 | 未授权 |
| W0-D | 创建用户确认的 exact branch 或 worktree | source copy、commit、push | 未授权 |
| W0-E | 仅迁移 hash-bound allowlist、运行本地验证 | 未裁决路径、环境文件、生产、push | 未授权 |
| W0-F | 通过专用身份做 production Host read-only baseline | 修改 Host、reload/restart、读取 secrets/DB | 未授权 |
| W1+ | 开放能力实现 | 任何生产发布 | 未授权 |

批准本计划不等于批准表中任一未授权门禁。

## 6. Source-of-truth 模型

### 6.1 三个角色

| 角色 | 逻辑名 | 用途 | 写入规则 |
|---|---|---|---|
| 候选来源快照 | `FUNCTIONAL_ROOT` | 保存当前功能、文档、测试、证据和生成输出的现场状态 | W0 来源对账期间只允许写门禁自身文档/工件 |
| Git 基线 | `CANONICAL_ROOT@dc4912a…` | 提供已知干净历史和 Git provenance | W0-D 前保持 clean `main` |
| 最终实现源 | `IMPLEMENTATION_TARGET` | W1-W8 唯一允许持续开发的 Git target | 必须通过 W0-D/E 后建立 |

### 6.2 路径裁决词表

每个 implementation-relevant path 必须得到以下一个裁决：

| 决策 | 含义 |
|---|---|
| `retain_current_candidate` | 当前功能目录版本进入 target，复制前必须重验 hash |
| `retain_canonical` | 保留 canonical 版本，不用当前候选覆盖 |
| `rewrite_on_target` | 不直接复制任一版本，在 target 按已批准契约重写 |
| `regenerate_on_target` | 只迁移生成源，在 target 重新生成输出 |
| `exclude_environment` | 环境、缓存、凭据、运行态或机器专属文件不进入 target |
| `preserve_evidence_outside_target` | 证据继续保留在功能目录或独立 evidence store，不作为运行源迁移 |
| `defer` | 证据不足；只要路径属于 W1 依赖闭包，W0 保持 NO-GO |

### 6.3 自动策略的边界

- Sensitive/environment 路径可以按固定规则自动进入 `exclude_environment`，但不得读取内容。
- `playbook/`、构建报告和其他 generator-owned 输出默认进入 `regenerate_on_target`，不能直接复制冒充可复现构建。
- canonical-only tracked 路径默认 `retain_canonical`，不得把“不在当前目录”解释为删除授权。
- 既有 owner decision 只有在 path、current SHA、canonical SHA、category 和 source artifact digest 全部一致时才能继承；任一漂移必须重新审议。
- Runtime、tests、configuration、active documentation 和安全/发布脚本不得按目录级模糊默认；必须有 exact path 或 exact hash-bound rule 覆盖。
- 论文、Skill 内容和历史材料只做 provenance 决策，不改变许可证或再分发权利。

## 7. 目标位置决策

### 7.1 方案 A：canonical checkout 上的新 topic branch

- Proposed branch：`codex/open-capability-platform-20260901`。
- 优点：不增加完整 checkout 占用；符合项目“不默认使用 worktree”的规则。
- 风险：会改变 canonical checkout 的当前 branch，迁移期间该 checkout 不能同时承担其他工作。
- 前置：canonical exact/clean、branch absent、容量 5/5、owner decisions 完整、用户明确授权 branch creation。

### 7.2 方案 B：合格外部卷上的 isolated worktree

- 优点：隔离性、回滚和并行性更好，不改变 canonical worktree 的当前 branch。
- 风险：需要用户明确指定 worktree 路线；外部卷必须独立、可写、非 symlink、容量和耐久性通过；此前恢复检查没有看到合格卷。
- 前置：外部卷 freshness、target collision、filesystem、owner/device、可用空间、worktree 授权全部通过。

### 7.3 明确拒绝的方案

- 不在 `FUNCTIONAL_ROOT` 执行 `git init`。
- 不直接在 canonical `main` 上开发。
- 不通过降低 guard、sparse/no-checkout 或无回滚空间的临时目录绕过容量门禁。
- 不使用未验证的云同步目录、网络盘或符号链接作为 Git target。

W0-B 完成后向 owner 提交 A/B 决策。没有明确选择时，target creation 保持 false。

## 8. 工件布局

W0 执行时使用以下目录；本计划编写阶段不创建这些执行工件。下文以 `W0_ARTIFACT_ROOT` 表示完整逻辑路径 `artifacts/p0-open-capability-w0-source-capacity-2026-09-01`：

```text
artifacts/p0-open-capability-w0-source-capacity-2026-09-01/
├── source-manifest/
│   ├── candidate/
│   └── determinism-verify/
├── owner-decisions/
├── capacity/
├── production-public-baseline/
├── production-host-baseline/
├── target-establishment/
├── source-promotion/
└── receipt.md
```

所有 JSON/CSV/Markdown 工件必须：

- 使用逻辑路径标签，不输出用户绝对路径。
- 不包含源码内容、diff hunk、secret-shaped value、raw `.env` 路径内容或数据库内容。
- 记录 source file SHA-256、内部 content digest、生成时间、授权字段和 mutation flags。
- 对 candidate 与 determinism-verify 做逐字节比较。
- 将事实、推断和未验证项分字段保存。

## 9. 可执行 TODO

### Task 0：冻结 W0 计划输入

**Files:**

- Read only: `AGENTS.md`
- Read only: `CLAUDE.md`
- Read only: `docs/superpowers/specs/2026-09-01-open-capability-platform-design.md`
- Read only: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`
- Read only: 八份既有 Git/capacity plans
- Read only: 2026-09-01 broader capacity、Codex lifecycle 和 copy-only archive receipts

**Authorization:** W0-A local read-only only。

- [x] W0-00-01 校验设计状态为 `design_approved`，所有 mutation authorization 仍为 false。
- [x] W0-00-02 计算上述输入的 SHA-256，写入 source-binding ledger。
- [x] W0-00-03 确认所有既有回执的证据等级和停止边界，禁止用历史高点代替当前容量。
- [x] W0-00-04 若任一必读输入缺失、hash 无法读取或相互矛盾，立即停止。

**Acceptance:** 产生只含路径标签、hash、状态和边界的 W0 input ledger；零 side effect。

### Task 1：新鲜本地基线

**Files:**

- Read only: `FUNCTIONAL_ROOT`
- Read only: `CANONICAL_ROOT`
- Create: `W0_ARTIFACT_ROOT/source-manifest/baseline.json`

**Authorization:** W0-A local read-only only。

- [x] W0-01-01 确认 `FUNCTIONAL_ROOT` 仍非 Git；若出现 `.git`，停止并解释来源。
- [x] W0-01-02 采集 canonical branch、HEAD、tree、porcelain status、upstream label、submodule aggregate 和 worktree registry。
- [x] W0-01-03 确认 canonical HEAD 仍为固定基线，status 为空，worktree count 为 `1`。
- [x] W0-01-04 检查 proposed branch/ref/target collision；不创建 branch、目录或 sentinel。
- [x] W0-01-05 冻结设计、AGENTS、能力真值、生成器、服务、MAS 和相关测试入口的 hash。

**Stop conditions:** canonical dirty、HEAD/tree 漂移、额外 worktree、ref/path collision、功能目录意外成为 Git。

### Task 2：刷新 deterministic source manifest

**Files:**

- Read only: `paper2skills_common/git_provenance_manifest.py`
- Read only: `mas/tests/test_git_provenance_manifest.py`
- Create: `W0_ARTIFACT_ROOT/source-manifest/candidate/{migration-manifest.json,migration-review-queue.json}`
- Create: identical files under `determinism-verify/`

**Authorization:** W0-A local read-only plus local metadata evidence write；no source copy。

- [x] W0-02-01 先运行既有 manifest contract test；环境缺失时不安装依赖，记录 blocker。
- [x] W0-02-02 使用固定 canonical HEAD 和同一 timestamp，在一次执行中生成 candidate/verify 两份工件。
- [x] W0-02-03 将输出路径声明为 gate-owned artifacts，避免后续自扰动被误报为产品 source drift。
- [x] W0-02-04 对比 2026-08-23 frozen manifest，产生 `added / removed / changed / unchanged` exact delta。
- [x] W0-02-05 单独对账 tracked、current-only、canonical-only、generated、artifact、environment-only 和 sensitive-skipped 数量及 bytes。
- [x] W0-02-06 断言 sensitive 内容未读、绝对路径未写入、candidate/verify byte-identical。
- [x] W0-02-07 manifest 完成后重扫一次；允许的自扰动只能是本计划预声明的 W0 gate-owned docs/artifacts。

**Planned command shape:**

```bash
python3 -m paper2skills_common.git_provenance_manifest \
  --current-root "$P2S_FUNCTIONAL_ROOT" \
  --canonical-root "$P2S_CANONICAL_ROOT" \
  --expected-head "$P2S_CANONICAL_HEAD" \
  --generated-at "$P2S_W0_GENERATED_AT" \
  --output-dir artifacts/p0-open-capability-w0-source-capacity-2026-09-01/source-manifest/candidate \
  --output-dir artifacts/p0-open-capability-w0-source-capacity-2026-09-01/source-manifest/determinism-verify
```

**Acceptance:** current source universe 获得新鲜 hash-bound manifest，determinism 通过，promotion status 仍为 review-only。

### Task 3：编译 owner review queue

**Files:**

- Read only: fresh W0 source manifest
- Read only: prior B1 owner decisions and four-path delta decisions
- Create: `W0_ARTIFACT_ROOT/owner-decisions/w0-owner-review-queue.json`
- Create: `W0_ARTIFACT_ROOT/owner-decisions/w0-owner-review-queue.csv`
- Create: `W0_ARTIFACT_ROOT/owner-decisions/w0-owner-review-summary.md`

**Authorization:** W0-B review preparation only；no migration。

- [x] W0-03-01 对 prior decisions 做 exact path/hash/category/source-digest replay，只有完全匹配项才继承。
- [x] W0-03-02 对环境、生成输出、canonical-only 和 evidence-only 应用第 6.3 节固定策略。
- [x] W0-03-03 对 runtime、tests、config、active docs 和发布/安全脚本生成逐项或 hash-bound rule review rows。
- [x] W0-03-04 为每项记录 dependency batch、source/destination expectation、copy/rewrite/regenerate 策略、验证命令和 rollback unit。
- [x] W0-03-05 任何不被规则唯一覆盖的项标为 `defer`，不能用目录级 catch-all 吞掉。
- [x] W0-03-06 扫描 CSV formula injection、absolute path、raw content 和 sensitive field，要求零命中。

**Acceptance:** 所有 implementation-relevant paths 都有唯一 review row；此时仍不代表 owner 已裁决。

### Task 4：记录 owner decisions

**Files:**

- Create: `W0_ARTIFACT_ROOT/owner-decisions/w0-owner-decisions.json`
- Create: `W0_ARTIFACT_ROOT/owner-decisions/w0-owner-decisions.csv`
- Create: `W0_ARTIFACT_ROOT/owner-decisions/w0-owner-decision-summary.md`

**Authorization:** 用户已确认精确 `W0 owner decisions record-only` 门禁；授权文本 SHA-256 为 `bb627b6cca5faf4056929849e8ffbd876bb4144f44f0bdf898965858ab95b127`。只允许 decision metadata 写入，不允许执行裁决。

- [x] W0-04-01 用户确认或修改每个 rule group 和所有 exception rows。
- [x] W0-04-02 将用户指令 SHA、authorized scope SHA 和 owner route 写入 decision set。
- [x] W0-04-03 要求 implementation dependency closure 内 pending/defer 为 `0`。
- [x] W0-04-04 所有 copy、branch、commit、cleanup、Host 和 production flags 继续为 false。
- [x] W0-04-05 生成两份确定性工件并验证逐字节一致。

**Evidence:** `owner-decisions/w0-owner-decisions.json`、CSV、summary 及 determinism-verify 副本；decision set `p2s-open-w0-owner-decisions-69339fe8838a71d2`，5/5 rule groups、793/793 exact rows、10/10 prior defer 全部闭合，classified path coverage `35,270/35,270`，candidate/verify `3/3` byte-identical，所有执行和外部副作用 flags 为 false。

**Stop conditions:** 用户只批准摘要但 exact rule digest 漂移；运行依赖闭包仍有 defer；任何 decision 暗含删除 canonical 或改变许可证。

### Task 5：容量 freshness 与路线裁决

**Files:**

- Read only: 既有 capacity/lifecycle/archive receipts
- Read only: 数据卷与候选目标卷 metadata
- Create: `W0_ARTIFACT_ROOT/capacity/w0-capacity-preflight.json`

**Authorization:** 首轮 preflight 使用 W0-A read-only；2026-09-02 freshness/route decision 使用独立 W0-C1 授权，instruction SHA-256 为 `3713bf5b0c7b7262777579e1c54b77ee842bdefadefecbf9fe33c60e6e7c88b1`。任何 sentinel、cleanup、copy、delete、move、compress 或 mount 都是独立门禁。

- [x] W0-05-01 以相同设备连续采集五个 free-space 样本，固定 guard `9,320,754,996` bytes。
- [x] W0-05-02 重验 canonical/source/target identity，避免在错误卷或错误 target 上计算容量。
- [x] W0-05-03 只读发现外部卷；记录 mount、realpath、device、writable capability、symlink 和 free bytes，不创建 sentinel。
- [x] W0-05-04 若本地五个样本任一失败，计算 minimum shortfall 并保持 NO-GO。
- [x] W0-05-05 若外部卷可见，分别计算 external worktree 所需 guard 与 2026-07 archive policy；两条路线不得混为同一授权。（本轮 external physical disk 为 `0`，条件不成立。）
- [x] W0-05-06 若没有足量安全路线，停止；不执行第三轮扩大扫描，不降低 guard。

**Capacity decision rules:**

- 本地 target 只有 `5/5` 样本通过才能继续。
- 外部 target 必须是独立真实 mount、非 symlink、可写、容量充足并获 owner 明确选择。
- Copy-only archive 成功也不增加本地 free bytes；不能据此让本地 target 转绿。
- 2026-07 local source deletion 不在本计划授权内；此前“不删除本地 source”的边界继续有效。
- 任何 cache/session cleanup 都必须基于新的 exact allowlist、fresh guards 和独立授权。

**W0-C1 evidence:** `capacity/w0-capacity-route-decision.json`、summary 及 determinism-verify 副本；decision ID `p2s-open-w0-capacity-route-3713bf5b0c7b7262`，content SHA `1a7549e87a7381e4f2e8b7ec737cb8af3fe9a0f23b84355db83edc32da1d18b7`。Primary snapshot 本地 `0/5`，minimum shortfall `2,651,504,436` bytes；pre-receipt postcheck 仍为 `0/5`，minimum shortfall `2,756,046,644` bytes；两组 external physical disk count 均为 `0`。唯一推荐 external physical volume 路线已记录，capacity 仍未转绿。

### Task 6：独立容量治理门禁

**Files:** 由 Task 5 的唯一推荐路线与后续 exact owner selection 决定。

**Authorization:** 单独授权；不得由“继续 W0”推断。

- [x] W0-06-01 只推荐一条路线：提供或重新连接能被 macOS 识别的独立 external physical target volume；不推荐 cleanup/lifecycle mutation。
- [ ] W0-06-02 执行前重新绑定 path/inode/owner/device/symlink/open-process/allowlist hashes。
- [ ] W0-06-03 destructive route 最多一轮；失败后不得叠加第二批目标。
- [ ] W0-06-04 执行后用同一探针采集实际 APFS/free-space delta。
- [ ] W0-06-05 重跑五样本 guard；必须 `5/5` 通过并保留回滚/测试 reserve。
- [ ] W0-06-06 输出 L4 authorized-local receipt 或 fail-closed receipt；不创建 Git target。

**Acceptance:** 只有实际 free-space evidence 转绿，不能使用 theoretical reclaim。

### Task 7：冻结生产公开与 Host 基线

**Files:**

- Read only local: `playbook/build-report.json`
- Read only local: `paper2skills-services/capabilities.json`
- Create: `W0_ARTIFACT_ROOT/production-public-baseline/public-baseline.json`
- Create after separate Host authorization: `W0_ARTIFACT_ROOT/production-host-baseline/host-baseline.json`

**Authorization:** 公网 GET/HEAD 与 Host read-only 分开授权；本任务不执行 POST canary。

- [x] W0-07-01 对 `/`、`/build-report.json`、`/api/capabilities`、`/diagnostic.html`、`/agents.html`、`/chat.html`、`/pricing.html` 做两轮 GET/HEAD baseline。
- [x] W0-07-02 记录 status、redirect target、selected safe headers、body SHA-256 和 JSON structural fields；不保存 cookie/token。
- [x] W0-07-03 对账公开 build report 和 capability truth；UI 文案只作 observed evidence，不替代服务真值。
- [x] W0-07-04 不向 `/api/chat`、`/api/agent`、MAS、飞书、审批或写入端点发送 POST。
- [ ] W0-07-05 在获得 dedicated SSH read-only 授权后，只采集 active `skills.conf`、静态 build、service source、systemd 和 container identity 的 hash/status 聚合。
- [ ] W0-07-06 Host 探针不得读取环境变量值、key、`.env`、SQLite/Postgres 内容或用户数据。
- [ ] W0-07-07 开始和结束各采集一次 Host identity，确认 PID/start/hash 未因观察改变。

**Acceptance:** public 和 Host 两层 baseline 均有新鲜 L3 read-only evidence；任何一层缺失都不支持“生产版本已冻结”的完整声明。

### Task 8：目标位置与 Git target establishment

**Files:**

- Modify only after exact authorization: canonical Git refs and selected checkout/worktree state
- Create: `W0_ARTIFACT_ROOT/target-establishment/preflight.json`
- Create: `W0_ARTIFACT_ROOT/target-establishment/postcheck.json`

**Authorization:** 必须明确选择方案 A 或 B，并授权 exact branch/path；不含 source copy 或 commit。

- [ ] W0-08-01 重验 canonical exact/clean、source manifest、owner decision digest、capacity 5/5 和 production baseline bindings。
- [ ] W0-08-02 重验 branch/ref/target absence；任何 collision 均停止，不自动改名。
- [ ] W0-08-03 仅执行 owner 选择的一个 target-establishment 命令。
- [ ] W0-08-04 验证 target branch、HEAD、tree、status 和 worktree registry。
- [ ] W0-08-05 若即时 postcheck 失败且尚无 source copy/commit，按预先批准的非 force rollback 恢复；不得使用 `reset --hard`。
- [ ] W0-08-06 停止在 source copy 前，输出 L4 local Git side-effect receipt。

**Acceptance:** target 精确存在、基于固定 HEAD、clean、无 source copy；canonical main 和其他 worktree 未被意外修改。

### Task 9：hash-bound source promotion

**Files:** 仅 Task 4 decision set 中 `retain_current_candidate`、`rewrite_on_target` 和 `regenerate_on_target` 的 exact allowlist。

**Authorization:** source copy/rewrite 和 local commit 必须分别明确授权；不含 push/PR/deploy。

- [ ] W0-09-01 迁移前重算每个 source SHA、destination expectation 和 dependency wave。
- [ ] W0-09-02 按 governance → dependency/config → runtime → tests → active docs/content → regenerate 的顺序执行。
- [ ] W0-09-03 禁止 `rsync --delete`、目录级覆盖、环境复制和未裁决 canonical 删除。
- [ ] W0-09-04 每个原子单元使用 shadow file + atomic replace；写入后立即重算 hash。
- [ ] W0-09-05 每波运行定向测试；失败时只回滚当前原子单元，不继续叠 patch。
- [ ] W0-09-06 生成输出只能从 target 上已裁决的 source 重建，并做 determinism 比较。
- [ ] W0-09-07 commit 仅在用户另行明确授权后进行；使用本地原子 commits，不 push。
- [ ] W0-09-08 完成后生成 target manifest，与 owner decision set `100%` 对账。

**Stop conditions:** source hash drift、destination 非预期、测试连续两轮无改善、需要读取 secret、需要删除未授权路径、需要新增 dependency 或 lockfile 变更未裁决。

### Task 10：W0 验证与最终回执

**Files:**

- Create: `artifacts/p0-open-capability-w0-source-capacity-2026-09-01/receipt.md`
- Update: 本计划状态与 checklist
- Update: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`
- Update: `AGENTS.md`

- [ ] W0-10-01 校验 source manifest、owner decisions、capacity、production baseline、target 和 source-promotion 工件全部 digest。
- [ ] W0-10-02 运行 provenance focused tests、目标依赖测试、服务契约、MAS tests、全站 build 和 determinism 检查。
- [ ] W0-10-03 重跑商业/套餐词反向扫描仅作 baseline，不在 W0 修改业务文案。
- [ ] W0-10-04 确认 W1-W8 功能代码、Provider、DB、飞书和生产 mutation 均为 false。
- [ ] W0-10-05 只有全部退出条件满足时声明 `PASS_W0_SOURCE_BRANCH_CAPACITY_AND_BASELINE_READY`。
- [ ] W0-10-06 任一条件失败时写精确 NO-GO 和下一唯一门禁，不用部分通过覆盖 blocker。

## 10. 验证矩阵

| Surface | 最低验证 | 通过标准 | 失败结果 |
|---|---|---|---|
| Source manifest | 两次相同生成 + byte compare | paths/counts/hashes/digest exact | NO-GO source drift |
| Owner decisions | exact rule + exception reconciliation | dependency closure pending `0` | NO-GO owner decision |
| Sensitive boundary | schema/forbidden scan | content/path secret leakage `0` | 立即停止并隔离工件 |
| Capacity | 同设备连续 5 样本 | `5/5 >= 9,320,754,996` | NO-GO capacity |
| Target | branch/HEAD/tree/status/worktree | exact、clean、collision `0` | rollback target establishment |
| Source promotion | pre/post hashes + per-wave tests | decision set `100%`、tests pass | 回滚当前原子单元 |
| Public production | 两轮 GET/HEAD | status/hash/schema 可复现 | NO-GO public baseline |
| Host production | start/end read-only snapshot | hashes/identity unchanged | NO-GO Host baseline |
| Local build | 两次 build + artifact compare | build success、关键输出一致 | NO-GO W0 completion |

建议的 focused test 起点：

```bash
python3 -m pytest -q \
  mas/tests/test_git_provenance_manifest.py \
  mas/tests/test_git_provenance_b1_review.py \
  mas/tests/test_git_provenance_b1_owner_decisions.py
```

如果当前冻结环境没有 pytest/Pyright 或锁定依赖，不在 W0 中临时安装；记录环境 blocker，并在容量与依赖门禁中解决。

## 11. W0 完成标准

必须同时满足以下条件，才可进入 W1：

- [x] 功能目录与 canonical 的新鲜 source manifest 已生成并通过 determinism。
- [x] 所有 W1 dependency closure 路径已有 exact owner decision，pending/defer 为 `0`。
- [ ] 唯一 implementation target 已由 owner 选择并建立。
- [ ] 已批准来源已提升到 target，target manifest 与 decision set 完整对账。
- [ ] target 上本地契约测试、服务测试、MAS tests、build 和 determinism 通过。
- [ ] 固定容量 guard 连续五个样本通过，并保留测试/回滚 reserve。
- [ ] 生产 public 和 Host read-only baseline 均已冻结，观察前后无漂移。
- [ ] W0 期间没有 Provider、飞书、数据库、真实发送、生产 mutation、push 或部署。
- [ ] 最终 receipt 明确列出事实、推断、不确定项、证据等级和下一门禁。

只完成 source review、只创建 branch、只释放空间或只获取生产快照，都不能单独称为 W0 完成。

## 12. 回滚边界

- W0-A/B 的本地工件可通过保留其 receipt 并停止后续动作回滚流程，不删除历史证据。
- 容量治理的回滚方式取决于 owner 选择的 exact route；不可恢复删除不得与其他门禁合并。
- Target establishment 在没有 source copy/commit 时只能使用预先授权的非 force removal/switch-back；禁止 `git reset --hard`。
- Source promotion 使用原子单元和本地 commits；失败优先 `git revert`，不重写历史。
- W0 不修改生产，因此没有生产 rollback 动作；若观察发现生产漂移，只记录并停止。

## 13. 本计划明确不做

- 不开发或开放 Chat、Agent、MAS、Skill API、登录、Postgres、飞书或真实操作。
- 不修改 `capabilities.json`、生成器、服务、MAS、Nginx、systemd 或数据库。
- 不清理、删除、移动、压缩 Codex sessions/state、缓存、项目或用户数据。
- 不恢复或扩大此前 copy-only external archive 的授权。
- 不创建 branch/worktree/ref，不复制来源，不 commit、push 或创建 PR。
- 不访问生产 Host，不发送 POST canary，不调用模型 Provider，不触发飞书。
- 不改变许可证，不把免费使用描述为开源或再分发授权。
- 不把 L0 计划、L2 本地 fixture 或 L3 只读观察表述为能力已经开放或生产可部署。

## 14. 下一次建议授权文本

Owner decisions 与 W0-C1 route decision 已完成，但容量仍为 `0/5`，macOS 当前未发现 external physical disk，target、Host、source promotion 均未授权。请先让目标外部物理卷在 `diskutil` 与 mount surface 中可见，并提供 exact mount path；下一门禁只做该卷的 preflight，不创建 Git target：

`外部卷已在 macOS 中可见。授权执行 W0-C2 external-worktree volume preflight，exact mount path 为 <由 owner 填写>：刷新该卷 metadata、连续 5 次容量样本、真实 mount/symlink/device/owner/filesystem 与 target collision，并创建后立即删除一个 bounded writable sentinel；允许写入本项目 preflight evidence；不授权 branch/worktree/ref、source copy、cleanup、source delete、move、archive、Host、数据库、commit、Provider、飞书或部署。`

只有 owner 提供 exact mount path 并独立授权该 bounded sentinel 后，才可执行 W0-C2；W0-C1 不自动授权任何外部卷写入、清理、复制或 target creation。
