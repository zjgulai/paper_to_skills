# Open Capability Platform W0-A Execution Receipt — 2026-09-02

## 结论

- Gate result: `PASS_W0A_READONLY_BASELINES_MANIFEST_AND_OWNER_REVIEW_QUEUE_ASSESSED`
- Wider state: `NO_GO_W0_PENDING_OWNER_DECISIONS_CAPACITY_ROUTE_AND_HOST_BASELINE`
- Evidence grade: `L3-production-public-read-only + L2-local-read-only-metadata`
- Authorization binding SHA-256: `9c9490e5b9b687d1af4703f74862344f4637ae4f57ac4ac61222f9f6ad3c4f81`
- Owner decisions recorded: `0`
- Host / database / cleanup / archive / branch / worktree / source copy / commit / Provider / Feishu / deploy: `false`
- Production mutation: `false`

W0-A 已按精确授权完成。本回执只证明本地与公网只读基线、source manifest、owner review queue 和容量现状已被评估并写入 metadata-only evidence；不证明 W0 全部完成，也不授权后续 owner decision、容量治理、Git target、Host 检查、实现或部署。

## 已确认事实

### 1. 本地与 Git 基线

- `FUNCTIONAL_ROOT` 仍不是 Git repository。
- `CANONICAL_ROOT` 仍为干净 `main`，HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`，tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`，upstream label `origin/main`，worktree count `1`，submodule rows `0`。
- Proposed topic branch `codex/open-capability-platform-20260901` 的 local/remote refs 均不存在；implementation target 尚未选择或创建。
- 已批准设计仍为 `design_approved`；设计和 W0 计划中的 mutation authorizations 保持 false。
- `baseline.json` 固定了 34 个必读输入与实现/测试入口的 SHA-256；没有读取 `.env`、credentials 或数据库内容。

### 2. Source manifest

- Manifest：`35,270` union/classified paths，current files/symlinks `33,749`，canonical tracked blobs `6,086`。
- Status counts：`29,184 current_only / 1,181 different / 1,521 canonical_only / 3,367 same / 17 content_skipped`。
- Review queue：`2,946` entries；batch counts 为 `58 / 73 / 70 / 582 / 606 / 1,557`（B1-B6）。
- Candidate 与 determinism-verify 的 `migration-manifest.json`、`migration-review-queue.json` 为 `2/2` byte-identical；编译器在写入前完成两次内存构建一致性检查。
- 相对 2026-08-23 frozen review queue：`98 added / 0 removed / 2 changed / 2,846 unchanged`。两项 changed paths 为 `AGENTS.md` 和 `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`。
- Logical metadata bytes：current `3,496,815,475`，canonical `2,488,044,931`；这些是 `lstat` logical bytes，不是 APFS reclaim 或容量因果证据。
- Sensitive content read、source copy、Git mutation、production access 均为 false。

### 3. Owner review queue

- 全部 `35,270` classified paths 已覆盖，uncovered `0`。
- 生成 `793` 条 exact review rows 与 `5` 个 hash-bound rule groups。
- Fixed rule groups：environment `27,436`、same/no-action `3,367`、canonical-only `1,521`、generated/regenerate `1,557`、evidence/preserve `596`。
- 60 条旧裁决满足 exact path、current/canonical SHA、category、status、batch/subsystem、source item digest 与 source artifact digest 条件，因此只作为 W0 recommendation replay；没有自动继承 owner decision。
- Recommendation counts：`771 retain_current_candidate / 11 rewrite_on_target / 1 regenerate_on_target / 10 defer`。
- 10 个 `defer` 路径为：
  - `paper2skills-services/capabilities.json`
  - `paper2skills-services/deploy/p0-6c-identity.conf`
  - `paper2skills-services/deploy/p0-6i-b4-identity.conf`
  - `paper2skills-services/deploy/p0_6i_b3_stage/nginx.stage.conf`
  - `paper2skills-services/deploy/p0_6i_b4_stage/nginx.stage.conf`
  - `paper2skills-services/deploy/p0_6i_b5_live/nginx-identity-diagnostic.conf`
  - `paper2skills-services/deploy/p0_6i_b5_live/p0-6i-b5-identity.conf`
  - `paper2skills-services/deploy/p0_6i_b6_live/portal-rollback-context/Dockerfile`
  - `paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1-relation-label-overlay-r2c.json`
  - `paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json`
- CSV formula injection、absolute path、raw content、diff hunk 与 sensitive environment row scans 均为零命中；所有 owner decision 为 null，所有 execution flags 为 false。

### 4. 容量与外部卷

- 固定 guard：`9,320,754,996` bytes。
- 连续五个相同设备样本：`0/5` 通过；minimum free `7,399,641,088` bytes，minimum shortfall `1,921,113,908` bytes。
- `/Volumes` 只有 1 个脱敏入口；`diskutil external physical` count `0`。
- Eligible external worktree volume `0`；eligible 2026-07 archive volume `0`。
- 没有创建 writable sentinel，没有执行 cleanup/archive，也没有降低 guard 或扩大第三轮扫描。

### 5. 公网只读生产基线

- Allowlist：`/`、`/build-report.json`、`/api/capabilities`、`/diagnostic.html`、`/agents.html`、`/chat.html`、`/pricing.html`。
- 两轮共 `14 GET + 14 HEAD`；7 个 endpoint view 全部跨轮稳定，POST count `0`。
- 所有 GET 为 `200`；除 `/api/capabilities` 的 HEAD 稳定返回 `405 Method Not Allowed` 外，其余 HEAD 为 `200`。该 405 被记录为 method capability，不覆盖 GET `200` 的成功基线。
- Public build report：`1,373 Skills / 25 domains / 15,337 edges`，`generated_at=2026-08-14T10:53:36`。
- Public `/api/capabilities` 为 visitor、13 capabilities；其 status 与本地 `paper2skills-services/capabilities.json` 差异为 `0`。
- 公网页面仍出现企业试点/商业分层文案；Agent catalog 显示 26 个能力定义、0 个在线执行入口，Chat 可见页面没有启用的发送/提交/运行/分析按钮。
- 这证明当前生产仍是旧能力/文案基线，不证明已完成去商业化开放。

## 验证与偏差记录

- `python3 -m pytest -q mas/tests/test_git_provenance_manifest.py` 未成功运行，原始错误：`/opt/homebrew/opt/python@3.12/bin/python3.12: No module named pytest`。按本门禁没有安装依赖，因此不得声称 pytest contract 通过。
- 替代的新鲜证据：真实全量 manifest CLI 成功；编译器双次内存结果一致；candidate/verify `2/2` byte-identical；20 项结构/边界验证全部通过；canonical 终检 exact/clean。
- Source delta 首次对账把 manifest 写出的 4 个 declared output files误纳入原始 snapshot，因 status reconciliation 失败且未写工件；修正为只排除这 4 个精确 post-snapshot outputs 后通过。
- Owner queue 首次 forbidden scan 将边界字段 `diff_hunks_emitted` 误判为 payload，未写工件；缩窄为实际禁用字段后通过。
- Public baseline 初始分类器把稳定的 API HEAD 405 视为全局 transport failure；在冻结的 28 个响应上更正 method-specific 规则，没有新增 HTTP 请求。
- Pre-receipt postwrite rescan：`10 added / 0 removed / 1 changed`，全部是预声明 W0 artifact paths与本 W0 plan；full current pathset reconstruction 与原 manifest 完全一致，unexpected drift `0`。

## 合理推断

- 当前 W0 的直接 blocker 是 owner decisions 未记录、容量 guard 失败且没有合格外部卷、Host read-only baseline 未授权，而不是 public endpoint 不可达。
- 公网商业/试点文案和 Agent/Chat 不可用状态与已批准开放平台设计存在明确 implementation delta；只有未来实现、测试、Host baseline 与独立 deploy gate 才能消除。
- 60 条 prior exact matches 可降低 owner review 成本，但不能替代本轮 owner 确认。

## 未验证项

- 10 个 defer 路径应 retain、rewrite、regenerate 或 exclude 的 owner 决策。
- 其余 783 条 exact rows 与 5 个 rule groups 的 owner 确认。
- 能让固定容量 guard 稳定 `5/5` 通过的安全路线。
- Host 上 active static package、`skills.conf`、service/systemd/container identity；本轮没有 SSH/Host 授权。
- `/api/chat`、`/api/agent`、MAS、飞书、审批和写入端点的 POST 行为；本轮明确禁止 canary。
- 任一 W1-W8 实现、本地完整测试、branch/worktree、source promotion、commit 或生产部署。

## Artifact index

| Artifact | SHA-256 |
|---|---|
| `source-manifest/baseline.json` | `8bd9eb11bcb4881b0d0d10d823cc1c9e3079b885b011119f50d95ea2b6248818` |
| `source-manifest/candidate/migration-manifest.json` | `225c68969ade42905cf063a194bbbacec23b5865dc7728d63095ad39117c5098` |
| `source-manifest/candidate/migration-review-queue.json` | `bafbf5a2424e12d526f53f56028aefd199a2ae684245504429aef19981c01b7b` |
| `source-manifest/w0-source-delta-analysis.json` | `5c80f4ef6c911e3b6ffbce31bde47de0dfacb6435c44efd4e5ed0db832ed863f` |
| `source-manifest/postwrite-self-perturbation.json` | `46c805c6f30a86579a138107b91ea3c58190002c84e698c0ac01928865982a1e` |
| `owner-decisions/w0-owner-review-queue.json` | `62da8af44a962ee257537d0acb53a42172e707da26c6c45f7d5bc5b012ca49a9` |
| `owner-decisions/w0-owner-review-queue.csv` | `2702f4339b254fa40f0cb8e661aadd1a44ebfdd6a70d8d023fa5efa98ca2085c` |
| `owner-decisions/w0-owner-review-summary.md` | `070646f404c45e63e64403a5c8ff3ad41a5d9f6dc1589dd658e2d309fb8c694c` |
| `capacity/w0-capacity-preflight.json` | `bf11259081e07b8dccd50aa5e6765d54d51e6644ba359f5ab4b2f42e5d679eb2` |
| `production-public-baseline/public-baseline.json` | `b24b13bfd5dcd0c8f7989c04a159dc98e045542d049fc07da9d3c25dde5b2288` |
| W0 plan after W0-02-07 completion | `fa3f173c96e737c2bc052aeea71cfbacc5f6d1914fc39184484e08903748aa24` |

## 下一门禁

W0 尚未完成。下一步必须单独裁决，不能由本回执自动推进：

1. `W0 owner decisions record-only`：确认或修改 5 个 rule groups、793 条 exact rows，重点先处理 10 个 defer；仍不复制 source、不创建 Git target。
2. `W0 capacity route`：提供合格外部卷，或另行授权一条精确、hash-bound 的容量治理路线；仍不得与 owner decision、Git target 或 source promotion 合并授权。
3. Host read-only baseline 保持独立、未授权。

只有 owner decisions 完整、容量 guard `5/5`、目标位置获得明确选择、Git target 与 source promotion 分别获授权、Host baseline 冻结并完成本地验证后，才可能声明 W0 完成。
