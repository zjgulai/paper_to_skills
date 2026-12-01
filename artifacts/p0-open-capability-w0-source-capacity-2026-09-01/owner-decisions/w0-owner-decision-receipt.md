# Open Capability Platform W0 Owner Decisions Record-Only Receipt — 2026-09-02

## 结论

- Gate result: `PASS_L2_LOCAL_W0_OWNER_DECISIONS_RECORDED`
- Wider state: `NO_GO_W0_PENDING_CAPACITY_ROUTE_GIT_TARGET_SOURCE_PROMOTION_AND_HOST_BASELINE`
- Decision set: `p2s-open-w0-owner-decisions-69339fe8838a71d2`
- Decision content SHA-256: `778f670166287b8ce19a09b7043a48c5441ff2b9f7d02977a6a2ef76c481eced`
- Evidence grade: `L2-local-owner-authorized-metadata-only`
- Owner route: `project_owner`
- Authorization text SHA-256: `bb627b6cca5faf4056929849e8ffbd876bb4144f44f0bdf898965858ab95b127`
- Authorized-scope SHA-256: `a65502bac0f1b2f1bcfbbf775b10e1a383173aeac52e67281344e98f3327e1c3`
- Decision coverage: `35,270/35,270`
- Pending rule groups / exact rows / defer paths: `0 / 0 / 0`

本门禁只记录 owner decisions，不执行这些 decisions。`retain_current_candidate`、`rewrite_on_target`、`regenerate_on_target`、`exclude_environment`、`retain_canonical`、`preserve_evidence_outside_target` 和 `no_action` 都是未来 source-promotion 行为的约束，不是已发生的复制、改写、生成、删除、移动或归档。

## 授权与 source binding

- Frozen review queue file SHA-256：`62da8af44a962ee257537d0acb53a42172e707da26c6c45f7d5bc5b012ca49a9`。
- Frozen review queue content SHA-256：`386e1d848a8396734ecebc4c78c5c24a0ba9942f6ebec3b18d32fe536c8167ce`。
- W0-A receipt SHA-256：`8410906183e28b5803abc8360715792e5424c13207f8500e8bcdc8c9df6bdab6`。
- Canonical Git 仍为干净 `main`，HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`，tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`。
- Functional root 仍不是 Git repository；proposed local/remote target refs 均不存在。
- 用户授权被解释为：确认 5 个冻结 rule groups；接受 783 条非 defer exact recommendations；授权 Codex 基于本地只读证据逐项裁决 10 条 defer；不授予任何执行权限。

## 5 个 rule group decisions

| Rule | Paths | Path-set SHA-256 | Owner decision |
|---|---:|---|---|
| `W0-RULE-ENVIRONMENT` | 27,436 | `0669eb106711c6810beff13a138aa584d65a808af609d232ef2114a95ed85da0` | `exclude_environment` |
| `W0-RULE-SAME` | 3,367 | `81aae5c6ae1c1b2e20f0598d23f145c5312100ff2cab7667ee6f0ab0de8a0f05` | `no_action` |
| `W0-RULE-CANONICAL-ONLY` | 1,521 | `2e978a1acadfb4470401269a82fb2effe39715c056d453047302206b09a3589f` | `retain_canonical` |
| `W0-RULE-GENERATED` | 1,557 | `84f201ffc5328f1a919cca918b397df8de5eacce26af151dd593b4da5a9a69eb` | `regenerate_on_target` |
| `W0-RULE-EVIDENCE` | 596 | `34893a4625bdf1546f50ac0ea73fe65bccccfe39c7d3861d4bd919f2e838dc74` | `preserve_evidence_outside_target` |

5 个 decision 均与冻结的 proposed policy 完全一致，且 `execution_authorized=false`。

## 10 个 defer 路径逐项裁决

| Path | Decision | 证据依据 |
|---|---|---|
| `paper2skills-services/capabilities.json` | `retain_current_candidate` | 当前 W1 前能力真值；W0-A public/local 状态一致；W1 schema 重写不属于本门禁 |
| `paper2skills-services/deploy/p0-6c-identity.conf` | `preserve_evidence_outside_target` | 历史 identity gate snapshot；仓库精确引用仅见 gate/receipt；Host 真值未检查 |
| `paper2skills-services/deploy/p0-6i-b4-identity.conf` | `preserve_evidence_outside_target` | 历史 identity gate snapshot；仓库精确引用仅见 gate/receipt；Host 真值未检查 |
| `paper2skills-services/deploy/p0_6i_b3_stage/nginx.stage.conf` | `preserve_evidence_outside_target` | 历史 stage Nginx snapshot；未发现 active runtime 精确引用；Host 真值未检查 |
| `paper2skills-services/deploy/p0_6i_b4_stage/nginx.stage.conf` | `preserve_evidence_outside_target` | 历史 stage Nginx snapshot；未发现 active runtime 精确引用；Host 真值未检查 |
| `paper2skills-services/deploy/p0_6i_b5_live/nginx-identity-diagnostic.conf` | `preserve_evidence_outside_target` | 历史 identity diagnostic snapshot；未发现 active runtime 精确引用；Host 真值未检查 |
| `paper2skills-services/deploy/p0_6i_b5_live/p0-6i-b5-identity.conf` | `preserve_evidence_outside_target` | 历史 identity canary snapshot；未发现 active runtime 精确引用；Host 真值未检查 |
| `paper2skills-services/deploy/p0_6i_b6_live/portal-rollback-context/Dockerfile` | `preserve_evidence_outside_target` | 历史 Portal rollback gate snapshot；未发现 active runtime 精确引用；Host 真值未检查 |
| `paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1-relation-label-overlay-r2c.json` | `retain_current_candidate` | 当前 Skill Graph L2 evaluation input；被 release preflight 和 Skill 操作说明 hash-bound 引用 |
| `paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json` | `retain_current_candidate` | 当前 pre-registered L2 fixture；被测试、release preflight 和 Skill 操作说明引用 |

这 10 个 source SHA 在记录 decision 前全部与 frozen review queue 精确匹配。7 个 deployment snapshots 的裁决只表示未来不把它们当作 implementation target 的 active source；原文件当前仍在原位置，未删除、未移动、未归档。

## 全量 decision reconciliation

- 793 条 exact rows：`774 retain_current_candidate / 11 rewrite_on_target / 1 regenerate_on_target / 7 preserve_evidence_outside_target`。
- 10 条 prior defer：`3 retain_current_candidate / 7 preserve_evidence_outside_target`。
- 5 个 rule groups 覆盖 34,477 条路径；793 条 exact decisions 覆盖其余路径。
- Overall path decisions：`27,436 exclude_environment / 3,367 no_action / 1,521 retain_canonical / 1,558 regenerate_on_target / 603 preserve_evidence_outside_target / 774 retain_current_candidate / 11 rewrite_on_target`。
- Implementation dependency closure pending：`0`；defer：`0`。

## 验证结果

- Candidate 与 determinism-verify 的 JSON、CSV、summary 为 `3/3` byte-identical。
- Decision JSON internal content digest 验证通过。
- Rule-group reconciliation：`5/5`。
- Exact-row reconciliation：`793/793`。
- Defer resolution：`10/10`。
- CSV reconciliation：`798` rows，formula-injection scan `0`。
- Absolute local path、source-content payload、diff-hunk payload 和敏感值字段扫描 `0`。
- 除 `decision_metadata_written=true` 外，decision document 中全部 mutation/外部副作用 flags 为 false。
- Pre-receipt self-perturbation：相对 frozen W0-A queue 为 `18 added / 1 changed / 0 removed`；18 个 added 全是 W0-A/W0 decision evidence，唯一 changed 是 W0 plan metadata，unexpected `0`。
- W0 plan 当前 SHA-256：`db3232c759342506ac5c3b865413ba92925d1389073c1a36094090b6adc5399b`。

系统 Python 的 focused pytest 仍未运行，错误原因保持为 `No module named pytest`；按 metadata artifact 的路径最小化规则，本回执不重复写入解释器绝对路径。本门禁没有安装依赖。JSON/CSV/summary 的确定性、digest、schema、reconciliation 和 boundary checks 使用系统 Python 标准库独立执行并全部通过；这不得表述为 pytest contract 已通过。

## 工件 SHA-256

| Artifact | SHA-256 |
|---|---|
| `owner-decisions/w0-owner-decisions.json` | `f441b23af30403090c1c2c9d55280a4404a257b2b59ba25981a0155aaa464866` |
| `owner-decisions/w0-owner-decisions.csv` | `6c0f73a1c53d4a4feaa2ee22d40b79de16926b6be2e113290398b67ad95764a3` |
| `owner-decisions/w0-owner-decision-summary.md` | `715f3598956a8dd68791d245c8085d8059fc2120393eca51c96a1420a6d69074` |
| `owner-decisions/determinism-verify/w0-owner-decisions.json` | `f441b23af30403090c1c2c9d55280a4404a257b2b59ba25981a0155aaa464866` |
| `owner-decisions/determinism-verify/w0-owner-decisions.csv` | `6c0f73a1c53d4a4feaa2ee22d40b79de16926b6be2e113290398b67ad95764a3` |
| `owner-decisions/determinism-verify/w0-owner-decision-summary.md` | `715f3598956a8dd68791d245c8085d8059fc2120393eca51c96a1420a6d69074` |

## 已确认事实 / 合理推断 / 未验证项

### 已确认事实

- Frozen W0-A review queue 未被修改，5/5 rule groups、793/793 exact rows 和 10/10 prior defer 均有 owner decision。
- Frozen classified path decision coverage 为 100%，pending/defer 为 0。
- 只有 decision evidence 与 W0 plan metadata 被写入；Canonical Git 与全部非 gate-owned source files 保持未修改。
- Source copy、Git target、Host、数据库、cleanup、archive、commit、Provider、飞书、部署和 production mutation 均未执行。

### 合理推断

- 将 7 个历史 identity/Nginx/rollback snapshot 保留在 implementation target 外，可降低把历史 gate 候选误当作新平台 active deployment source 的风险。
- 保留当前 capability truth 和两份 graph fixtures，可在 W1 开始前重现现有能力契约和 L2 评测基线。

### 未验证项

- 未执行任何 owner decision；未来 source promotion 是否成功及 target 测试是否通过仍未知。
- Host active config 是否与 7 个历史 snapshots 有任何关系仍未知；本门禁没有 Host 授权。
- 容量 guard 仍是最近 W0-A 的 `0/5`，Git target 尚未选择或创建。
- W0-F Host baseline、W0-D/E Git target/source promotion 和 W1-W8 均未授权。

## 下一独立门禁

下一建议门禁是 `W0-C capacity route read-only decision gate`：只刷新本地与已挂载外部卷的 metadata-only 容量、设备和路径基线并形成唯一推荐路线。它仍需独立授权，不包含 cleanup、delete、move、archive、source copy、Git target、Host、数据库、commit、Provider、飞书或部署。
