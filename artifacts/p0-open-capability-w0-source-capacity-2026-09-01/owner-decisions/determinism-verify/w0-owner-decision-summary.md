# W0 Owner Decision Summary — 2026-09-02

## 结论

- Gate result: `PASS_L2_LOCAL_W0_OWNER_DECISIONS_RECORDED`
- Wider state: `NO_GO_W0_PENDING_CAPACITY_ROUTE_GIT_TARGET_SOURCE_PROMOTION_AND_HOST_BASELINE`
- Decision set: `p2s-open-w0-owner-decisions-69339fe8838a71d2`
- Evidence grade: `L2-local-owner-authorized-metadata-only`
- Frozen review queue SHA-256: `62da8af44a962ee257537d0acb53a42172e707da26c6c45f7d5bc5b012ca49a9`
- Owner route: `project_owner`
- Classified path coverage: `35270/35270`
- Pending rule groups / exact rows / defer paths: `0 / 0 / 0`
- Execution authorized: `false`

本文件只记录来源裁决，不执行任何裁决。`retain`、`rewrite`、`regenerate`、`exclude` 或 `preserve` 均不表示文件已经复制、改写、生成、删除、移动或归档。

## 5 个 rule groups

| Rule | Paths | Path-set SHA-256 | Owner decision |
|---|---:|---|---|
| `W0-RULE-ENVIRONMENT` | 27436 | `0669eb106711c6810beff13a138aa584d65a808af609d232ef2114a95ed85da0` | `exclude_environment` |
| `W0-RULE-SAME` | 3367 | `81aae5c6ae1c1b2e20f0598d23f145c5312100ff2cab7667ee6f0ab0de8a0f05` | `no_action` |
| `W0-RULE-CANONICAL-ONLY` | 1521 | `2e978a1acadfb4470401269a82fb2effe39715c056d453047302206b09a3589f` | `retain_canonical` |
| `W0-RULE-GENERATED` | 1557 | `84f201ffc5328f1a919cca918b397df8de5eacce26af151dd593b4da5a9a69eb` | `regenerate_on_target` |
| `W0-RULE-EVIDENCE` | 596 | `34893a4625bdf1546f50ac0ea73fe65bccccfe39c7d3861d4bd919f2e838dc74` | `preserve_evidence_outside_target` |

## 10 个 defer 路径逐项裁决

| Path | Prior recommendation | Owner decision | Evidence reason codes |
|---|---|---|---|
| `paper2skills-services/capabilities.json` | `defer` | `retain_current_candidate` | `current_capability_truth_required_for_pre_w1_baseline`, `w1_schema_rewrite_is_future_implementation_not_authorized_here`, `w0a_public_and_local_capability_statuses_matched` |
| `paper2skills-services/deploy/p0-6c-identity.conf` | `defer` | `preserve_evidence_outside_target` | `historical_identity_gate_snapshot`, `no_active_runtime_reference_found_in_repository_search`, `host_truth_requires_separate_w0f_authorization` |
| `paper2skills-services/deploy/p0-6i-b4-identity.conf` | `defer` | `preserve_evidence_outside_target` | `historical_identity_gate_snapshot`, `no_active_runtime_reference_found_in_repository_search`, `host_truth_requires_separate_w0f_authorization` |
| `paper2skills-services/deploy/p0_6i_b3_stage/nginx.stage.conf` | `defer` | `preserve_evidence_outside_target` | `historical_stage_nginx_gate_snapshot`, `no_active_runtime_reference_found_in_repository_search`, `host_truth_requires_separate_w0f_authorization` |
| `paper2skills-services/deploy/p0_6i_b4_stage/nginx.stage.conf` | `defer` | `preserve_evidence_outside_target` | `historical_stage_nginx_gate_snapshot`, `no_active_runtime_reference_found_in_repository_search`, `host_truth_requires_separate_w0f_authorization` |
| `paper2skills-services/deploy/p0_6i_b5_live/nginx-identity-diagnostic.conf` | `defer` | `preserve_evidence_outside_target` | `historical_identity_diagnostic_snapshot`, `no_active_runtime_reference_found_in_repository_search`, `host_truth_requires_separate_w0f_authorization` |
| `paper2skills-services/deploy/p0_6i_b5_live/p0-6i-b5-identity.conf` | `defer` | `preserve_evidence_outside_target` | `historical_identity_canary_gate_snapshot`, `no_active_runtime_reference_found_in_repository_search`, `host_truth_requires_separate_w0f_authorization` |
| `paper2skills-services/deploy/p0_6i_b6_live/portal-rollback-context/Dockerfile` | `defer` | `preserve_evidence_outside_target` | `historical_portal_rollback_gate_snapshot`, `no_active_runtime_reference_found_in_repository_search`, `host_truth_requires_separate_w0f_authorization` |
| `paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1-relation-label-overlay-r2c.json` | `defer` | `retain_current_candidate` | `active_skill_graph_evaluation_input`, `release_preflight_hash_bound`, `retain_with_l2_evidence_label` |
| `paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json` | `defer` | `retain_current_candidate` | `active_pre_registered_skill_graph_fixture`, `release_preflight_hash_bound`, `retain_with_l2_fixture_label` |

裁决依据：`capabilities.json` 是 W1 前当前能力真值，应先保留为可复现基线；7 个 identity/Nginx/rollback 文件仅发现历史 gate/receipt 引用，未发现 active runtime 引用，且 Host 真值仍需 W0-F 独立授权，因此保留在 target 外的 evidence 边界；2 个 Skill Graph suite 文件仍被本地评测、release preflight 和 Skill 操作说明精确引用，按 L2 fixture/evidence 标签保留。

## 决策统计

- Exact rows: `793`。
- Exact decisions: `{"preserve_evidence_outside_target": 7, "regenerate_on_target": 1, "retain_current_candidate": 774, "rewrite_on_target": 11}`。
- Rule-group path decisions: `{"exclude_environment": 27436, "no_action": 3367, "preserve_evidence_outside_target": 596, "regenerate_on_target": 1557, "retain_canonical": 1521}`。
- Overall path decisions: `{"exclude_environment": 27436, "no_action": 3367, "preserve_evidence_outside_target": 603, "regenerate_on_target": 1558, "retain_canonical": 1521, "retain_current_candidate": 774, "rewrite_on_target": 11}`。
- 783 条非 defer exact rows 按冻结 recommendation 确认；10 条 defer 通过本轮只读证据逐项裁决。

## 新鲜性与边界

- Review queue 文件与内部 content digest 均未漂移。
- 793 条 exact rows 中，792 条 current SHA 当前精确匹配；唯一差异是本 W0 计划在 W0-A 后按授权更新，已标记为 gate-owned metadata drift。任何未来 source promotion 仍须逐路径重算 SHA。
- Functional root 仍非 Git；canonical 仍为干净固定 HEAD/tree。
- Source copy、Git target、Host、数据库、cleanup、archive、commit、Provider、飞书、部署和 production mutation 均为 `false`。

## 事实 / 推断 / 未验证项

### 已确认事实

- 5/5 rule groups 已按 exact rule ID、path count 和 path-set SHA 确认。
- 793/793 exact rows 已记录 owner decision。
- 10/10 prior defer rows 已取得非 defer 决策。
- Frozen W0-A classified paths 的 decision coverage 为 100%。

### 合理推断

- 把历史 identity/Nginx/rollback gate 文件作为 target 外证据保留，比将其误当成新平台 active deployment source 更符合当前 W0 边界。
- 保留当前 capability truth 和两份 graph fixture，可让未来 target 在进入 W1 前重现现有行为与 L2 评测基线。

### 未验证项

- 未执行任何裁决，target 上是否能复制、重写、重新生成并通过测试仍未知。
- Host active config 与这些历史 gate 文件的关系仍未知；需要独立 W0-F Host read-only baseline。
- 容量 guard 仍未转绿，Git target 尚未选择或创建。

## 下一独立门禁

`W0-C capacity route decision and freshness gate`。该门禁仍需单独授权，不得由本 decision receipt 自动推进。
