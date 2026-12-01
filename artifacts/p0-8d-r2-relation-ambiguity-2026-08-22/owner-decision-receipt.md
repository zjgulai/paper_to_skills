# P0-8D-R2-B Owner Decisions 本地回执

执行日期：2026-08-22  
R2-B 决策记录门禁：`PASS_L2_LOCAL_OWNER_DECISIONS_RECORDED`  
R2 relation remediation：`NOT_EXECUTED_NOT_AUTHORIZED`  
完整 P0-8D：`NO_GO_L2_LOCAL_SHADOW`  
P0-8D-R3 / P0-8E：`NOT_EXECUTED_NOT_AUTHORIZED`

## 1. 结论

项目业务 owner 已在当前 Codex task 明确确认 R2-B 分析回执中的三项推荐：三项 canonical direction 均为各自 `source -> target`，canonical relation type 均为 `extension`，并同意按分析回执记录 decision 与 owner route。

三项决定已写入独立机器真值 `skill-graph-relation-owner-decisions.json` 和可审阅镜像 CSV。Fail-closed 对账结果为 3/3 `review_id`、`case_id`、端点、允许 decision、owner route 完全匹配原 R2-A queue；pending owner decision 为 0。因此 **P0-8D-R2-B 可以关闭**。

这不等于关系已修复。原 queue、parser、Runtime Graph、Skill 卡与冻结 suite 均未修改；正式语义关系错误率仍沿用最后一次 R1 的 `0.250000`。R2 remediation、R3、P0-8E 和生产动作均未执行且未授权，完整 P0-8D 继续 `NO_GO_L2_LOCAL_SHADOW`。

## 2. Owner 决策

| Review ID | Decision | Canonical direction | Canonical type | Owner route |
|---|---|---|---|---|
| `p2s-sg-relation-review-5cb459f1e31c693e` | `confirm_existing_relation_and_correct_label` | Demand Quantile → Safety Stock | `extension` | `03-时间序列` 主审，`04-供应链` 会审 |
| `p2s-sg-relation-review-e7bc4c5831cfa941` | `select_canonical_relation_in_separate_remediation_gate` | Identified Bayesian MMM → DARA Optimizer | `extension` | `15-营销投放分析` 主审 |
| `p2s-sg-relation-review-1f56cb134f4a0b8d` | `select_canonical_relation_in_separate_remediation_gate` | Auto Tagging → Tag Quality KPI | `extension` | `24-标签工程` 主审 |

Owner 确认文本仅保存 SHA-256，不记录未提供的个人身份：

- approver role：`project_business_owner`
- confirmation SHA-256：`1f1f66556d81d411f69b92f5171cb0e4f2e1c3f5c5303afb4e1de0f224215554`
- remediation authorized：`false`

## 3. Exact evidence binding

| 证据 | SHA-256 / ID |
|---|---|
| 原 R2-A queue 文件 | `1000a1eeb87f807dcddacec23e632c949fb41e03c28853130d06fad819c93a8c` |
| Queue 内部 content | `f55634c2ffba033379b5e705318ad7b0a339f04adf629d5ad41e73e6c765c428` |
| R2-B 分析回执 | `d7d362c9d51bcc02134f87a96887ae33babffb30cf1025762136ec8c105d1f3f` |
| Owner decisions JSON | `a066c1488f8c45e17328b994e26f82d95109d19f5eddc5bf04c1b8730524ed03` |
| Owner decisions CSV | `61466f98e6208991596f39ebd1a7633b843fcfcf92dfb9b7c1bb73d85ccf0d21` |
| Graph build | `p2s-sg-9f821a9e25eb518d` |
| Graph content | `9f821a9e25eb518d85df096edcc25216d120db3bd4d855d7a801e5443b699eb4` |
| Suite canonical content | `15d44d190cc0d1fae690465fb6b55629e688d088a288d814ea4ad5d0d1fd25f7` |
| Evaluation | `p2s-sge-f81134186ca233fe` |
| Evaluation functional digest | `f81134186ca233fe938a5cb598e64ca71d8132df1e4f09294b70f1dc012aad89` |

## 4. 新鲜验证

独立 Python fail-closed 校验执行通过：

- JSON schema/result/evidence grade：PASS；
- queue file hash、queue content hash、analysis hash：PASS；
- graph/suite/evaluation exact binding：PASS；
- 3/3 `review_id` 与 `case_id` 集合完全一致：PASS；
- 3/3 decision 均属于各自 `allowed_decisions`：PASS；
- 3/3 canonical source/target、`source_to_target`、`extension`：PASS；
- 3/3 owner route 与原 queue 完全一致：PASS；
- JSON/CSV 逐项镜像一致：PASS；
- pending owner decisions：0；
- original queue mutated：false；
- remediation performed：false；
- R3 executed：false；
- external side effects：false。

边界文件新鲜哈希：

- parser：`049afe0987a23545ab3735014ea4ddf0ac1c01e0ab5d442b3a9d8bc127e5a25f`，不变；
- frozen suite 文件：`e8677653abb124bf26b06efcfeb54e8175bc7a944baabe773a0d8495f9bfacc2`，不变；
- R1 report 文件：`50cef89072b041cf92bcb11c6704db7682fa151b739d209e7c92e23a89c45e60`，不变；
- `paper2skills-services/capabilities.json`：`27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`，不变；
- `playbook/build-report.json`：`4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823`，不变。

当前仓库没有 `.git` 目录，无法提供 branch、dirty worktree、commit 或 git diff 证据。

## 5. 事实、推断与未完成项

### 已确认事实

- 三项 owner decision 已记录且 exact queue binding 验证通过。
- 三项 canonical relation 均为 `source_to_target extension`。
- 原 R2-A queue 继续保留为不可变的历史待决输入，没有被回写。
- 本批只有本地治理 artifacts 与 TODO 发生变化。

### 合理推断

- 将 owner decisions 与原 queue 分离，能保留“审阅前输入”和“审阅后决定”两层证据，避免历史证据被覆盖。
- Parser 修复与互逆关系归一化应在同一独立 remediation 门禁完成，否则只改三条边会掩盖全局根因。

### 未完成

- Parser subsection 泄漏未修复；820 个节点的可疑 `prerequisite ∩ extension` 重叠仍需工程 remediation 后重新量化。
- 互逆 `extension/prerequisite` 的 Runtime 归一化未实现。
- 三个冻结标签尚未实际修正，Runtime Graph 尚未重建。
- R3 未执行，没有新的正式语义关系错误率。
- P0-8E 与生产未执行且未授权。

## 6. 下一独立门禁

下一步为 **P0-8D-R2-C Relation Remediation**：先以测试复现 parser subsection 泄漏，再修复 parser、定义互逆关系归一化规则、按本决策修正三项冻结标签，在隔离输出中重建 Runtime Graph 并量化全库关系差异。只有该门禁完成并验证后，才能另行申请 R3 使用相同业务问题、原阈值和受控标签变更记录重跑。

本回执不授权 R2-C、R3、P0-8E、部署、SSH、重启、角色修改、客户数据读取、模型/飞书调用或任何生产副作用。
