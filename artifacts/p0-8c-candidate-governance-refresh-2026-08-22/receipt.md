# P0-8C Candidate-bound Owner Review Queue 刷新回执

执行日期：2026-08-22  
门禁结果：`PASS_L2_OWNER_REVIEW_QUEUE_REFRESH_ONLY`  
证据等级：`L2-fixture-or-dry-run`  
P0-8E：`NOT_EXECUTED_NOT_AUTHORIZED`

## 1. 结论

已针对 R3 固定候选 Runtime Graph `p2s-sg-4f69e8ecba20bffe` 重编译 broad P0-8C owner review queue，并以相同 snapshot、audit 和固定时间戳独立生成两次。JSON、CSV、Markdown 三份输出逐字节一致，queue 内部 SHA-256 校验通过。

候选的 2890 条 duplicate、21 条 self-loop、494 条 dangling 与 18 份 legacy content conflict 被分组为 3174 个审阅项。3174/3174 均为 `pending_owner_review`，所有 item 的 `auto_mutation_allowed=false`，队列级 `mutation_performed=false`，CSV 的 `decision` / `owner_note` 全部为空。

本门禁只证明“候选绑定的治理队列已确定性生成”。它不证明 quarantine 已清空、关系语义均正确、owner 已裁决或候选可以直接发布。

## 2. 实际改动

1. 使用既有 `build_owner_review_queue.py` 读取 R3 候选 snapshot/audit 与 canonical vault；没有修改治理编译器或测试代码。
2. 新增候选绑定的完整 JSON 队列、3174 行 owner CSV、bounded Markdown 摘要和机器回执。
3. 更新执行 TODO，新增 Candidate Refresh 完成项，并纠正历史 broad P0-8C queue 的实际绑定：`p2s-sg-e9c4fff8a70e14b3`。`p2s-sg-9f821a9e25eb518d` 属于后续 R2 relation review queue，二者不是同一证据对象。
4. `paper-skills-graph` 升级到 0.8.0，固化 parser/graph 变化后的候选队列刷新、双生成对账和禁止覆盖历史证据规则。
5. 删除仅用于字节对账的第二份验证目录；该目录只含三份可由固定命令重建的重复输出，canonical 结果完整保留。

## 3. Exact candidate 与队列结果

候选输入：

- Graph build：`p2s-sg-4f69e8ecba20bffe`
- Graph content SHA-256：`4f69e8ecba20bffe4ddf2bc6c4a596cee1f2c3bbcda699e3830a690559109d11`
- Runtime snapshot file SHA-256：`3b816db7082db66385995e93bc1d686645891dff5e7741aa53e08a1bad6e53f6`
- Runtime audit file SHA-256：`14cd20e2289a8088dd6fff6902a86960da6962eeb5dd195e48e852009e3d4155`
- 节点 / Runtime 暴露边：1374 / 6783
- Audit：`pass_with_quarantine`

队列统计：

| 问题 | 原始行/文件 | owner 审阅项 |
|---|---:|---:|
| duplicate edge | 2890 | 2792 |
| self-loop | 21 | 12 |
| dangling endpoint | 494 | 352 |
| legacy content conflict | 18 | 18 |
| 合计 | — | 3174 |

优先级统计：

| Priority | 数量 | 证据含义 |
|---|---:|---|
| P0 | 1562 | 至少一个相关 Skill 被当前 Agent 定义引用 |
| P1 | 1612 | 未被 Agent 引用，但相关 Skill 在 Runtime Graph 中有连接 |
| P2 | 0 | 当前没有同时缺少 Agent 引用和 Runtime degree 的项 |

P0/P1 只用于分派顺序，不是关系正确性、业务价值或上线安全的证据。队列涉及 36 个 owner route；triage provenance 覆盖 26 个 Agent、379 个本队列涉及的 Agent-referenced Skill。

## 4. 确定性与完整性验证

两次生成使用同一 `generated_at=2026-08-22T18:00:00+08:00`：

| 输出 | SHA-256 | 双生成 |
|---|---|---|
| Queue JSON file | `062622768de9e6823ec8f8f3b61f4b66c8c3ab20208fe9ffcb7981fab3b5b329` | 逐字节一致 |
| Queue internal content | `1de424a7d8df42de00f1cb11f35d7098039fa16a294bf15ab9fc9f2f25c45f63` | 一致且独立校验通过 |
| Owner CSV | `3ed561b4bd8d64eb0536358f98d43509ed3e244278abac3f628d575d417a46b1` | 逐字节一致 |
| Owner summary | `20ec0853d762e5554add68d4d33cd7caead84b37678876fbe508d3dae7b9c0c6` | 逐字节一致 |

24 项深检断言全部通过，覆盖 exact build/content 绑定、audit 原始计数、queue hash、连续 rank、唯一 review ID、P0/P1/P2 分块、3174 行 CSV、空 decision/note、前 50 项摘要上限、仓库相对路径、legacy 仅哈希不含正文、绝对用户路径/私钥/Bearer 值缺失。

首轮深检因验证脚本误用不存在的 `graph_content_sha256` 字段而立即失败；按实际 snapshot schema 改为 `content_sha256` 后，同一组完整断言通过。该失败没有修改任何项目文件或候选资产。

机器回执 SHA-256：`70a09dbbe678bfaf3c39d628841436a7f40c3f68cfeda773a990967032c13a3a`。

## 5. 自动化验证

| 验证 | 结果 |
|---|---|
| P0-8C governance 定向测试 | 8 passed |
| 完整 MAS | 177 passed，88 subtests passed |
| Playbook generator（文档与回执同步后） | 55 passed，18 subtests passed |
| governance core / CLI / tests Pyright | 0 errors，0 warnings，0 informations |
| Python compile | PASS |
| 三份 queue 输出限定敏感模式扫描 | 0 findings |

## 6. 保护边界

- R3 候选四资产 SHA-256 全部保持原值。
- 历史 broad P0-8C queue file SHA-256 仍为 `622b7ccab7a9e512205fe599885549d3a9314bb7e7facf812373f36088c86067`，未覆盖、未填 decision、未改 rank。
- `paper2skills-services/capabilities.json` SHA-256 仍为 `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`。
- 当前 `playbook/` 仍为 1561 个文件 / 71387480 bytes；完整树 SHA-256 仍为 `4736fe919f345e39426b60765c009f5b473f522f0a55a11125a0af8b5a7b95aa`，`build-report.json` SHA-256 仍为 `4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823`。
- 没有修改边、Skill 卡、当前 Playbook、能力真值或生产；没有注册 Agent、启用候选 Skill、访问 SSH/生产、读取秘密或客户数据、部署、重启、改角色、commit、merge 或外部调用。
- 当前目录没有 `.git`，无法提供 branch、commit、dirty worktree 或 git diff 证据。

## 7. 事实、推断与未完成项

### 已确认事实

- 候选 exact-build broad queue 已生成，三份输出可确定性重现。
- 3174 个 review ID 唯一，状态全部 pending，未发生自动或人工修复。
- 候选 audit 仍为 `pass_with_quarantine`；quarantine 的 21 条 self-loop 与 494 条 dangling 原始行没有进入 Runtime 暴露边。
- 当前站点、能力配置和生产保持不变。

### 合理推断

- exact candidate queue 已补齐 R3 后的治理可追溯性，满足“在候选复用或晋级决策前先重编译队列”的前置要求。
- 若目标是让 Agent 实际调用图谱，下一独立门禁应先做 P0-8E 本地 release preflight：固定 candidate pin、注册/路由 fail-closed 契约、能力真值候选 diff、回滚证据和零生产副作用；不应直接部署。

### 未验证或未完成

- 3174/3174 owner decision 尚未填写；没有证明 duplicate/self-loop/dangling/legacy 问题已被源头修复。
- 尚未做 P0-8E preflight、Agent host 注册、当前 Playbook 重建、能力真值修改、服务路由、真实并发/生产性能验证或发布。
- L2 shadow PASS 与本队列刷新不能外推为客户业务效果、生产 SLA 或生产可用性。

本批结论把握：**高**。依据是 exact input binding、固定时间双生成逐字节一致、24 项全量输出断言和完整相关回归；把握范围仅限本地只读队列刷新。

## 8. 输出

- `skill-graph-owner-review-queue.json`：3174 项完整机器真值。
- `skill-graph-owner-review.csv`：3174 行 owner 填写面，decision/note 均为空。
- `skill-graph-owner-review-summary.md`：聚合、优先级、owner 路由和前 50 项。
- `refresh-gate-report.json`：候选绑定、保护指纹、验证结果和剩余门禁的机器回执。

## 9. 下一独立门禁

推荐下一批执行 **P0-8E Local Release Preflight**，范围限定为本地、无副作用：

1. 固定 `p2s-sg-4f69e8ecba20bffe` 与四个只读 tool schema/version pin。
2. 验证 Agent host 注册配置在缺 pin、错资产根、hash 漂移或 capability 未批准时失败关闭。
3. 生成 `capabilities.json` 候选 diff、路由矩阵与 rollback/runbook，但不写当前真值、不注册、不部署。
4. 明确 queue `pass_with_quarantine` 和 3174 pending 项如何进入 release risk acceptance；没有 owner/risk 决定时不得把它表述为全绿。

任何当前 Playbook 重建、能力真值写入、Agent 注册、服务路由或生产部署仍需新的独立授权。
