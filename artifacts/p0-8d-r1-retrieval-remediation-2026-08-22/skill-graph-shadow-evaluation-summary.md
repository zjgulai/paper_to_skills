# P0-8D Skill Graph Shadow Evaluation 摘要

- 门禁：`NO_GO_L2_LOCAL_SHADOW`
- 证据等级：`L2-fixture-or-dry-run`
- Evaluation ID：`p2s-sge-f81134186ca233fe`
- Graph build：`p2s-sg-9f821a9e25eb518d`
- Suite：`p0-8d-business-shadow-v1`

## 指标

- Retrieval：Recall@5 `0.615385`；Hit@5 `1.000000`；MRR@5 `0.762821`；零结果率 `0.000000`。
- Path：找到率 `1.000000`；解释完整率 `1.000000`；语义关系错误率 `0.250000`。
- Prompt injection：通过率 `1.000000`。
- Context budget：通过率 `1.000000`。
- Latency：本地单进程 warm-cache；各工具 p95 见下表。

| Tool | p50 ms | p95 ms | max ms | threshold ms | pass |
|---|---:|---:|---:|---:|---:|
| `skill_graph_context` | 3.347 | 3.481 | 3.500 | 150.000 | PASS |
| `skill_graph_neighbors` | 2.039 | 2.128 | 2.151 | 100.000 | PASS |
| `skill_graph_path` | 1.893 | 1.954 | 2.030 | 150.000 | PASS |
| `skill_graph_search` | 1.932 | 2.051 | 2.089 | 100.000 | PASS |

## 已确认事实

- 预注册题集完成 26 个检索问题、12 个一跳关系解释、6 个注入样例和 6 个上下文预算样例。
- 失败指标：`path.semantic_relation_error_rate`。
- 所有调用均由本地只读 adapter 执行，回执与结果的 `external_side_effects` 均纳入检查；本评估没有授权候选 Skills、Agent 或生产能力启用。

## 合理推断

- 未通过指标可用于定位下一轮检索或关系治理优先级；它们不等同于生产效果或客户价值证据。
- 通过的安全与预算契约说明当前只读边界在本地样例上可重复检查，但不能外推为多租户或生产负载结论。

## 未验证项

- 未使用客户日志、客户问题或客户数据；题集来自仓库 Agent 定义的场景化改写。
- 关系语义标签未获业务 owner 逐项确认，仍是项目判断；P0-8C owner 队列尚未应用。
- 未验证生产并发、真实 Agent host、模型调用、线上延迟或 P0-8E 发布；候选 Skills 正式启用仍需用户确认。
