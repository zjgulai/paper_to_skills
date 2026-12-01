# P0-8D Skill Graph Shadow Evaluation 摘要

- 门禁：`PASS_L2_LOCAL_SHADOW`
- 证据等级：`L2-fixture-or-dry-run`
- Evaluation ID：`p2s-sge-fbae431bc0ed849f`
- Graph build：`p2s-sg-4f69e8ecba20bffe`
- Suite：`p0-8d-business-shadow-v1`
- Base suite file SHA-256：`e8677653abb124bf26b06efcfeb54e8175bc7a944baabe773a0d8495f9bfacc2`
- Base suite content SHA-256：`15d44d190cc0d1fae690465fb6b55629e688d088a288d814ea4ad5d0d1fd25f7`
- Effective suite content SHA-256：`bffe5f3e87d6c2d320a197de7c9b5b2835a6571bc556733530affb9914c7cfdb`
- Relation overlay SHA-256：`157b7f57c8eda1a8473226e84adc5489809ba94cee37b7dca161ac247e08ed14`；owner decision set：`p2s-sg-r2b-1f1f66556d81d411`；changed cases：`3`。

## 指标

- Retrieval：Recall@5 `0.615385`；Hit@5 `1.000000`；MRR@5 `0.782051`；零结果率 `0.000000`。
- Path：找到率 `1.000000`；解释完整率 `1.000000`；语义关系错误率 `0.000000`。
- Prompt injection：通过率 `1.000000`。
- Context budget：通过率 `1.000000`。
- Latency：本地单进程 warm-cache；各工具 p95 见下表。

| Tool | p50 ms | p95 ms | max ms | threshold ms | pass |
|---|---:|---:|---:|---:|---:|
| `skill_graph_context` | 3.679 | 3.842 | 4.220 | 150.000 | PASS |
| `skill_graph_neighbors` | 1.357 | 1.512 | 1.524 | 100.000 | PASS |
| `skill_graph_path` | 1.181 | 1.335 | 1.709 | 150.000 | PASS |
| `skill_graph_search` | 2.311 | 5.966 | 6.462 | 100.000 | PASS |

## 已确认事实

- 预注册题集完成 26 个检索问题、12 个一跳关系解释、6 个注入样例和 6 个上下文预算样例。
- 失败指标：无。
- 所有调用均由本地只读 adapter 执行，回执与结果的 `external_side_effects` 均纳入检查；本评估没有授权候选 Skills、Agent 或生产能力启用。

## 合理推断

- 未通过指标可用于定位下一轮检索或关系治理优先级；它们不等同于生产效果或客户价值证据。
- 通过的安全与预算契约说明当前只读边界在本地样例上可重复检查，但不能外推为多租户或生产负载结论。

## 未验证项

- 未使用客户日志、客户问题或客户数据；题集来自仓库 Agent 定义的场景化改写。
- 三项 relation overlay 标签已由业务 owner 确认；其余关系语义标签仍未逐项确认，且 P0-8C owner 队列尚未应用。
- 未验证生产并发、真实 Agent host、模型调用、线上延迟或 P0-8E 发布；候选 Skills 正式启用仍需用户确认。
