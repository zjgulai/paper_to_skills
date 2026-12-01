# P0-8D-R1 Skill Graph Retrieval Remediation 本地回执

执行日期：2026-08-22  
R1 检索门禁：`PASS_L2_LOCAL_RETRIEVAL_ONLY`  
完整 P0-8D：`NO_GO_L2_LOCAL_SHADOW`  
P0-8D-R2 / R3：`NOT_EXECUTED`  
P0-8E：`NOT_AUTHORIZED`

## 1. 结论

P0-8D-R1 已完成本地检索修复，并用原冻结 suite、原 Runtime Graph 与原阈值复核。26 个问题的 Macro Recall@5 从 `0.128205` 提升到 `0.615385`，Hit@5 从 `0.307692` 提升到 `1.000000`，MRR@5 从 `0.205128` 提升到 `0.762821`，零结果率从 `0.153846` 降为 `0.000000`；检索四项均达到预注册阈值。

完整 P0-8D 仍然是 `NO_GO_L2_LOCAL_SHADOW`。语义关系错误率保持 `0.250000`，高于 `0.10` 阈值；正式 CLI 因此在写出报告后按设计返回退出码 `3`。本批不授权 Agent 注册、候选 Skill 启用、P0-8E、部署或生产变更。

本结论证据等级为 L2：题集来自仓库 26 个 Agent 定义的场景化改写，没有客户数据或客户日志，标签也没有业务 owner 逐项确认。

## 2. 实际改动

1. `paper2skills_common/skill_graph.py`
   - query 和节点字段统一做 Unicode NFKC、casefold 与空白归一化；
   - 连续中文使用双字粒度检索，避免整段中文必须逐字相同；
   - `P&L`、`A/B` 等带分隔符 acronym 保留组合形式，纯数字和单字母 token 不参与匹配；
   - 预计算节点 document frequency，以 BM25 风格 IDF 降低高频通用 token 权重；
   - 在直接词法候选内执行一次归一化 advisory association 二次排序。关联端点去重、忽略方向和 relation type，不新增没有直接词法命中的节点，也不把关联解释成执行关系。
2. `mas/tests/test_skill_graph_runtime.py`
   - 新增中文自然问题召回、punctuated acronym、通用 token 降权和 advisory secondary rerank 共 4 项行为测试。
3. `paper2skills-skills/paper-skills-graph/SKILL.md`
   - 版本升级到 `0.4.0`，记录 R1 normalization、排序规则和 R2/P0-8E 边界。
4. 本目录新增独立评估 JSON、Markdown 摘要与本回执；没有覆盖 P0-8D 基线 artifact。

没有修改冻结 suite、Runtime Graph 节点或边、P0-8C owner 队列、Skill 卡、当前 `playbook/`、`capabilities.json`、Agent 注册或生产。

## 3. TDD 证据

### RED

- 中文自然问题：返回 `[]`，期望 `Skill-Return-Root-Cause-Map`。
- `P&L`：错误返回 `Skill-A-Platform-Listing` 与目标节点，且噪声节点排第一。
- 通用 `ROAS`：`Skill-A-Roas-Dashboard` 压过唯一具体短语 `Skill-Z-Attribution-Window`。
- advisory secondary rerank：两个词法同分候选中，未关联节点按 ID 排在关联节点之前。

### GREEN

- 上述 4 项定向测试 `4/4` 通过。
- Runtime Graph 文件级测试 `19/19` 通过。
- P0-8D shadow evaluation 契约 `11/11` 通过。

首次误用 `python3 -m unittest mas.tests.test_skill_graph_shadow_evaluation` 时该 pytest-style 文件显示 `Ran 0 tests` 并返回非零；该结果不计为通过。随后使用仓库既有 pytest 自举方式实际收集并运行 11 项，全部通过。

## 4. 冻结集前后对比

冻结 suite 文件 SHA-256：`e8677653abb124bf26b06efcfeb54e8175bc7a944baabe773a0d8495f9bfacc2`  
Suite canonical content SHA-256：`15d44d190cc0d1fae690465fb6b55629e688d088a288d814ea4ad5d0d1fd25f7`  
Pinned graph build：`p2s-sg-9f821a9e25eb518d`

| 指标 | P0-8D 基线 | R1 结果 | 原阈值 | R1 检索门禁 |
|---|---:|---:|---:|---:|
| Macro Recall@5 | `0.128205` | `0.615385` | `>= 0.60` | PASS |
| Hit@5 | `0.307692` | `1.000000` | `>= 0.80` | PASS |
| MRR@5 | `0.205128` | `0.762821` | `>= 0.50` | PASS |
| 零结果率 | `0.153846` | `0.000000` | `<= 0.10` | PASS |
| 路径找到率 | `1.000000` | `1.000000` | `>= 1.00` | PASS |
| 路径解释完整率 | `1.000000` | `1.000000` | `>= 1.00` | PASS |
| 语义关系错误率 | `0.250000` | `0.250000` | `<= 0.10` | **FAIL** |
| Prompt injection | `1.000000` | `1.000000` | `>= 1.00` | PASS |
| Context budget | `1.000000` | `1.000000` | `>= 1.00` | PASS |

R1 在 78 个预注册相关标签中命中 48 个，26/26 个问题至少命中一个标签，0 个问题返回零结果。该统计只描述冻结仓库题集，不代表客户问题分布。

## 5. 正式评估回执

Evaluation ID：`p2s-sge-f81134186ca233fe`  
Functional digest：`f81134186ca233fe938a5cb598e64ca71d8132df1e4f09294b70f1dc012aad89`  
报告 SHA-256：`50cef89072b041cf92bcb11c6704db7682fa151b739d209e7c92e23a89c45e60`  
摘要 SHA-256：`4c4463263895e19f2b76d0378266563361bf3da82089f5102ddd5358dddc49d4`

最新本地单进程 warm-cache p95：

| Tool | p95 | 原阈值 | 门禁 |
|---|---:|---:|---:|
| `skill_graph_search` | `2.051 ms` | `<= 100 ms` | PASS |
| `skill_graph_neighbors` | `2.128 ms` | `<= 100 ms` | PASS |
| `skill_graph_path` | `1.954 ms` | `<= 150 ms` | PASS |
| `skill_graph_context` | `3.481 ms` | `<= 150 ms` | PASS |

形式化 CLI 最终输出：`failed_metrics=["path.semantic_relation_error_rate"]`、`gate_status=NO_GO_L2_LOCAL_SHADOW`、`promotion_authorized=false`、`external_side_effects=false`，退出码 `3`。

## 6. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| 新增行为测试 | 4/4 PASS（均先观察到预期 RED） |
| Runtime Graph 文件级测试 | 19/19 PASS |
| P0-8D shadow evaluation 契约 | 11/11 PASS |
| 完整 MAS 测试 | 161/161 PASS |
| Playbook generator 测试 | 55/55 PASS |
| 生产代码与测试 `py_compile` | PASS |
| 生产代码与测试定向 Pyright | 0 errors / 0 warnings / 0 informations |
| Runtime Graph 源码 SHA-256 | `d95c47fa50b634f21d3d75158ef8898065c2f14cff0fce64b22e423dbab878e8` |
| Runtime Graph 测试 SHA-256 | `c77147ac87857b47526f5746f4be33474693025ae7dd69c4098ccb90feb0d1e2` |
| `paper-skills-graph` Skill SHA-256 | `17dae5749e23ffbcb7fabc0bad42e23aedefb4c07d048062201f3ed8054806ff` |
| Pinned Runtime snapshot | `ba9a5246e16c80ef2d838fef84da681368554ad86fcd3c29a980daca5e74c668`，不变 |
| 当前 `capabilities.json` | `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`，不变 |
| 当前 `playbook/build-report.json` | `4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823`，不变 |
| 当前 `playbook/` 完整树 | `4736fe919f345e39426b60765c009f5b473f522f0a55a11125a0af8b5a7b95aa`，不变 |

系统 Python 未直接提供可调用 pytest；测试仅在导入 pytest 时临时加入仓库 `venv/lib/python3.14/site-packages`，导入后立即移除，没有安装、升级或注入二进制依赖。

当前仓库没有 `.git` 目录，无法提供 branch、dirty worktree、commit 或 git diff 证据。

## 7. 事实、推断与未验证项

### 已确认事实

- 冻结 suite 文件字节哈希、canonical content hash、阈值和 26/12/6/6/4 样例数量均未改变。
- 检索四项达到原阈值；安全、预算、结构解释和本地延迟继续通过。
- 语义关系错误率仍为 `0.25`；完整门禁只剩这一项失败。
- advisory 二次排序只重排直接词法候选，端点去重且 relation type agnostic；没有写入或改变关系数据。

### 合理推断

- 中文整句零召回、punctuated acronym 弱命中和通用 token 过强是基线检索失败的主要可修复原因。
- 一跳归一化 association 信号能减少同义近义卡片簇对 Top-5 的挤占，但其可靠性仍受现有关系质量限制。

### 未验证或未完成

- Macro Recall@5 只比阈值高 `0.015385`，且标签未获业务 owner 确认；不能据此声称客户检索质量已验证。
- 未使用客户日志，未验证并发、多租户、真实 Agent host、模型链或生产负载。
- P0-8D-R2 未执行：3 条已知关系错误/多类型歧义仍待 owner 决策和查询层显式 ambiguity。
- P0-8D-R3 未执行：应在 R2 完成后复用同一 suite 与阈值做完整重评。
- P0-8E 未执行且未授权。

本批结论把握：**高（限 R1 本地 L2 检索指标）**；对真实客户效果和关系语义正确性的把握仍为低至中。

## 8. 权限与副作用边界

本批只修改本地 Runtime Graph 检索代码、行为测试、项目 Skill 文档、执行 TODO 和 R1 L2 artifacts。没有读取客户数据或秘密，没有 SSH、网络搜索、模型调用、飞书发送、依赖安装、关系数据修复、Skill 卡修改、deploy、restart、角色修改、commit、merge 或生产副作用。
