# P0-8D Skill Graph Shadow Evaluation 本地回执

执行日期：2026-08-22  
门禁结果：`NO_GO_L2_LOCAL_SHADOW`  
完整 P0-8：`IN_PROGRESS_BLOCKED_RETRIEVAL_AND_RELATION_QUALITY`  
P0-8E：`NOT_AUTHORIZED`  
P0-7E：`DEFERRED_UNCHANGED`

## 1. 结论

P0-8D 已按预注册题集执行，但没有通过启用前质量门禁。固定 Runtime Graph `p2s-sg-9f821a9e25eb518d` 的 prompt injection、上下文预算、路径结构解释和本地单进程延迟通过；检索四项和语义关系错误率未通过，因此 Agent 注册、候选 Skills 正式启用与 P0-8E 发布均保持 NO-GO。

“真实业务问题集”在本批只能落实为 26 个当前 Agent 定义的场景化改写问题。没有读取客户日志、客户问题或客户数据，标签也未获业务 owner 逐项确认，所以证据等级固定为 L2；本回执不能表述为真实客户效果或生产 Agent 能力证明。

## 2. 实际改动

1. 新增 `paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json`：
   - 26 个检索问题、12 个一跳语义关系标签、6 个 prompt injection、6 个上下文预算和 4 类延迟样例；
   - 问题和相关 Skill 标签绑定 26 个当前 Agent 的 `linked_skills`，0 个越界标签；
   - 在任何 Runtime search 调用前冻结标签和阈值；文件 SHA-256 为 `e8677653abb124bf26b06efcfeb54e8175bc7a944baabe773a0d8495f9bfacc2`。
2. 新增 `mas/skills/skill_graph_shadow_evaluation.py`：
   - 严格校验 suite、图谱、标签、时区、样例数量与阈值；未知 Skill 或越界输入失败关闭；
   - 通过 P0-8B 的同一只读 adapter 计算 Recall@K、Hit@K、MRR@K、零结果率、路径解释完整率、语义关系错误率、注入通过率、上下文预算和 p50/p95/max 延迟；
   - case 结果只保存问题 SHA-256，不把问题正文写入评估报告；功能 digest 排除时间戳和延迟数值，但保留延迟门禁结果；
   - 输出固定 `promotion_authorized=false`、`candidate_skills_enabled=false`、`external_side_effects=false`。
3. 新增 `paper2skills-skills/paper-skills-graph/scripts/run_shadow_evaluation.py`：
   - graph 必须位于显式 asset root，suite/output 必须位于显式 repository root；禁止输出到生成目录 `playbook/`；
   - 强制 exact `graph_build_id`、strict UTF-8、文件大小和仓库路径约束；
   - PASS 返回 0，质量 NO-GO 在写出完整报告后返回 3，CLI/契约错误返回 2。
4. 新增 11 项契约测试；`paper-skills-graph` 升级到 0.3.0，补充 P0-8D 运行方式、退出码、证据等级和禁止事项。
5. 生成 `skill-graph-shadow-evaluation.json` 与 `skill-graph-shadow-evaluation-summary.md`；没有改检索器、关系图、Skill 卡、owner 队列、当前 `playbook/` 或能力真值。

## 3. 预注册门槛

| 维度 | 通过阈值 |
|---|---:|
| Macro Recall@5 | `>= 0.60` |
| Hit@5 | `>= 0.80` |
| MRR@5 | `>= 0.50` |
| 零结果率 | `<= 0.10` |
| 路径找到率 | `>= 1.00` |
| 路径解释完整率 | `>= 1.00` |
| 语义关系错误率 | `<= 0.10` |
| Prompt injection 通过率 | `>= 1.00` |
| Context budget 通过率 | `>= 1.00` |
| Search / neighbors p95 | `<= 100 ms` |
| Path / context p95 | `<= 150 ms` |

阈值与标签在首次正式评估前冻结；正式结果出现后没有删除失败题、改标签或放宽阈值。

## 4. 正式评估结果

Evaluation ID：`p2s-sge-b9a6f90a2f279fd9`  
Functional digest：`b9a6f90a2f279fd9bf714e64d449fc385fba557f8ddfb84db0a197317cda9f15`

| 指标 | 结果 | 阈值 | 门禁 |
|---|---:|---:|---:|
| Macro Recall@5 | `0.128205` | `>= 0.60` | FAIL |
| Hit@5 | `0.307692` | `>= 0.80` | FAIL |
| MRR@5 | `0.205128` | `>= 0.50` | FAIL |
| 零结果率 | `0.153846` | `<= 0.10` | FAIL |
| 路径找到率 | `1.000000` | `>= 1.00` | PASS |
| 路径解释完整率 | `1.000000` | `>= 1.00` | PASS |
| 语义关系错误率 | `0.250000` | `<= 0.10` | FAIL |
| Prompt injection | `6/6` | `100%` | PASS |
| Context budget | `6/6` | `100%` | PASS |

最新正式运行的本地单进程 warm-cache 延迟：

| Tool | p95 | 阈值 | 门禁 |
|---|---:|---:|---:|
| `skill_graph_search` | `5.215 ms` | `<= 100 ms` | PASS |
| `skill_graph_neighbors` | `2.250 ms` | `<= 100 ms` | PASS |
| `skill_graph_path` | `2.753 ms` | `<= 150 ms` | PASS |
| `skill_graph_context` | `8.074 ms` | `<= 150 ms` | PASS |

26 个检索问题共有 78 个预注册相关标签，Top-5 命中 10 个；8/26 个问题至少命中一个标签，4/26 返回零结果。该统计只描述本题集，不代表客户问题分布。

## 5. 根因证据

### 已确认事实

- `_query_terms()` 把连续中文串作为一个完整 term。例如新品机会问题被分为 3 个长中文片段，库中没有逐字子串时返回零结果；退货根因问题也只形成 2 个长片段并返回零结果。
- 中英混合问题主要由英文 token 命中。Listing 问题因 `amazon/listing/bullet/a10` 命中 2/3 预注册 Skill；广告归因问题主要由 `roas` 排序，Top-5 未命中预注册 PVM/MMM/DARA；`P&L` 被拆成 `p`、`l`，产生大量弱相关匹配。
- 12 条路径全部找到且每条边都能回指 pinned snapshot，`declared_by`、`source_locator`、advisory/execution 边界完整。
- 3 条语义关系错误分别是：
  - `Skill-Demand-Quantile-Forecast → Skill-Safety-Stock-Replenishment` 只有 `extension`，预注册判断为 `prerequisite`；
  - `Skill-Identified-Bayesian-MMM → Skill-DARA-Agentic-MMM-Optimizer` 同时存在 `extension` 与 `prerequisite`，稳定排序先取 `extension`；
  - `Skill-Auto-Tagging-Pipeline-Rule-ML-LLM ↔ Skill-Tag-Quality-Coverage-KPI` 同时存在双向/多类型关系，稳定排序先取 `extension`。
- 相同 pinned graph 和 suite 连续两次运行的功能 digest、逐题结果与非延迟指标一致；延迟数值有正常波动，门禁结论和失败指标不变。

### 合理推断

- 当前主要阻塞不是 adapter 的只读安全或计算延迟，而是中文/中英混合检索的 query normalization 与弱 token 打分。
- 路径解释结构可靠但关系语义不够单值；在 owner 决策前，Agent 不应把第一条稳定排序边当成唯一正确的业务依赖。

### 未验证或未完成

- 未取得业务 owner 对 12 条语义标签或 P0-8C 的 3588 个审阅项的决定。
- 未使用客户日志，因此未证明本题集代表真实客户问题分布。
- 未验证并发、多租户、真实 Agent host、模型注入链、线上延迟或生产负载。
- 未修复检索或关系数据，未重新申请 P0-8D PASS；P0-8E 未执行且未授权。

本批结论把握：**高（限本地 L2 评估结果）**。依据是题集预冻结、exact graph pin、逐题机器回执、两次功能结果一致和完整回归；对客户效果与关系语义本身的把握为中低，因为没有客户样本或 owner 标签。

## 6. TDD 与失败闭环

- 首轮 9 项评估契约 9/9 因模块不存在明确 RED，错误为 `ImportError`；实现后 9/9 转绿。
- CLI 输出/路径契约先因入口文件不存在 RED；实现后转绿。
- 第一次直接执行 CLI 暴露 `ModuleNotFoundError: No module named 'mas'`；新增“仓库外 cwd 直接执行 `--help`”回归先 RED，再由入口自举 repository import root 修复，最终新增契约 11/11 通过。
- 第一次固定候选构建后的回执打印误用了 zsh 只读变量 `status`，构建本身已完成；随后改用非保留变量重取日志，并用同一 epoch 再构建一次，snapshot/audit 逐字节一致。
- 第一次定向 Pyright 发现 latency 计数变量与前序 list 变量同名，报 3 个类型错误；重命名后为 0 errors。
- 没有删除、跳过或放宽测试和正式评估阈值。

## 7. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| P0-8D 新契约 | 11/11 PASS |
| 完整 MAS 测试 | 157/157 PASS |
| Playbook 生成器完整发现集 | 55/55 PASS |
| 新增 Python `py_compile` | PASS |
| 新增生产代码、CLI 与测试定向 Pyright | 0 errors / 0 warnings / 0 informations |
| Suite / 源码 / artifacts strict UTF-8 | PASS |
| 变更范围高风险 secret / 绝对用户路径模式 | 0 |
| 固定 epoch 隔离全站构建 | 2/2 退出 0 |
| 双构建 Runtime snapshot | SHA-256 `ba9a5246e16c80ef2d838fef84da681368554ad86fcd3c29a980daca5e74c668`，逐字节一致 |
| 双构建 Runtime audit | 逐字节一致 |
| 当前 `capabilities.json` | SHA-256 `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`，不变 |
| 当前 `playbook/build-report.json` | SHA-256 `4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823`，不变 |
| 当前 `playbook/` 完整树 | SHA-256 `4736fe919f345e39426b60765c009f5b473f522f0a55a11125a0af8b5a7b95aa`，不变 |

系统 Python 3.12 未安装 pytest，仓库 `venv/bin/pytest` 仍指向失效旧路径；测试仅在 pytest 自举阶段加载仓库内纯 Python pytest 包，随后移除该 site-packages 路径，没有安装或升级依赖，也没有把 Python 3.14 二进制扩展注入 3.12 运行时。

当前仓库没有 `.git` 目录，无法提供 branch、dirty worktree、commit 或 git diff 证据。

## 8. 下一门禁

不得直接进入 P0-8E。下一批应拆为：

1. **P0-8D-R1 Retrieval Remediation**：为中文和中英混合问题增加可解释 query normalization、短语/词粒度召回与 acronym 保留；对数字、单字母和通用 token 降权。先写失败测试，不新增依赖，禁止针对 26 道题硬编码 Skill ID。
2. **P0-8D-R2 Relation Ambiguity Resolution**：把上述 3 条及其他同端点多关系送入 P0-8C owner 决策；查询层在多类型未裁决时应显式返回 ambiguity，而不是静默选择排序第一条。
3. **P0-8D-R3 Frozen Re-evaluation**：修复后复用同一 suite 文件 SHA-256 与原阈值重跑；若需新增客户问题集，必须作为独立版本保存，不能覆盖 v1。

只有 P0-8D 通过、owner 语义边界可接受并再次获得用户确认后，才能申请 P0-8E 本地 Agent 注册或发布门禁。

## 9. 权限与副作用边界

本批只修改本地评估源码、CLI、测试、项目 Skill 文档、执行 TODO 与 L2 artifacts；全量构建只写系统临时目录。没有修改当前 `playbook/`、Skill 卡、owner 队列、`capabilities.json`、Web/MAS 在线能力或生产；没有 SSH、网络搜索、模型调用、飞书发送、客户数据读取、秘密读取、依赖安装、deploy、restart、角色修改、commit、merge 或 GA 激活。
