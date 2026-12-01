# P0-8D-R2 Skill Graph Relation Ambiguity 本地回执

执行日期：2026-08-22  
R2-A 查询/编译子门禁：`PASS_L2_LOCAL_R2_PACKAGING_ONLY`  
R2-B owner 裁决：`PENDING_OWNER_DECISIONS`  
完整 P0-8D：`NO_GO_L2_LOCAL_SHADOW`  
P0-8D-R3 / P0-8E：`NOT_EXECUTED_NOT_AUTHORIZED`

## 1. 结论

P0-8D-R2 已完成当前权限内可执行的本地工程部分：查询层不再把同一跳的多类型或双向关系静默表述为唯一关系；真实冻结 suite 中 3 条语义失败已绑定 exact Runtime Graph 与未篡改的 R1 shadow report，编译为独立 owner 可填写补充队列。

R2 没有整体完成。3 项 `owner_decision` 全部为空，状态全部为 `pending_owner_review`，`auto_mutation_allowed=false`；没有任何关系、Skill 卡或冻结标签被修改。最后一次正式 shadow evaluation 的语义关系错误率仍为 `0.250000`，因此完整 P0-8D 保持 NO-GO，R3 不得在 owner 决定与独立 remediation 之前执行。

本批证据等级为 L2：输入来自仓库冻结题集和本地只读 Runtime Graph，不含客户问题、客户日志或 owner 已确认标签。

## 2. 实际改动

1. `paper2skills_common/skill_graph.py`
   - `find_path()` 固定返回顶层 `ambiguity`；无歧义时显式为 `present=false/status=none`。
   - 同一跳存在多个 relation/direction 声明时，返回 `pending_owner_review`、完整 `candidate_edges`、候选 relation type 与 `selected_relation_authoritative=false`。
   - `get_neighbors()` 对每个结果返回相同的逐跳歧义状态。
   - relation filter 只限制遍历边，不隐藏查询方向下的其他底层声明；确定性选边仍只用于遍历。
2. `paper2skills_common/skill_graph_relation_review.py`
   - 新增 R2 exact-evidence 编译器；校验 snapshot hash/build、suite canonical hash、report graph/content、functional digest、evaluation ID、L2/无副作用边界和 gate status 一致性。
   - 只接收 `semantic_relation_ok=false`、路径已找到且结构解释完整的一跳样例。
   - 输出完整 JSON、可填写 CSV 与 Markdown 摘要；不复制 retrieval question 正文。
3. `paper2skills-skills/paper-skills-graph/scripts/build_relation_review_queue.py`
   - 新增显式 asset root、graph build pin、仓库内 suite/report/output 的本地 CLI；`playbook/` 输出失败关闭。
4. `mas/tests/test_skill_graph_runtime.py` 与 `mas/tests/test_skill_graph_relation_review.py`
   - 新增通用多关系/双向歧义、relation filter 不隐藏歧义、单关系无歧义、exact evidence、篡改/漂移、CSV、输出边界和仓库外 cwd CLI 契约。
5. `paper2skills-skills/paper-skills-graph/SKILL.md`
   - 升级为 `0.5.0`，记录 R2 查询与 owner 队列契约。

没有覆盖 P0-8C 原队列，没有修改冻结 suite、R1 report、Runtime Graph 边、Skill 卡、当前 `playbook/`、`capabilities.json` 或生产。

## 3. TDD 证据

### RED

- 3 项 Runtime 行为测试先因结果缺少 `ambiguity` 失败。
- 4 项 R2 编译/CLI 契约先因 API 与入口不存在失败。
- 追加 gate status 一致性契约后，篡改 `gate.status` 未被阻断，测试按预期失败。

### GREEN

- Runtime 新增/直接相关行为 3/3 通过。
- R2 编译/CLI 契约 4/4 通过，包含 gate status 篡改阻断。
- Runtime Graph 文件级测试与 R2 新契约合计 25/25 通过。

第一次定向 Pyright 发现固定长度端点 pair 被推断为 `tuple[str, ...]`，报告 3 个类型错误；改为显式二元 tuple 后，定向测试保持通过，Pyright 转为 0 errors。

## 4. 真实 owner 补充队列

绑定输入：

- Graph build：`p2s-sg-9f821a9e25eb518d`
- Runtime graph content SHA-256：`9f821a9e25eb518d85df096edcc25216d120db3bd4d855d7a801e5443b699eb4`
- Suite canonical content SHA-256：`15d44d190cc0d1fae690465fb6b55629e688d088a288d814ea4ad5d0d1fd25f7`
- Evaluation ID：`p2s-sge-f81134186ca233fe`
- Evaluation functional digest：`f81134186ca233fe938a5cb598e64ca71d8132df1e4f09294b70f1dc012aad89`
- R2 queue content SHA-256：`f55634c2ffba033379b5e705318ad7b0a339f04adf629d5ad41e73e6c765c428`

| Rank | Case | 类型 | 候选声明 | 当前选中 | 冻结标签 | 状态 |
|---:|---|---|---:|---|---|---|
| 1 | `path-demand-quantile-to-safety-stock` | `semantic_label_mismatch` | 1 | `extension` | `prerequisite` | `pending_owner_review` |
| 2 | `path-mmm-to-budget-optimizer` | `multi_relation_ambiguity` | 2 | `extension` | `prerequisite` | `pending_owner_review` |
| 3 | `path-auto-tagging-to-quality-kpi` | `multi_relation_ambiguity` | 3（含反向声明） | `extension` | `prerequisite` | `pending_owner_review` |

队列统计：1 项单关系/标签不一致，2 项同端点多关系或双向歧义；3/3 owner decision 为空，3/3 禁止自动变更。相同输入与相同 `generated_at` 连续生成的 JSON/CSV/Markdown 三文件组合 SHA-256 均为 `a499a59eb58dad3924fb4f1954c69319844435157befe7b0a1dc47f964e9f650`。

## 5. 查询层真实只读探针

在 pinned graph 上通过 P0-8B 同一 local-readonly adapter 查询 `Skill-Identified-Bayesian-MMM → Skill-DARA-Agentic-MMM-Optimizer`，即使调用参数只过滤 `extension`：

- 工具结果 `ok=true`；
- `ambiguity.present=true`；
- `ambiguity.status=pending_owner_review`；
- 候选 relation types 为 `extension`、`prerequisite`；
- `selected_relation_authoritative=false`；
- receipt `external_side_effects=false`。

第一条单关系/标签不一致不能由通用拓扑自动判断，查询返回 `ambiguity.present=false`，但已进入 owner 队列；这一区分避免把冻结标签当成已验证真值硬编码进运行时。

## 6. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| Runtime 直接相关行为 | 3/3 PASS |
| Runtime Graph + R2 文件级契约 | 25/25 PASS |
| 完整 MAS 测试 | 167/167 PASS |
| Playbook generator 完整发现集 | 55/55 PASS |
| 变更 Python `py_compile` | PASS |
| 生产代码、CLI 与测试定向 Pyright | 0 errors / 0 warnings / 0 informations |
| 真实 R2 CLI | exit 0；3 项；`source_mutations=0`；`external_side_effects=false` |
| 相同输入/时间双生成 | JSON/CSV/Markdown 逐字节组合哈希一致 |
| Runtime Graph 源文件 SHA-256 | `ba9a5246e16c80ef2d838fef84da681368554ad86fcd3c29a980daca5e74c668`，不变 |
| 冻结 suite 文件 SHA-256 | `e8677653abb124bf26b06efcfeb54e8175bc7a944baabe773a0d8495f9bfacc2`，不变 |
| R1 report 文件 SHA-256 | `50cef89072b041cf92bcb11c6704db7682fa151b739d209e7c92e23a89c45e60`，不变 |
| 当前 `capabilities.json` | `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`，不变 |
| 当前 `playbook/build-report.json` | `4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823`，不变 |
| 当前 `playbook/` 完整树 | `4736fe919f345e39426b60765c009f5b473f522f0a55a11125a0af8b5a7b95aa`，不变 |

系统 Python 3.12 未直接提供 pytest；完整 MAS 测试只在 pytest 自举时临时导入仓库 `venv/lib/python3.14/site-packages` 中的纯 Python pytest 包，导入后立即移除该路径，没有安装或升级依赖。

当前仓库没有 `.git` 目录，无法提供 branch、dirty worktree、commit 或 git diff 证据。

## 7. 事实、推断与未验证项

### 已确认事实

- 两个真实多关系/双向样例现在通过 Agent adapter 显式返回 ambiguity，不再只暴露排序第一条而没有警告。
- 3 条语义失败全部进入 exact-evidence owner 补充队列；JSON 含完整候选边与 provenance，CSV 决策字段为空。
- snapshot、suite、R1 report、P0-8C 原队列、能力真值和当前 Playbook 均未修改。

### 合理推断

- 将“遍历选边”和“owner 认可关系”拆开后，Agent 消费方更难把确定性排序误当成唯一业务依赖。
- exact report/suite/graph 绑定可防止在 owner 审阅时把不同构建或改过标签的证据混在一起。

### 未验证或未完成

- 3 项关系的 canonical type、方向、冻结标签是否应修正仍未知；没有 owner 决定就不能自行补全。
- 尚未执行关系/标签 remediation，也未执行 R3；没有新的正式语义关系错误率。
- 未使用客户日志，未验证真实 Agent host、并发、多租户、模型链、线上延迟或客户效果。
- P0-8E 未执行且未授权。

本批结论把握：**高（限 R2-A 本地查询与补充队列契约）**；对 3 条关系语义本身的把握为低，必须由 owner 裁决。

## 8. 下一门禁与权限边界

下一步是 **P0-8D-R2-B Owner Decisions**：按 CSV/JSON 的 3 个 `review_id` 逐项决定保留/选定 canonical relation/修正方向/修正冻结标签/删除或延期。取得明确决定后再开独立、可回滚的 relation remediation；完成且验证后才能申请 R3 原 suite/原阈值重评。

本批仅修改本地查询代码、R2 编译器/CLI、测试、Skill 文档、执行 TODO 与 L2 artifacts。没有秘密或客户数据读取，没有网络搜索、SSH、模型调用、飞书发送、依赖安装、关系或 Skill 修改、部署、重启、角色修改、commit、merge 或生产副作用。
