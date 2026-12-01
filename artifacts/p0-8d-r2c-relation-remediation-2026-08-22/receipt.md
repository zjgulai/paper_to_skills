# P0-8D-R2-C Skill Graph Relation Remediation 本地回执

执行日期：2026-08-22  
R2-C 门禁：`PASS_L2_LOCAL_R2C_RELATION_REMEDIATION`  
完整 P0-8D：`NO_GO_L2_LOCAL_SHADOW`  
P0-8D-R3 / P0-8E：`NOT_EXECUTED_NOT_AUTHORIZED`

## 1. 结论

P0-8D-R2-C 已完成并可关闭。Parser subsection 泄漏、standalone bold marker 漏解析和未闭合 Wikilink 跨行吞并均先由失败测试复现，再通过行级显式 marker 解析修复；Runtime 查询层把 `A -> B extension` 与 `B -> A prerequisite` 归一为同一 ordered dependency，但没有折叠 snapshot 原始边或丢失 provenance。

三项 owner-approved 标签没有回写原 suite，而是写入 exact-bound overlay。原 suite 文件 SHA-256 继续为 `e8677653abb124bf26b06efcfeb54e8175bc7a944baabe773a0d8495f9bfacc2`；overlay 只允许修改三个 `path_cases[].accepted_relation_types`，并精确绑定 R2-B decisions 与原 queue。

固定时间完整隔离构建两次逐字节一致：1374 节点、9694 条静态有效边、6783 条 Runtime 边。当前 `playbook/` 整树、`capabilities.json`、原 suite 与 R2-B decisions 在构建前后完全一致。R3 没有执行，因此最后一次正式语义关系错误率仍为 `0.250000`，完整 P0-8D 继续 `NO_GO_L2_LOCAL_SHADOW`。

## 2. 实际改动

1. `skills_graph_analyzer.py`
   - 关系小节改为行级状态解析，支持 `###`、bold/plain list、table row 与 standalone bold marker；
   - category 只由显式前置/延伸/组合 marker 切换，horizontal rule、非 canonical 关系和 fenced block 不进入关系桶；
   - Wikilink 与 Markdown link 不允许跨换行匹配，避免坏链接吞掉下一条合法关系；
   - 删除“整个关系章节复制到兜底桶”的泄漏路径。
2. `skill_graph.py`
   - `_hop_ambiguity()` 使用 logical relation signature；互逆 extension/prerequisite 是同一 ordered dependency；
   - 同方向 extension/prerequisite、双向冲突和 combinable 冲突仍返回 `pending_owner_review`；
   - `_compile_edges()`、snapshot、audit quality schema 与 raw provenance 未改。
3. `skill_graph_shadow_evaluation.py`
   - 新增严格、失败关闭的 relation label overlay loader；
   - 校验 base suite file/content SHA、R2-B decision file/queue SHA、3/3 case/review/端点/方向/type 和 mutation policy；
   - 只允许改变 `path_cases[].accepted_relation_types`，其余题集、问题、阈值和 rationale 保持不变。
4. 新增 8 项 RED→GREEN 回归测试、三项受控 overlay 与本地证据 artifacts。

没有修改任何 Skill 卡、当前 `playbook/`、`paper2skills-services/capabilities.json`、原 suite、R2-A queue、R2-B decisions 或生产资产。

## 3. TDD 证据

### RED

- list-bold / plain list 的前置桶错误包含后续延伸与组合链接；
- table relation row 被全章节 fallback 混入错误 bucket；
- standalone bold marker 的三个 bucket 全部为空；
- 未闭合 Wikilink 生成跨行伪 Skill ID，并吞掉下一条合法延伸关系；
- 互逆 extension/prerequisite 被错误报告为多关系 ambiguity；
- owner-approved overlay loader 不存在，无法 exact-bind 三项标签。

首次聚焦运行结果为 `6 failed`；补充真实全库审计发现的 standalone bold 与坏 Wikilink 后，各自先观察到独立 RED。

### GREEN

- 最终新增契约：`8/8` PASS；
- 完整 MAS：`175 passed / 88 subtests passed`；
- Playbook generator：`55 passed / 18 subtests passed`；
- 变更文件 `py_compile`：PASS；
- `skill_graph.py`、overlay loader 与新增测试 Pyright：`0 errors`。

Analyzer 全文件 Pyright 仍在未改动的 gap-analysis 区域报告 6 个类型错误（当前行 549、567、587）；本门禁未为制造全绿而扩大到无关代码。

## 4. 全图前后量化

| 指标 | R2-C 前 | 隔离候选 | 净变化 |
|---|---:|---:|---:|
| Nodes | 1374 | 1374 | 0 |
| Raw edge rows | 16163 | 10188 | -5975 |
| Static valid edges | 15498 | 9694 | -5804 |
| Runtime exposed edges | 12260 | 6783 | -5477 |
| Prerequisite rows | 5691 | 2282 | -3409 |
| Extension rows | 3930 | 1922 | -2008 |
| Combinable rows | 6542 | 5984 | -558 |
| Runtime duplicate rows | 3214 | 2890 | -324 |
| Self-loop rows | 24 | 21 | -3 |
| Dangling rows | 665 | 494 | -171 |

旧解析器在只读重放中精确复现 16163 行基线。多重集对账为删除 6098 行、补回 123 行，净减少 5975 行；新增行来自此前被 fallback/格式顺序遮蔽的明确 table、standalone marker 或后续合法链接，不是凭空补边。

关系章节中“存在 Skill 链接但解析结果为空”的卡片为 0。前置/延伸同卡可疑重叠从 820 节点/3327 链接降为 13/13；仍有 13 个 prerequisite/extension、21 个 prerequisite/combinable、10 个 extension/combinable source-declared 残留重叠，均保持未自动裁决。

候选 Runtime audit 为 `pass_with_quarantine`：21 self-loop、494 dangling、0 unknown relation，共 515 quarantined edge。这不等于图质量全绿。

## 5. Owner case 与标签绑定

| Case | Overlay label | Runtime selected | Ambiguity |
|---|---|---|---|
| Demand Quantile → Safety Stock | `extension` | `extension` | none |
| Identified MMM → DARA Optimizer | `extension` | `extension` | none |
| Auto Tagging → Tag Quality KPI | `extension` | `extension` | none |

Auto Tagging case 的反向 prerequisite 声明仍保留在 snapshot provenance；查询层只是不再把它误判为第二种逻辑顺序。

以上是三项 owner case 的结构探针，不是 12-case R3 正式 shadow evaluation，也没有计算或更新正式门禁指标。

## 6. Exact evidence binding

| 证据 | SHA-256 / ID |
|---|---|
| Base suite 文件 | `e8677653abb124bf26b06efcfeb54e8175bc7a944baabe773a0d8495f9bfacc2` |
| Base suite canonical content | `15d44d190cc0d1fae690465fb6b55629e688d088a288d814ea4ad5d0d1fd25f7` |
| R2-B decisions | `a066c1488f8c45e17328b994e26f82d95109d19f5eddc5bf04c1b8730524ed03` |
| R2-A queue | `1000a1eeb87f807dcddacec23e632c949fb41e03c28853130d06fad819c93a8c` |
| Relation label overlay | `157b7f57c8eda1a8473226e84adc5489809ba94cee37b7dca161ac247e08ed14` |
| Effective suite content | `bffe5f3e87d6c2d320a197de7c9b5b2835a6571bc556733530affb9914c7cfdb` |
| Candidate graph build | `p2s-sg-4f69e8ecba20bffe` |
| Candidate graph content | `4f69e8ecba20bffe4ddf2bc6c4a596cee1f2c3bbcda699e3830a690559109d11` |
| Candidate build report | `9f9dcf80063d6efaa550597190d622336a11e4b97b2d50f49761da2aaa910740` |
| Candidate Runtime file | `3b816db7082db66385995e93bc1d686645891dff5e7741aa53e08a1bad6e53f6` |
| Candidate Runtime audit | `14cd20e2289a8088dd6fff6902a86960da6962eeb5dd195e48e852009e3d4155` |
| Candidate graph-data | `013fbfc6877ce8b9c2b730eed576cb2294112ec5150d03bf3ae362739e27100f` |
| `paper-skills-graph` Skill | `0be8a0f29b687423b75997de13e5cb169d545ec6b578148e48b730dd8c8298c3` |

两次隔离构建固定 `SOURCE_DATE_EPOCH=1787385600`，上述四个候选文件逐字节一致；临时输出已删除。

## 7. 保护边界与治理影响

构建前后：

- 当前 `playbook/`：1561 文件 / 71387480 bytes，整树 SHA 均为 `63551a2438592348b0f7cdf01ba2316d5ee7cb373ae890e6eb461eeb175e8c44`；
- `capabilities.json`：`27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`；
- base suite 与 R2-B decisions SHA 均未变化；
- SSH、部署、重启、生产读取、客户数据、秘密、模型/飞书调用和外部副作用均为 0。

P0-8C 原 queue 精确绑定旧图 `p2s-sg-9f821a9e25eb518d`；候选图为 `p2s-sg-4f69e8ecba20bffe`。因此原 queue 必须作为历史证据保持不可变，不能复用于候选图；在任何候选复用或晋级前需重新编译 exact-build governance queue。

当前目录没有 `.git`，无法提供 branch、dirty worktree、commit 或 git diff 证据。

## 8. 事实、推断与未完成项

### 已确认事实

- R2-C 三类解析根因、Runtime 伪歧义和三项 owner 标签处置均有新鲜本地测试与隔离构建证据。
- 3 个 owner case 在候选图中选择 `extension` 且没有 ambiguity。
- 当前 playbook、能力真值、原 suite、Skill 卡与生产均未变化。

### 合理推断

- 大部分边数下降来自旧 fallback 把后续分类链接重复注入前置/延伸/组合桶；多重集重放与同卡 overlap 降幅支持该解释。
- 查询层归一化比编译期折叠更稳健，因为它不破坏 P0-8C raw-edge 审计和 provenance 契约。

### 未完成或不确定项

- R3 未执行；不能声称正式语义关系错误率已从 `0.250000` 降低或完整 P0-8D 已 PASS。
- 13/21/10 个 source-declared 残留 overlap、21 self-loop 与 494 dangling 仍需后续 exact-build 治理，不应自动修正。
- P0-8C 候选治理队列尚未重编译。
- P0-8E、部署、生产验证和候选 Skills 启用均未执行且未授权。

本批结论把握：**高（限 R2-C 本地关系修复、结构探针和隔离构建）**；对完整 R3 指标与真实 Agent 效果没有新结论。

## 9. 下一独立门禁

下一步为 **P0-8D-R3 controlled shadow re-evaluation**：固定候选 Runtime Graph，复用原 suite 文件/content SHA 与原阈值，只应用本次 exact-bound 三项 relation label overlay，完整重跑既定题集。不得删除 case、追加未裁决标签、放宽阈值、部署或启用候选 Skills。

R3 通过也不会自动授权 P0-8E；候选 P0-8C governance queue 仍须在任何晋级决定前按 exact graph 重新编译。
