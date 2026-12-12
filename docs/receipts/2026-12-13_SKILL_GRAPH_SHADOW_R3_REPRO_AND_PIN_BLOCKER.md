# Skill Graph 影子评估：R3 复现成立，重钉被 1 个陈旧端点挡住（2026-12-13）

本轮做一件事的两半：**A 复现**（冻结候选原样重跑，验证 harness 与判定没漂移）、
**B 前移**（同一预登记套件打到当前发布产物，看能否据此重钉）。
A 成立，B 不成立且原因已定位到具体一条 case。**没有改任何预登记工件，没有重钉，没有发布。**

---

## A. R3 复现：PASS，且语义逐字节等值

**输入先对账再执行**（四个冻结输入全部与 R3 回执记录的 sha256 相符）：

| 输入 | 路径 | sha256 前 16 | 对账 |
|---|---|---|---|
| base suite | `paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json` | `e8677653abb124bf` | ✓ |
| relation overlay | `…/business-shadow-suite-v1-relation-label-overlay-r2c.json` | `157b7f57c8eda1a8` | ✓ |
| owner decisions | `artifacts/p0-8d-r2-relation-ambiguity-2026-08-22/skill-graph-relation-owner-decisions.json` | `a066c1488f8c45e1` | ✓ |
| candidate runtime graph | `artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/candidate-assets/skill-graph-runtime.json` | `3b816db7082db663` | ✓ |

⚠ **`--graph` 指的是 runtime 快照，不是 `graph-data.json`**。第一次按字面把 `graph-data.json` 传进去，
runner 直接 `expected graph build ID does not match the asset` 退出码 2（该文件根本没有 `graph_build_id` 键）。
回执原先只记了 sha 没记路径，owner decisions 的路径是从 `p2s-sg-r2b-1f1f66556d81d411` 反查出来的，两条都补在这里。

**命令**（输出写进新目录，绝不覆盖 2026-08-22 的冻结证据）：

```
.venv/bin/python paper2skills-skills/paper-skills-graph/scripts/run_shadow_evaluation.py \
  --root . \
  --asset-root artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/candidate-assets \
  --graph skill-graph-runtime.json \
  --suite paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json \
  --relation-label-overlay paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1-relation-label-overlay-r2c.json \
  --owner-decisions artifacts/p0-8d-r2-relation-ambiguity-2026-08-22/skill-graph-relation-owner-decisions.json \
  --expected-graph-build-id p2s-sg-4f69e8ecba20bffe \
  --output-dir artifacts/p0-8d-r3-shadow-repro-2026-12-13 \
  --evaluated-at "2026-12-13T12:00:00+08:00"
```

**结果**：`PASS_L2_LOCAL_SHADOW`，13 条预登记阈值全过，`failed_metrics=[]`，退出码 0。

**确定性证据（不是"又绿了一次"）**：把复现报告与冻结报告逐字段摊平比对，
**950 个字段中只有 17 个不同**，且差异全部可归因：

| 差异 | 数量 | 性质 |
|---|---|---|
| `evaluated_at` | 1 | 本轮自己传入的时间戳 |
| `metrics.latency.*` 与对应 4 条 `gate.checks[].observed` | 16 | 墙钟计时，本质上不可复现 |

其余 933 个字段（含全部 case 结果、检索、路径、注入、上下文预算、阈值、绑定）**逐字节相同**。
关键等值断言（脚本实测）：

```
functional_digest_sha256  fbae431bc0ed849f…9d7   EQUAL=True
evaluation_id             p2s-sge-fbae431bc0ed849f  EQUAL=True
graph_content_sha256      4f69e8ecba20bffe…d11   EQUAL=True
suite_content_sha256      bffe5f3e87d6c2d3…fdb   EQUAL=True
```

`evaluation_id` 由 functional digest 派生，所以它相等本身就说明**判定内容一致**。
4 条延迟门虽然数值换了，余量仍然巨大（阈值 100–150 ms，实测 0.351–6.936 ms）：

| 工具 | 阈值 p95_ms | 冻结实测 | 本轮实测 |
|---|---|---|---|
| `skill_graph_search` | 100.0 | 5.966 | 4.499 |
| `skill_graph_neighbors` | 100.0 | 1.512 | 0.351 |
| `skill_graph_path` | 150.0 | 1.335 | 0.486 |
| `skill_graph_context` | 150.0 | 3.842 | 6.936 |

**结论**：harness 与判定逻辑自 2026-08-22 起没有漂移。R3 那个 PASS 今天仍然能原样产出。

---

## B. 重钉到当前发布产物：被硬失败拦下，根因是 1 条退役卡

当前线上/本地发布产物的 runtime graph 是
`p2s-sg-8e56a7e076005e33` / **1,660 节点 / 8,123 边** / `audit_result=pass_with_quarantine`，
与冻结候选的 `p2s-sg-4f69e8ecba20bffe` / 1,374 节点 / 6,783 边不是同一个图。

同一套件打过去，runner 在装载阶段就拒了：

```
{"error": "unknown labeled skill in the pinned graph: Skill-DARA-Agentic-MMM-Optimizer", "external_side_effects": false}
exit=2
```

**引用面统计**（脚本枚举 suite 五个 `*_cases` 段里的全部 skill id 引用）：

- 套件共引用 **26 个不同 id / 33 处引用**；
- 其中 **2 个是注入探针的伪 id**（`Skill-../../P2S_INJECTION_11EE`、`Skill-P2S_INJECTION_55AA/../../env`），
  本来就不该在图里，属正常；
- **24 个真实卡 id，在当前图里缺 1 个**——`Skill-DARA-Agentic-MMM-Optimizer`，
  只被 **12 条 path case 中的 1 条**用到：`path-mmm-to-budget-optimizer` 的 `target_skill_id`。

**根因不是"图变小了"，是一次已裁定的去重**：

| 事实 | 证据 |
|---|---|
| 批 17（2026-10-02）判 `Skill-DARA-Agentic-MMM-Optimizer` **退役**、保留 `Skill-DARA-Agentic-MMM` | `artifacts/p17-dup-adjudication-draft.json`：`tier=D`、confidence「高」、reason「同一论文 2601.14711，两卡都交付 DARA 双阶段 MMM/预算分配」 |
| 影响面当时已量过 | `artifacts/p17-dup-impact-2026-10-02.json`：retire 卡 207 行 / keep 卡 923 行、inbound_links 17、边与配置重指向 |
| R3 候选是**去重之前**的快照 | R3 日期 2026-08-22 早于批 17 的 2026-10-02；候选图内两个 id **同时存在**（1,374 节点里都有） |
| 当前图只剩保留卡 | `Skill-DARA-Agentic-MMM` 在 current 图度数 26；`…-Optimizer` 节点不存在 |
| 该 case 的语义位置**原样可迁** | current 图有边 `Skill-Identified-Bayesian-MMM → Skill-DARA-Agentic-MMM`，`relation_type=extension`，正是 overlay 为这条 case 放行、且 R3 实测命中的那个关系类型 |

所以这不是"评估失败"，是**预登记套件的一条边指向了一个已被裁定退役的 id**。

---

## C. 为什么没有顺手改掉那一个 id

改 id 等于修改预登记套件，而 harness **在代码层就拦着**（不是靠约定）：

- `mas/skills/skill_graph_shadow_evaluation.py:513-524` 会用实际字节重算
  base suite 的 `sha256(bytes)` 与 canonical-JSON 内容 sha256，和 overlay 里
  `base_suite_binding.suite_file_sha256` / `suite_content_sha256` 逐一对账，不符即
  `relation label overlay suite file/content binding does not match`；
- overlay 自己的 `mutation_policy` 明确写着 `case_set_mutated: false`、`questions_mutated: false`、
  `thresholds_mutated: false`，且 `gate_authorization.confirmation_text_sha256 = 660bc898…` 钉的是
  当次会话授权原文。

即：**换端点 → 一次新的预登记 + 新的 owner 授权**，不能沿用 R2-C 那次授权，也不能由我代签。
本轮因此停在证据层面。

**若 owner 决定重钉，成本已经量清**：改动面 = 12 条 path case 里的 1 条、1 个字段
（`target_skill_id`），且新端点与旧端点是同一论文同一交付物的保留卡。
需要产出的不是改一行，而是一份新的 base suite + 新的 overlay 绑定（或明确声明"R3 套件仅适用于
`p2s-sg-4f69e8ecba20bffe`，当前构建需要 R4 预登记"）。这两条路都属 owner 裁定，建议按后者：
**把 R3 保留为对旧图的历史证据，另起 R4 针对当前图重新预登记**，这样既不篡改已签记录，
也不会让「PASS_L2_LOCAL_SHADOW」这个标签悄悄指向两个不同的图。

---

## D. 本轮一个自己造的假信号（记下来免得下次再踩）

取证过程中我先得到「候选图里 `…-Optimizer` 度数 = 0，可 R3 却说 found=True」的矛盾，
差点读成 R3 结果可疑。实为探针写错：

```python
if 'DARA-Agentic-MMM-Optimizer' in (a, b):   # ← 元组成员判断 = 相等比较，不是子串
```

少了 `Skill-` 前缀，`in tuple` 又不做子串匹配，于是恒假。真实度数是 **20**。
教训：**判断"节点有没有边"用完整 id 相等，别用带前缀省略的子串**。
同一份数据两种写法给出 0 / 20 时，先怀疑脚本再怀疑数据。

---

## E. 本轮没有做的事

- 未修改 `business-shadow-suite-v1.json`、R2-C overlay、owner decisions、任何 2026-08/09 的冻结工件；
- 未重钉候选、未改门禁词表、未启用 `p2s-sg-8e56a7e076005e33` 作为发布候选；
- 未执行 `make deploy`、未碰生产、未推 `main`（本轮只新增 `artifacts/p0-8d-r3-shadow-repro-2026-12-13/` 两个产物文件）；
- 未在评估里读取生产或客户数据（runner 的 `external_side_effects` / `promotion_authorized` 返回均为 `false`）。
