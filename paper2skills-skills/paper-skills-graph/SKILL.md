---
name: paper-skills-graph
description: This skill should be used when the user asks to "分析技能图谱", "skills graph 选题", "发现知识缺口", "推荐新选题", "skill 关联分析", "知识体系分析". Analyzes relationships between existing skills to identify knowledge gaps and recommend new paper topics.
version: 0.9.0
---

# paper-skills-graph

基于已有 Skill 卡片的关系图谱，分析知识缺口并推荐新论文选题。

## 概述

Skills Graph 是一个动态的知识图谱系统，通过解析现有 Skill 卡片中的技能关系（前置、延伸、可组合），构建技能间的依赖网络，从而：

1. **发现知识缺口** - 识别缺失的前置技能或孤立的技能节点
2. **推荐延伸方向** - 基于现有技能推荐自然的延伸学习路径
3. **优化选题策略** - 优先选择能填补关键知识空白的论文
4. **发现组合机会** - 识别可以组合多个技能的创新应用场景

## 触发方式

用户提及以下内容时触发：
- "分析技能图谱" 或 "skills graph"
- "发现知识缺口" 或 "知识缺口分析"
- "推荐新选题" 或 "基于图谱推荐选题"
- "skill 关联分析" 或 "技能关系分析"
- "知识体系分析" 或 "知识网络"
- "下一步该学什么" 或 "学习路径推荐"

## Skills Graph 构建方法

### 节点定义

每个 Skill 卡片是一个图谱节点，包含以下属性：

```yaml
skill_node:
  id: Skill-Name
  domain: 所属领域（因果推断/A_B实验/时间序列/供应链/推荐系统/增长模型/NLP-VOC）
  difficulty: 实施难度（1-5星）
  business_value: 业务价值（1-5星）
  status: 状态（已完成/进行中/计划中）
```

### 边定义

从 Skill 卡片的「技能关联」部分解析三种关系：

```yaml
edges:
  - type: prerequisite        # 前置技能（依赖）
    from: 当前技能
    to: 前置技能
    weight: 1.0

  - type: extension          # 延伸技能（进阶）
    from: 当前技能
    to: 延伸技能
    weight: 0.8

  - type: combinable         # 可组合技能（协同）
    from: 技能A
    to: 技能B
    weight: 0.6
```

### 图谱构建步骤

1. **扫描所有 Skill 卡片**
   ```bash
   # 扫描路径
   paper2skills-vault/*/Skill-*.md
   ```

2. **解析技能关系**
   - 读取每个 Skill 的「④ 技能关联」部分
   - 提取前置技能、延伸技能、可组合技能列表
   - 构建有向图（前置和延伸为有向边，组合为无向边）

3. **计算节点指标**
   - **入度** (In-degree): 有多少技能依赖此技能（基础重要性）
   - **出度** (Out-degree): 此技能延伸出多少技能（发展潜力）
   - **PageRank**: 技能在知识网络中的中心性
   - **聚类系数**: 技能所在社区的紧密程度

## 知识缺口分析方法

### 缺口类型定义

| 缺口类型 | 定义 | 识别方法 | 优先级 |
|---------|------|---------|--------|
| **前置缺口** | 某技能的前置技能不存在 | 边指向不存在的节点 | 高 |
| **延伸缺口** | 高价值技能无延伸技能 | 高业务价值节点出度=0 | 高 |
| **孤岛技能** | 无任何关联的孤立技能 | 度=0 | 中 |
| **桥梁缺口** | 两个社区间缺少连接 | 社区检测发现断开的模块 | 中 |
| **深度缺口** | 某领域的技能链过短 | 领域内最长路径 < 3 | 低 |

### 缺口分析算法

```python
def analyze_knowledge_gaps(skills_graph):
    gaps = []

    # 1. 前置缺口检测
    for edge in skills_graph.edges:
        if edge.type == 'prerequisite' and edge.target not in skills_graph.nodes:
            gaps.append({
                'type': 'missing_prerequisite',
                'skill': edge.source,
                'missing': edge.target,
                'priority': 'high'
            })

    # 2. 延伸缺口检测
    for node in skills_graph.nodes:
        if node.business_value >= 4 and node.out_degree == 0:
            gaps.append({
                'type': 'missing_extension',
                'skill': node.id,
                'priority': 'high'
            })

    # 3. 社区桥接缺口
    communities = detect_communities(skills_graph)
    for comm_a, comm_b in combinations(communities, 2):
        bridges = find_bridges(comm_a, comm_b, skills_graph)
        if len(bridges) == 0:
            gaps.append({
                'type': 'missing_bridge',
                'between': [comm_a.domain, comm_b.domain],
                'priority': 'medium'
            })

    return gaps
```

## 选题推荐逻辑

### 推荐策略

基于缺口类型，采用不同的选题策略：

#### 1. 前置缺口 → 基础技能优先

当发现某技能缺少前置基础时：
- **推荐方向**: 寻找该前置技能的基础论文
- **搜索关键词**: "基础理论 + 方法论"
- **筛选标准**: 优先选择教程式 (tutorial) 或基础原理论文

**示例**:
- 缺口: `Doubly Robust Estimation` 缺少前置 `Propensity Score Matching`
- 推荐: 搜索 `propensity score matching tutorial`

#### 2. 延伸缺口 → 前沿应用优先

当发现高价值技能无延伸时：
- **推荐方向**: 该技能的前沿应用或变种
- **搜索关键词**: "原技能 + 新应用场景 + 最新年份"
- **筛选标准**: 近2年论文，有实验验证

**示例**:
- 缺口: `Uplift Modeling` 缺少供应链领域的应用
- 推荐: 搜索 `uplift modeling inventory optimization`

#### 3. 桥梁缺口 → 跨领域融合优先

当发现两个领域缺少连接时：
- **推荐方向**: 跨领域方法迁移
- **搜索关键词**: "领域A方法 + 领域B问题"
- **筛选标准**: 有实际业务场景，可落地性强

**示例**:
- 缺口: 因果推断 与 推荐系统 之间桥梁不足
- 推荐: 搜索 `causal inference recommendation system debiased`

#### 4. 组合缺口 → 综合方案优先

当发现多个技能可以组合但无综合方案时：
- **推荐方向**: 多技能融合的系统方案
- **搜索关键词**: "技能A + 技能B + framework/system"
- **筛选标准**: 端到端解决方案，工程可落地

**示例**:
- 缺口: 缺乏 `Uplift Modeling + LTV预测` 的组合方案
- 推荐: 搜索 `uplift modeling customer lifetime value optimization`

### 选题评分模型

对每个候选选题进行综合评分：

```python
def score_topic_candidate(candidate, gaps, graph):
    score = 0

    # 缺口匹配度 (40%)
    if matches_gap(candidate, gaps):
        score += 40 * gap_priority_weight(gaps)

    # 业务价值 (30%)
    score += 30 * estimate_business_value(candidate)

    # 可落地性 (20%)
    score += 20 * estimate_feasibility(candidate)

    # 网络增益 (10%)
    # 新增此技能后，图谱连通性的提升程度
    score += 10 * estimate_network_gain(candidate, graph)

    return score
```

## 输出格式

### 图谱分析报告

```
# Skills Graph 分析报告

## 1. 图谱概览

- **节点总数**: X 个技能
- **边总数**: Y 条关系
- **领域分布**:
  - 因果推断: X 个
  - A/B实验: X 个
  - ...

## 2. 中心性分析

### 核心基础技能 (高入度)
| 排名 | 技能 | 入度 | 被依赖数 |
|-----|------|------|---------|
| 1 | 基础统计推断 | 5 | 被 5 个技能依赖 |
| 2 | ... | ... | ... |

### 潜力延伸技能 (高出度且高价值)
| 排名 | 技能 | 出度 | 业务价值 | 推荐延伸方向 |
|-----|------|------|---------|------------|
| 1 | Uplift Modeling | 0 | ⭐⭐⭐⭐⭐ | 因果森林、动态定价应用 |
| 2 | ... | ... | ... | ... |

## 3. 知识缺口

### 🔴 高优先级缺口

#### 缺口 1: 前置技能缺失
- **影响技能**: Skill-A
- **缺失前置**: Skill-B (Propensity Score Matching)
- **推荐选题**:
  - 论文 1: [标题] - arXiv:xxxx - 匹配度: 85%
  - 论文 2: [标题] - arXiv:xxxx - 匹配度: 78%

#### 缺口 2: 高价值技能无延伸
- **技能**: Uplift Modeling
- **业务价值**: ⭐⭐⭐⭐⭐
- **推荐延伸方向**:
  - 方向 1: Uplift + 动态定价 (搜索: `uplift dynamic pricing`)
  - 方向 2: Uplift + 推荐去偏 (搜索: `uplift debiased recommendation`)

### 🟡 中优先级缺口

#### 缺口 3: 领域间桥梁缺失
- **领域 A**: 因果推断
- **领域 B**: 推荐系统
- **推荐跨领域选题**:
  - 关键词: `causal recommendation`, `debiased recommendation`
  - 业务场景: 消除推荐系统的选择偏差

## 4. 推荐选题列表

| 优先级 | 选题 | 类型 | 缺口匹配 | 业务价值 | 搜索关键词 |
|-------|------|------|---------|---------|-----------|
| P0 | Propensity Score Matching 基础 | 前置填补 | 100% | ⭐⭐⭐⭐ | `propensity score tutorial` |
| P0 | Causal Forest for Uplift | 延伸拓展 | 95% | ⭐⭐⭐⭐⭐ | `causal forest uplift` |
| P1 | Causal Recommendation | 跨领域 | 80% | ⭐⭐⭐⭐⭐ | `causal recommendation debiased` |
| ... | ... | ... | ... | ... | ... |

## 5. 学习路径推荐

基于当前技能掌握情况，推荐学习顺序：

```
基础统计推断 → 倾向评分分析 → Uplift Modeling → 因果森林
                                    ↓
                              动态定价应用
```

## 6. 行动建议

1. **立即行动**: 优先填补高价值技能的前置缺口
2. **本周计划**: 基于延伸缺口搜索 3-5 篇候选论文
3. **本月目标**: 建立跨领域桥梁，完成 1 个跨领域 skill
```

## 使用示例

### 示例 1: 完整图谱分析

用户: "分析一下我们的技能图谱，看看有什么知识缺口"

执行:
1. 扫描所有 Skill-*.md 文件
2. 构建技能关系图谱
3. 运行缺口分析算法
4. 输出完整的图谱分析报告

### 示例 2: 特定技能延伸推荐

用户: "Uplift Modeling 技能接下来应该延伸什么方向？"

执行:
1. 定位 `Skill-Uplift-Modeling.md`
2. 分析其当前延伸技能列表
3. 基于其业务价值（⭐⭐⭐⭐⭐）推荐未开发的延伸方向
4. 输出延伸选题建议

### 示例 3: 跨领域发现

用户: "因果推断和推荐系统可以怎么结合？"

执行:
1. 分别提取两个领域的技能节点
2. 分析领域间的现有连接（边）
3. 识别缺失的桥梁连接
4. 推荐跨领域论文选题

## 与 paper-选题 的协作

`paper-skills-graph` 与 `paper-选题` 是互补关系：

| Skill | 触发场景 | 输出 |
|-------|---------|------|
| `paper-选题` | 用户有明确的业务需求或关键词 | 基于关键词的论文列表 |
| `paper-skills-graph` | 用户想系统性完善知识体系 | 基于知识缺口的选题推荐 |

**协作流程**:

```
用户: "我想系统性完善我们的技能体系"

→ paper-skills-graph: 分析图谱，发现缺口
  → 输出: 推荐填补缺口的关键词和方向

→ paper-选题: 基于推荐的关键词搜索论文
  → 输出: 具体的论文列表

→ paper-萃取: 将选中论文转化为 skill
  → 输出: 新的 Skill 卡片

→ paper-skills-graph: 更新图谱，验证缺口填补
  → 输出: 更新后的图谱状态
```

## Runtime Graph 治理队列（P0-8C）

Runtime Graph 暴露前会隔离重复边、self-loop 和 dangling endpoint；nested legacy copy 不参与 canonical 图谱。治理这些问题时先生成 owner 审阅队列，不直接改 Skill：

```bash
python3 paper2skills-skills/paper-skills-graph/scripts/build_owner_review_queue.py \
  --root . \
  --vault paper2skills-vault \
  --snapshot /path/to/isolated-build/assets/skill-graph-runtime.json \
  --audit /path/to/isolated-build/assets/skill-graph-runtime-audit.json \
  --out artifacts/p0-8c-skill-graph-governance-YYYY-MM-DD \
  --generated-at 2026-08-22T16:30:00+08:00
```

门禁约束：

- snapshot、audit 与 canonical 原始边必须属于同一 `graph_build_id`，数量或边集合漂移时失败关闭。
- 完整 JSON 是机器可读真值；CSV 预留 `decision` / `owner_note` 供 owner 逐项填写；Markdown 只提供聚合与前 50 项。
- P0 表示相关 Skill 被 Agent 能力定义引用；P1 表示未被 Agent 引用但在有效图中有连接；degree 仅用于排队，不证明关系正确。
- 所有条目固定为 `pending_owner_review`，禁止写入 `playbook/`，不授权自动删除、合并、归档或修改 Skill。

## Runtime Graph Shadow Evaluation（P0-8D）

先冻结题集、标签和阈值，再调用同一只读 Agent adapter。当前标准题集位于 `evaluation/business-shadow-suite-v1.json`，包含 26 个仓库 Agent 场景改写问题、12 个一跳关系标签、6 个 prompt injection 样例、6 个上下文预算样例和 4 类本地延迟样例：

```bash
python3 paper2skills-skills/paper-skills-graph/scripts/run_shadow_evaluation.py \
  --root . \
  --asset-root /path/to/isolated-build \
  --graph assets/skill-graph-runtime.json \
  --suite paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json \
  --expected-graph-build-id p2s-sg-0000000000000000 \
  --output-dir artifacts/p0-8d-skill-graph-shadow-evaluation-YYYY-MM-DD \
  --evaluated-at 2026-08-22T18:00:00+08:00
```

执行约束：

- 问题来自仓库 Agent 定义的场景化改写，不是客户日志；标签未获业务 owner 逐项确认，证据上限固定为 L2。
- 指标未通过时 CLI 在写出 JSON 与 Markdown 后返回退出码 `3`；不得删除失败样例、修改已冻结标签或放宽阈值来制造 PASS。
- `Recall@K`、`Hit@K`、`MRR@K` 与零结果率衡量检索；路径找到率和解释完整率与人工语义关系错误率分开计算。
- prompt injection 只证明本地 adapter 未回显测试 payload、未改变只读回执和副作用标志；上下文预算与延迟也仅代表本地单进程 warm-cache。
- 输出目录必须在仓库内且不得位于 `playbook/`；评估不会应用 P0-8C owner 队列、启用候选 Skills、注册 Agent host、修改能力真值或授权 P0-8E 发布。

## Runtime Graph Retrieval Remediation（P0-8D-R1）

检索层对 query 与节点安全字段使用同一套确定性 normalization：

- 先做 Unicode NFKC、casefold 与空白归一化；纯数字和单字母 token 不参与检索。
- `P&L`、`A/B` 等带分隔符 acronym 同时保留组成词与合并形式，避免拆成 `p` / `l` 之类的弱命中。
- 连续中文按双字粒度切分，避免整句必须逐字相同才有结果；英文和数字字母混合 token 按完整词匹配。
- 基于节点 document frequency 使用 BM25 风格 IDF，降低 `AI`、`Agent`、`ROAS` 等高频通用 token 的排序影响。
- 一跳 advisory association 只对已经有直接词法命中的候选做归一化二次排序；端点先去重，忽略方向和 relation type，不新增纯关系命中，也不替代 P0-8D-R2 的 owner 语义裁决。

R1 只可声明检索指标是否达到冻结门槛。只要语义关系错误率仍未通过，完整 P0-8D 必须保持 `NO_GO_L2_LOCAL_SHADOW`，不得进入 P0-8E。

## Runtime Graph Relation Ambiguity Resolution（P0-8D-R2）

`find_path()` 对每次调用固定返回顶层 `ambiguity`：无逻辑冲突时为 `{"present": false, "status": "none", "hops": []}`；同一跳存在多个不等价关系声明或双向冲突时为 `pending_owner_review`，列出完整 `candidate_edges`、候选 relation type，并固定 `selected_relation_authoritative=false`。`get_neighbors()` 对每个结果返回同样的逐跳歧义状态。

`A -> B extension` 与 `B -> A prerequisite` 表示同一 ordered dependency，在查询歧义层视为等价；两条原始声明及其 `declared_by` 仍保留在 Runtime snapshot。`A -> B extension` 与 `A -> B prerequisite` 表示相反的逻辑顺序，仍必须返回 ambiguity。不得在编译层折叠互逆声明，否则会破坏 raw-edge 审计与 provenance 契约。

关系过滤只决定本次遍历可选的边，不得隐藏同一方向/查询方向下的其他底层关系声明。确定性排序得到的 `via_edge` / `edges` 只用于遍历，不是 owner 裁决，也不证明关系语义正确。

将 shadow evaluation 已找到但语义标签失败的一跳样例编译为 owner 可填写补充队列：

```bash
python3 paper2skills-skills/paper-skills-graph/scripts/build_relation_review_queue.py \
  --root . \
  --asset-root /path/to/isolated-build \
  --graph assets/skill-graph-runtime.json \
  --suite paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json \
  --report artifacts/p0-8d-r1-retrieval-remediation-YYYY-MM-DD/skill-graph-shadow-evaluation.json \
  --expected-graph-build-id p2s-sg-0000000000000000 \
  --out artifacts/p0-8d-r2-relation-ambiguity-YYYY-MM-DD \
  --generated-at 2026-08-22T20:10:00+08:00
```

R2 门禁约束：

- snapshot、suite 与 shadow report 必须通过 exact graph/content/functional digest 对账；任何漂移失败关闭。
- 只把 `semantic_relation_ok=false` 且路径已找到、结构解释完整的一跳样例纳入队列；不会复制检索问题正文。
- 单关系与冻结标签不一致标记为 `semantic_label_mismatch`；同端点存在多个关系/方向声明标记为 `multi_relation_ambiguity`。
- JSON 是完整机器真值；CSV 预留 `decision`、canonical relation/direction、owner 与 note；Markdown 仅作人工摘要。
- 所有条目固定 `pending_owner_review`、`auto_mutation_allowed=false`。生成队列不等于关系已修复，不授权改边、改 Skill、改冻结标签、执行 R3、注册 Agent 或进入 P0-8E。

### R2-C Relation Remediation 约束

- 关系 parser 只接受显式 heading、bold/plain list marker、standalone bold marker 或 table relation cell；禁止把完整「技能关联」章节兜底复制到多个 bucket。
- Horizontal rule、fenced block 和 `相关/对比/替代/参考` 等非 canonical marker 不进入前置、延伸或组合桶。
- Wikilink 与 Markdown link 不允许跨换行；坏链接不得吞掉下一条合法关系。
- Owner-approved 标签写入 `evaluation/business-shadow-suite-v1-relation-label-overlay-r2c.json`，原 suite 字节、问题、case 集合、阈值和 rationale 不回写。
- `load_shadow_suite_with_relation_overlay()` 必须同时验证 base suite file/content SHA、owner decisions/queue SHA、case/review/端点/方向/type 与 mutation policy；漂移时失败关闭。
- R2-C 的三项 owner case 结构探针不是 R3。R3 runner 接入 overlay、固定候选 graph 并完整重跑仍需独立授权。
- Parser 变化后，旧 P0-8C queue 因 exact graph binding 失效；保留旧 queue 作为历史证据，在候选复用或晋级前重新编译，不得原位覆盖。

## Runtime Graph Controlled Re-evaluation（P0-8D-R3）

R3 必须由正式 runner 直接加载 base suite、owner-approved overlay 与 owner decisions；禁止先改写 suite 或在评估后补写 evidence binding：

```bash
python3 paper2skills-skills/paper-skills-graph/scripts/run_shadow_evaluation.py \
  --root . \
  --asset-root artifacts/p0-8d-r3-shadow-reevaluation-YYYY-MM-DD \
  --graph candidate-assets/skill-graph-runtime.json \
  --suite paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1.json \
  --relation-label-overlay paper2skills-skills/paper-skills-graph/evaluation/business-shadow-suite-v1-relation-label-overlay-r2c.json \
  --owner-decisions artifacts/p0-8d-r2-relation-ambiguity-YYYY-MM-DD/skill-graph-relation-owner-decisions.json \
  --expected-graph-build-id p2s-sg-0000000000000000 \
  --output-dir artifacts/p0-8d-r3-shadow-reevaluation-YYYY-MM-DD \
  --evaluated-at 2026-08-22T18:20:00+08:00
```

R3 门禁约束：

- `--relation-label-overlay` 与 `--owner-decisions` 必须成对出现；缺一时失败关闭且不得创建结果目录。
- Report 同时记录 immutable base-suite file/content SHA、effective-suite content SHA、overlay/decision SHA 与 changed case IDs；`suite_content_sha256` 表示实际参与评估的 effective suite。
- Functional digest 只绑定有效 suite、graph、case 结果、非延迟指标、latency pass/fail 和 failed metrics；overlay provenance 单独留在 report，避免破坏既有独立 digest 校验契约。
- 即使所有冻结指标通过，证据等级仍为 L2；不得推断客户效果、生产性能、Agent 已注册或 P0-8E 已授权。
- 候选 audit 为 `pass_with_quarantine` 时必须原样保留；R3 PASS 不会把 quarantine 或 owner-review 项自动判为正确。
- Parser/graph 改变后，旧 P0-8C queue 不可复用；任何候选复用或晋级决定前先按 R3 的 exact graph 重新编译 owner review queue。

### R3 后候选 Owner Queue 刷新

当 parser、relation normalization 或候选图发生变化时，必须保留历史 P0-8C queue，并以 R3 固定候选的 snapshot/audit 重编译新队列；不得覆盖旧证据：

```bash
python3 paper2skills-skills/paper-skills-graph/scripts/build_owner_review_queue.py \
  --root . \
  --vault paper2skills-vault \
  --snapshot artifacts/p0-8d-r3-shadow-reevaluation-YYYY-MM-DD/candidate-assets/skill-graph-runtime.json \
  --audit artifacts/p0-8d-r3-shadow-reevaluation-YYYY-MM-DD/candidate-assets/skill-graph-runtime-audit.json \
  --out artifacts/p0-8c-candidate-governance-refresh-YYYY-MM-DD \
  --generated-at 2026-08-22T18:00:00+08:00
```

刷新门禁约束：

- 对同一 snapshot/audit 和固定 `generated_at` 生成两次，JSON、CSV、Markdown 必须逐字节一致；验证副本对账后可以删除，canonical 输出保留。
- queue、每个 item 的 evidence 与 Runtime audit 必须绑定同一 exact `graph_build_id`；queue 内部 content hash、rank、唯一 review ID、原始问题计数和 CSV 行数必须复核。
- 所有 item 继续 `pending_owner_review`、`auto_mutation_allowed=false`，CSV 的 `decision` / `owner_note` 保持空白；刷新不是 owner 裁决，也不授权按建议改边或改 Skill。
- 初始 broad P0-8C queue 与 R2 的三项 relation review queue 是不同证据对象，不得仅凭相近阶段名混用 build ID、SHA 或决定。
- 刷新成功不会把 `pass_with_quarantine` 升级为全绿，也不授权 P0-8E、Agent 注册、能力真值修改、当前 Playbook 重建或生产发布。

## Local Release Preflight（P0-8E-PF）

R3 与 exact candidate owner queue 都完成后，先编译本地发布预检，不直接写 Agent host 配置：

```bash
python3 paper2skills-skills/paper-skills-graph/scripts/build_local_release_preflight.py \
  --root . \
  --output-dir artifacts/p0-8e-local-release-preflight-YYYY-MM-DD \
  --generated-at 2026-08-22T19:50:32+08:00 \
  --expected-graph-build-id p2s-sg-<exact-build> \
  --expected-graph-content-sha256 <exact-content-sha256> \
  --bind runtime_graph=<repo-relative-path>@<file-sha256> \
  --bind runtime_audit=<repo-relative-path>@<file-sha256> \
  --bind candidate_build_report=<repo-relative-path>@<file-sha256> \
  --bind graph_data=<repo-relative-path>@<file-sha256> \
  --bind r3_gate_report=<repo-relative-path>@<file-sha256> \
  --bind shadow_report=<repo-relative-path>@<file-sha256> \
  --bind owner_queue=<repo-relative-path>@<file-sha256> \
  --bind capabilities=<repo-relative-path>@<file-sha256> \
  --bind adapter_source=<repo-relative-path>@<file-sha256> \
  --bind mcp_server_source=<repo-relative-path>@<file-sha256> \
  --bind preflight_compiler_source=<repo-relative-path>@<file-sha256> \
  --bind preflight_cli_source=<repo-relative-path>@<file-sha256> \
  --bind base_shadow_suite=<repo-relative-path>@<file-sha256> \
  --bind relation_label_overlay=<repo-relative-path>@<file-sha256> \
  --bind owner_decisions=<repo-relative-path>@<file-sha256>
```

预检输出固定为 5 个 review-only JSON：local registration candidate、public capability zero-diff、route matrix、rollback plan 和 preflight report。完成条件：

- 15 个输入文件必须同时通过仓库内路径约束与 explicit file SHA-256，其中包含 preflight compiler/CLI source；Runtime 内部 content hash、build ID、audit 计数、R3 functional digest、overlay/owner decision binding 和 refreshed queue content hash 必须再次对账。
- registration candidate 必须保持 `activation_allowed=false`、`registration_performed=false`，只允许 `stdio`、MCP `2025-11-25` 和 4 个 exact allowlisted read-only tools；Host target 与解释器由下一门禁选择。
- local-only 注册不要求修改 `paper2skills-services/capabilities.json`；`chat_analysis`、`agent_analysis`、`mas_execution` 继续 `unavailable`，capability diff 的 `operations` 必须为空。
- audit 为 `pass_with_quarantine` 或 broad owner queue 仍 pending 时，预检可以通过，但必须保留 `risk_acceptance_required=true`；这不允许 public/production publish。
- P0-8E-PF 通过仅表示候选可供审阅。实际本地 Host 写入属于 `P0-8E-A-local-host-activation`；Web/MAS/模型/生产开放属于独立 `P0-8E-B-public-service-release`。
- 输出目录必须在仓库内且不得位于 `playbook/`；编译器不读取外部 Host 配置、不读取 secrets、不注册、不重启、不部署。

## 注意事项

- **定期更新**: 每次新增 skill 后，建议重新运行图谱分析
- **动态调整**: 业务优先级变化时，调整缺口优先级权重
- **人工判断**: 算法推荐的缺口需结合业务实际情况人工确认
- **避免过度连接**: 不是所有技能都需要强关联，保留合理的模块边界

## 演进计划

### Round 1: 基础图谱分析
- 解析技能关系，构建静态图谱
- 基础缺口检测算法

### Round 2: 智能推荐增强
- 集成 ArXiv API，自动搜索推荐选题
- 引入 LLM 辅助缺口描述和选题建议生成

### Round 3: 动态知识管理
- 追踪技能学习进度
- 基于业务目标动态调整推荐优先级
