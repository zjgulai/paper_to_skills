---
title: Requirement Change Impact Propagation Review — 知识变更影响传播评审
doc_type: knowledge
module: 08-知识图谱
topic: requirement-change-impact-propagation-review
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:1608.02757
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - MGT-003
---

# Skill Card: Requirement Change Impact Propagation Review — 知识变更影响传播评审

> **论文**：A Rule-Based Change Impact Analysis Approach in Software Architecture for Requirements Changes (2016)
> **arXiv**：1608.02757 | **桥梁**: 08-知识图谱 ↔ 16-智能体工程 | **画布机制**: `C-056 变化处理` | **席位**: `AGT-048`, `MGT-003`
> **反直觉来源**：单个需求从不孤立存在；形式化关系与追踪链能把“一个变化”传播成候选影响集和变更路径，避免人工漏看。
> **业务桥**：母婴跨境知识库中一条合规规则、平台政策或 Skill 变更，必须传播到依赖它的模板、Agent、席位和业务流程后再批准。

---

## ① 算法原理

### 核心思想

把知识/Skill/流程/席位建成有向依赖图。变更不是直接生效，而是沿 `depends_on / implements / constrains / owned_by` 边传播，生成受影响节点、影响类型、所需审查动作；高风险路径必须进入人审或退役评审。

### 数学直觉

设变更起点为 `v0`，依赖图为 `G=(V,E)`，传播深度为 `d`。影响集：

`Impact(v0,d)={v | distance(v0,v)≤d}`

但每条边有传播权重 `w(e)` 与影响类型。若路径累积风险 `R(path)=Σ criticality(e)` 超过阈值，节点进入 `REVIEW`；若涉及安全、合规、资金，升级 `BLOCK_UNTIL_APPROVED`。

### 关键假设与迁移

- 依赖边必须来自真实引用、配置或显式声明，不能靠标题相似猜。
- 传播不是自动修改；它生成审查清单，最终变更仍需责任人批准。
- 论文来自软件架构需求变更影响分析，迁移到母婴知识治理可避免“改一条规则，忘了它已被 20 个 Agent 引用”。

## ② 母婴出海应用案例

### 场景1：欧盟 GPSR 规则变化影响评审

- **业务问题**：欧盟婴儿玩具 listing 模板、合规检查 Skill、客服 FAQ 都引用 GPSR 条款；规则变化不能只改知识库条目。
- **数据要求**：知识条目依赖图、Skill 引用、模板引用、负责人、市场生效日期。
- **预期产出**：受影响节点清单、必须同步修改项、可延期项、审批路径。
- **三轨验证**：成本是维护依赖边；合规上避免旧条款继续外露；风险是误报过多造成审查疲劳，需要按引用强度和生效时间裁剪。

### 场景2：Skill 版本升级退役旧能力

- **业务问题**：广告投放诊断 Skill 升级后，旧版预算建议逻辑需要退役，但多个自动化报表仍调用旧接口。
- **数据要求**：Skill 版本、调用方、报表依赖、席位 owner、回滚策略。
- **预期产出**：传播清单包含调用方、验证人、退役窗口，未确认前旧版本保持只读。
- **三轨验证**：成本是调用方登记；合规上避免错误预算动作；风险是双版本长期并存，需要明确退役日期。

## ③ 代码模板

```python
GRAPH = {
    "gpsr_rule": ["toy_listing_template", "compliance_check_skill"],
    "toy_listing_template": ["de_listing_agent"],
    "compliance_check_skill": ["eu_customer_faq"],
}
CRITICAL = {"compliance_check_skill", "de_listing_agent"}

def propagate(graph, start):
    seen = {start}
    frontier = [start]
    impacted = []
    while frontier:
        node = frontier.pop(0)
        for child in graph.get(node, []):
            if child not in seen:
                seen.add(child)
                frontier.append(child)
                impacted.append(child)
    return impacted

def review_plan(start):
    impacted = propagate(GRAPH, start)
    rows = []
    for node in impacted:
        action = "BLOCK_UNTIL_APPROVED" if node in CRITICAL else "REVIEW"
        rows.append((node, action))
    return rows

rows = review_plan("gpsr_rule")
names = [r[0] for r in rows]
assert "toy_listing_template" in names and "eu_customer_faq" in names
for node, action in rows:
    print(f"{node}: {action}")
print("[✓] 知识变更影响传播评审测试通过")
```

## ④ 技能关联

- **前置技能**：[Skill-Regulatory-Change-Impact-Propagation](../24-标签工程/Skill-Regulatory-Change-Impact-Propagation.md)：覆盖法规变化；本卡扩展到知识与 Skill 资产变更。
- **可组合**：[Skill-Capability-Lifecycle-Drift-Audit-State-Machine](../21-合规决策/Skill-Capability-Lifecycle-Drift-Audit-State-Machine.md)：把传播评审结果写回生命周期状态。
- **延伸技能**：可接知识图谱构建脚本，用真实引用边替代人工登记。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每次重大规则变化减少 2 个漏改触点，每个触点避免 1–3 小时返工或下架风险，年化可节省数十人时并降低合规暴露。
- **实施难度**：⭐⭐⭐☆☆；依赖图维护是主要成本。
- **优先级**：⭐⭐⭐⭐⭐；`C-056` 是知识闭环能否安全演化的核心。
