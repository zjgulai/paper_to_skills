---
title: Session Control Shopping Agent State Track — 会话状态控制导购 Agent
doc_type: knowledge
module: 06-增长模型
topic: session-control-shopping-agent-state-track
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2609.38974
roadmap_phase: phase4
expert_seats:
  - AGT-036
---

# Skill Card: Session Control Shopping Agent State Track — 会话状态控制导购 Agent

> **论文**：RealWorldShop: Benchmarking and Improving Conversational Shopping Agents in Real-World E-commerce (2026)
> **arXiv**：2609.38974 | **桥梁**: 06-增长模型 ↔ 09-DataAgent-LLM | **画布机制**: `C-026 产品验证 / C-055 使用监控` | **席位**: `AGT-036`
> **反直觉来源**：论文的反直觉发现：现有系统的回答逐条看都「像样」，失败发生在会话级——用户中途改了预算、叠加了第二个意图，系统没有更新状态，最后给出的推荐在局部轮次里每句都合理、在整会话层面却是错的。逐轮评估看不到这类失败。
> **业务桥**：母婴售前咨询天然多意图：客户先问奶粉再追加纸尿裤，中途说「预算一共 500」。导购 Agent 若把每轮当独立问答，就会出现「单独都对的推荐加总超预算」的系统性翻车。

---

## ① 算法原理

### 核心思想

把导购从逐轮生成改为显式会话控制：维护可检查的状态对象（约束集合、意图列表、已排除项），每轮先做状态更新再做目录 grounding 检索，推荐前过运行时护栏（预算、兼容、已声明禁忌）。RealWorldShop 提供 328 万真实商品与 profile-grounded 用户模拟器做会话级评估；论文发现现有系统失败集中在状态跟踪、约束更新与 grounded 收敛，提出显式状态管理+购物流控制+运行时护栏的框架并一致优于强基线；三级评判 pipeline 与人类验证子集一致性 QWK/κ 0.76-0.89。

### 数学直觉

会话状态 `S_t = (constraints, intents, exclusions)` 是每轮动作的显式输入：`recommend_t = f(S_t, catalog)` 而非 `f(turn_t)`。护栏是合取谓词：`valid(p) = in_budget(p) ∧ compatible(p) ∧ not_excluded(p)`，任一失败即不可推荐——局部合理但整体违规的推荐在谓词层面被杜绝。

### 关键假设与迁移

- 状态对象必须可被审计读取，藏在 prompt 上下文里的「隐式状态」无法验证更新是否正确。
- 约束有优先级与冲突处理（用户改主意时新约束覆盖旧约束），需要显式修订规则。
- grounding 必须落到具体商品证据（类目、价格、属性、履约信号），语言相似不是证据。

## ② 母婴出海应用案例

### 场景1：多意图组合购物咨询

- **业务问题**：客户先选奶粉再选纸尿裤并给出总预算，Agent 两轮分别推荐「各自最优」，组合后超预算 40%。
- **预期产出**：状态对象显式记录总预算与已分配额，第二轮推荐必须过组合预算护栏，超限则主动做取舍说明。
- **三轨验证**：成本是状态机与护栏开发；合规上避免诱导超支；风险是约束抽取错误导致状态污染。
### 场景2：约束修订与禁忌跟踪

- **业务问题**：客户第三轮说「宝宝牛奶蛋白过敏」，Agent 第五轮仍推荐含牛奶蛋白的米粉。
- **预期产出**：禁忌类约束一旦写入不可降级，推荐前必须出具「不含禁忌成分」的目录证据，无证据即弃权。
- **三轨验证**：成本是属性库与证据核验；合规上这是母婴安全红线；风险是商品属性不全导致误杀或误放。

## ③ 代码模板

```python
class SessionState:
    def __init__(self, budget):
        self.budget = budget
        self.spent = 0.0
        self.taboo = set()
        self.picks = []

    def add_taboo(self, t):
        self.taboo.add(t)

    def try_pick(self, name, price, attrs):
        if self.taboo & set(attrs):
            return f"BLOCKED: {name} 含禁忌属性 {sorted(self.taboo & set(attrs))}"
        if self.spent + price > self.budget:
            return f"BLOCKED: {name} 超预算（已用 {self.spent:.0f}/{self.budget:.0f}）"
        self.spent += price
        self.picks.append(name)
        return f"PICKED: {name}"

s = SessionState(500)
print(s.try_pick("奶粉A", 320, ["牛乳蛋白"]))
s.add_taboo("牛乳蛋白")
print(s.try_pick("米粉B", 90, ["牛乳蛋白", "铁"]))
print(s.try_pick("米粉C", 95, ["铁", "钙"]))
print(s.try_pick("尿裤D", 150, []))
assert any("米粉C" in p for p in s.picks)
assert "米粉B" not in s.picks and "尿裤D" not in s.picks
print(f"spent={s.spent:.0f}/{s.budget} picks={s.picks}")
print("note: 禁忌与预算均为硬护栏，单轮合理不得越过会话状态")
print("[✓] 会话状态控制导购 Agent 测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Shopping-Reasoning-Rubric-Harness](Skill-Shopping-Reasoning-Rubric-Harness.md)：会话级 rubric 评估的治理对象。
- **前置/可组合**：[Skill-Risk-Aware-Abstention-Evidence-Freshness-Gate](../19-风控反欺诈/Skill-Risk-Aware-Abstention-Evidence-Freshness-Gate.md)：无证据时的弃权决策。
- **延伸技能**：售前席纵深治理层，与 rubric 评估卡组成评估-治理对。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：禁忌成分误推在母婴场景是舆情与合规级事故，避免一起即值回全部投入；预算失控类翻车则直接侵蚀信任与复购。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在商品属性库、状态机与护栏的工程化。
- **优先级**：⭐⭐⭐⭐⭐；涉及婴幼儿安全禁忌的场景为红线优先。
