---
title: Enterprise Agent Composite EGI Scorecard — 企业Agent复合EGI计分卡
doc_type: knowledge
module: 16-智能体工程
topic: enterprise-agent-composite-egi-scorecard
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2610.27234
roadmap_phase: phase4
expert_seats:
  - AGT-047
  - MGT-002
---

# Skill Card: Enterprise Agent Composite EGI Scorecard — 企业Agent复合EGI计分卡

> **论文**：EGI-BENCH: An Enterprise General Intelligence Benchmark Suite (2026)
> **arXiv**：2610.27234 | **桥梁**: 16-智能体工程 ↔ 09-DataAgent-LLM ↔ 21-合规决策 | **画布机制**: `C-038 企业Agent总体验收` | **席位**: `AGT-047`, `MGT-002`
> **反直觉来源**：企业 Agent 不能用一个总分买断所有能力；EGI-BENCH 聚合八类企业基准后显示，gpt-5.5 总分第一 65.61，但 USER-BENCH 相关维度低到 30.89，工程质量最好的模型也未必总分领先。
> **业务桥**：母婴企业选择客服、数据分析、运营或工程Agent时，必须把CRM、文档检索、工具调用、长程研究和软件工程拆开计分，避免用营销式总分采购错误能力。

---

## ① 算法原理

### 核心思想

EGI-BENCH 统一八个企业Agent benchmark 的运行、依赖与评分口径，把结果聚合到多个维度而非单一能力叙事。论文报告 fourteen models 中 gpt-5.5 overall EGI 65.61，M1 Task Outcome 82.95；Gemini 2.5 Pro EGI 59.10，低成本档位接近高分模型。核心迁移不是榜单本身，而是复合计分卡：任务结果、工程质量、用户交互、成本与工具能力要分维度采购和验收。

### 数学直觉

综合分是加权和 `EGI = Σ_i w_i M_i`，示例权重 0.28/0.22/0.16/0.14/0.14/0.06。权重不是普适真理；企业必须按授权风险重新设定。任何维度低于门槛时，即使总分高也不得承接对应业务。

### 关键假设与迁移

- 总分只用于横向筛选，不能替代场景化准入门槛。
- 不同 benchmark 的任务分布和 judge 配置会影响可比性。
- 论文模型名单和分数会随版本变化， procurement 应重跑本地任务。

## ② 母婴出海应用案例

### 场景1：客服Agent采购评分

- **业务问题**：供应商给出统一“企业智能分”，但客服政策执行和用户信息理解未被拆开。
- **预期产出**：按任务结果、用户交互、工具使用、成本和政策合规分别打分，设最低门槛。
- **三轨验证**：成本是本地任务集构建；合规上避免虚假采购声明；风险是公开benchmark污染。
### 场景2：运营分析Agent年度复评

- **业务问题**：同一模型升级后总分提升，但长程研究和软件工程能力变化方向相反。
- **预期产出**：输出维度迁移矩阵和成本/能力边界，决定哪些业务允许升级。
- **三轨验证**：成本是回归评测；合规上防止静默降级；风险是业务任务覆盖不足。

## ③ 代码模板

```python
MODELS = {
    "agentA":{"outcome":82.95,"user":30.89,"engineering":55,"tool":70,"cost":80},
    "agentB":{"outcome":72.0,"user":60.0,"engineering":55.0,"tool":65.0,"cost":60.0},
}
WEIGHTS = {"outcome":0.30,"user":0.20,"engineering":0.20,"tool":0.20,"cost":0.10}
GATES = {"outcome":70,"user":50,"engineering":50,"tool":60,"cost":50}

def score(m):
    return sum(WEIGHTS[k]*m[k] for k in WEIGHTS)

def qualified(m):
    return [k for k,v in GATES.items() if m[k] < v]

for name,m in MODELS.items():
    weak = qualified(m)
    print(f"{name}: egi={score(m):.2f} weak={weak or 'none'}")
assert score(MODELS["agentA"]) > score(MODELS["agentB"])
assert "user" in qualified(MODELS["agentA"])
assert not qualified(MODELS["agentB"])
print("top_score_not_auto_qualified")
print("[✓] 企业Agent复合EGI计分卡测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-CRM-Stateful-Execution-Contract-Bench](Skill-CRM-Stateful-Execution-Contract-Bench.md)：CRM维度是EGI计分卡的关键子项。
- **前置/可组合**：[Skill-Agent-Autonomy-Completion-Eligibility-Bench](../10-MAS/Skill-Agent-Autonomy-Completion-Eligibility-Bench.md)：承接资格可作为总分之外的硬门。
- **延伸技能**：可作为 Round 31 缺口席承接资格、执行门禁与效果审计组合的一部分，与同批库存、制造、CRM、财务终局卡联动。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：采购错误Agent的代价远高于复评成本；价值在于把模型选型从品牌营销总分变成可分维度否决的治理过程。
- **实施难度**：⭐⭐⭐☆☆；主要成本在业务参数结构化、工具接口、状态日志或评测环境接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；涉及资金、毛利、质量放行或自动执行权限的场景优先。
