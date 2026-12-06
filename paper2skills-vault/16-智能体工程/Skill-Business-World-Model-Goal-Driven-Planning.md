---
title: Business World Model — 业务世界模型目标驱动经营规划
doc_type: knowledge
module: 16-智能体工程
topic: business-world-model-goal-driven-planning
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2606.10044
roadmap_phase: phase4
expert_seats:
  - AGT-001
  - AGT-003
---

# Skill Card: Business World Model — 目标驱动的经营规划架构

> **论文**：Business World Model (2026)
> **arXiv**：2606.10044 | **画布机制**: `C-036 资源配置` | **席位**: `AGT-001` `AGT-003`
> **反直觉来源**：LLM 不直接算经营数字——世界模型架构把「理解目标与解释结果」交给 LLM、「全部计算」交给确定性元数据驱动仿真引擎；神经符号分工让经营规划既可审计又保留自然语言交互。
> **业务桥**：经营目标拆解席的「GMV 目标→资源方案」正式化路径；churn 案例直接映射母婴订阅制（纸尿裤定期购）降流失。

---

## ① 算法原理

### 核心思想

视觉/机器人世界模型处理物理动态，经营环境的「状态」却是语义性的——客户行为、定价、竞争、监管共同决定结果。Business World Model（BWM）提出业务语义中心的形式化：状态、动态、可行动作全部锚定在业务实体及其属性关系上。架构是神经符号分工：**LLM agent 负责解释自然语言经营目标、解释仿真结果**；**确定性元数据驱动仿真引擎负责全部计算**——集成 ML 模型、业务规则、动作空间，agent 在引擎内模拟候选动作序列、估计未来经营结果、在不确定性约束下评估权衡。这种分工把「语言理解的不确定性」与「数值计算的确定性」隔离在正确的一侧。

### 关键机制

- **目标驱动而非指令驱动**：输入是「把流失率降到 X% 且收入损失不超过 Y」而非「执行动作序列 Z」——系统自行搜索达标的动作组合。
- **元数据驱动**：业务实体、属性、关系、动作空间全部元数据声明，仿真引擎通用化而非硬编码场景。
- **可审计性**：计算全部由确定性引擎完成，每个推荐方案可追溯至具体规则与参数。

### 关键证据

数字订阅业务 churn 案例：系统推荐的方案在收入约束内达成降流失目标——「约束内达标」而非「无约束最优」是经营规划的正确形态。

---

## ② 母婴出海应用案例

**经营目标与资源统筹席（AGT-001 衡远）的目标拆解正式化**：母婴月度经营会的典型输入是「Q4 GMV 缺口 800 万，现金流红线内怎么补」——这正是 BWM 的目标驱动形态。落地架构：会员/商品/订单/库存业务实体建元数据层；确定性引擎集成需求预测 ML 模型+定价业务规则+动作空间（调价/促销/捆包/渠道倾斜）；LLM 层负责把「补缺口且不伤品牌溢价」翻译成约束规格、把仿真结果翻译成经营语言。订阅制纸尿裤是现成的 churn 案例翻版：降流失动作（加赠/锁价/频次调整）在 LTV 约束内搜索。席位红线：**LLM 永不直接产出经营数字**——所有数字必须来自确定性引擎，LLM 幻觉被结构性隔离；约束规格（现金流红线、品牌价格地板）必须由经营席会审后元数据固化，agent 无权自行放宽。

---

## ③ 代码模板

```python
"""BWM 神经符号分工：LLM 译目标/引擎算数字/约束元数据固化红线"""

def translate_goal_nl_to_spec(nl_goal: str) -> dict:
    """LLM 层唯一职责：自然语言目标→约束规格（不含任何数字计算）"""
    if "缺口" in nl_goal and "现金流" in nl_goal:
        return {"objective": "close_gmv_gap", "constraints": ["cashflow_floor", "brand_price_floor"]}
    return {"objective": "generic", "constraints": []}

def deterministic_engine_search(actions: list, constraints: dict) -> list:
    """确定性引擎：穷举动作组合，约束内达标筛选（模拟）"""
    feasible = []
    for a in actions:
        if a["gmv_gain"] >= constraints["gap"] and a["cash_cost"] <= constraints["cash_limit"]:
            feasible.append({**a, "meets_target": True})
    return sorted(feasible, key=lambda x: x["cash_cost"])

def llm_never_computes_guard(proposal: dict) -> dict:
    """红线：proposal 中数字必须带 engine_trace"""
    if "engine_trace" not in proposal:
        return {"valid": False, "reason": "数字无引擎溯源——疑似 LLM 直接生成，结构性拒绝"}
    return {"valid": True}

def constraint_immutability(agent_request: str, locked: list) -> dict:
    if any(c in agent_request for c in locked):
        return {"allowed": False, "reason": "约束元数据经营席会审锁定，agent 无权放宽"}
    return {"allowed": True}

spec = translate_goal_nl_to_spec("Q4 GMV 缺口 800 万，现金流红线内补")
assert spec["objective"] == "close_gmv_gap" and "cashflow_floor" in spec["constraints"]

cands = [
    {"name": "纸尿裤深折", "gmv_gain": 900, "cash_cost": 300},
    {"name": "安全座椅捆包", "gmv_gain": 850, "cash_cost": 120},
    {"name": "全站大促", "gmv_gain": 1000, "cash_cost": 999},
]
res = deterministic_engine_search(cands, {"gap": 800, "cash_limit": 500})
assert len(res) == 2 and res[0]["name"] == "安全座椅捆包", "成本升序捆包应排首"
assert all(c["cash_cost"] <= 500 for c in res), "超现金流的必须出局"

bad = {"name": "深折", "gmv_gain": 900}
assert not llm_never_computes_guard(bad)["valid"]
good = {"name": "捆包", "gmv_gain": 850, "engine_trace": "sim-run-42"}
assert llm_never_computes_guard(good)["valid"]

lock = constraint_immutability("放宽 cashflow_floor 至 800", ["cashflow_floor"])
assert not lock["allowed"]
print(f"[✓] BWM 规划：约束内达标方案 {len(res)} 个、首选 {res[0]['name']}、"
      f"LLM 免算数字守卫+约束锁定双红线生效")
```


---

## ④ 技能关联

- 同席评估配对：[Skill-EnterpriseBench-Strategic-Decision-Eval](Skill-EnterpriseBench-Strategic-Decision-Eval.md)——准入门与本卡执行架构互为前置
- 数据口径互补：[Skill-Enterprise-Analytics-Asset-Flywheel](../09-DataAgent-LLM/Skill-Enterprise-Analytics-Asset-Flywheel.md)——元数据层共用业务实体定义
- 政策仿真参照：[Skill-Platform-Policy-DigitalTwin-Simulation](../15-营销投放分析/Skill-Platform-Policy-DigitalTwin-Simulation.md)——「仿真永不替代灰度」红线同源

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——元数据层建设是主要成本，引擎本身确定性可测试 |
| 效果杠杆 | 高——经营规划从「拍脑袋+Excel」升级为约束内搜索 |
| 风险点 | LLM 越界产出数字（结构性红线已编码）；约束规格治理需会审制度配套 |
| 母婴适配 | 订阅制纸尿裤 churn 场景直接复用论文案例结构 |
