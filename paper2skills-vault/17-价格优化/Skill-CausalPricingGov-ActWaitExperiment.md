---
title: Causal Pricing Governance Act Wait Experiment — 定价三态决策：行动、等待、还是做实验
doc_type: knowledge
module: 17-价格优化
topic: causal-pricing-gov-act-wait-experiment
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2609.10615
roadmap_phase: phase4
expert_seats:
  - AGT-026
---

# Skill Card: ACT, WAIT, or EXPERIMENT — 定价调不调不是二选一，实验本身是第三种行动

> **论文**：ACT, WAIT, or EXPERIMENT: A Causal Governance Framework for Retail Price Optimization (2026)
> **arXiv**：2609.10615 | **画布机制**: `C-035 定价与促销` | **席位**: `AGT-026`
> **反直觉来源**：零售定价优化通常在「调/不调」间二选一，但数据不足时两者都是赌博——论文把七个惯常隐式假设转为可执行对照，提出三态治理：证据足够则 ACT、确定性不足且实验成本高则 WAIT、而**当信息价值超过实验成本时 EXPERIMENT 本身是最优行动**。实证：合成生成器中该框架在 38 个组中 37 个正确预测行动收益符号；聚合规则把 RMSE 从 0.488 降到 0.159；Dominick 真实数据上重采样区间低估覆盖率、单窗口估计校准斜率仅 0.22——天真外推基本不可信。
> **业务桥**：定价促销与商品组合席（AGT-026 衡价）的定价决策治理升级——每个调价单必须显性声明三态归属与证据等级。

---

## ① 算法原理

### 核心思想

价格优化的因果链条充满隐式假设（需求平稳、无并发干扰、历史可比）。框架把假设转为可执行检验，按证据强度分派三态：ACT（行动）、WAIT（等待更多数据）、EXPERIMENT（小规模实验生产证据）。关键洞察：实验不是推迟决策，它本身就是一种有期望收益的决策。

### 关键机制

- **七隐式假设可执行化**：每个假设变成可检验的对照条件。
- **聚合规则**：多窗口证据聚合 RMSE 0.488→0.159。
- **校准警示**：单窗口估计校准斜率 0.22——天真外推不可信。

### 关键数字

38 组中 37 组正确预测收益符号；RMSE 0.488→0.159；校准斜率 0.22。

---

## ② 母婴出海应用案例

**AGT-026 衡价的调价单三态改造**：母婴调价高频冲动——竞品降价就跟、大促临近就调。操作规约：第一，**调价单强制三态声明**——每单必须勾选 ACT（证据充分）/WAIT（证据不足且实验不划算）/EXPERIMENT（信息价值>实验成本），附证据摘要；无声明的调价单退回。第二，**EXPERIMENT 常态化**——对证据不足但高价值的调价（新品定价/大幅调价），默认动作是 5-10% 流量小实验而非全量赌博或无限等待；实验周期与流量占比写进单据。第三，**校准纪律**——单窗口/单周数据估计的弹性禁止直接外推定价决策（校准斜率 0.22 的警告），至少两窗口一致才升 ACT；第四，**七假设检查单**——调价评审核对：竞品是否同期动作、库存是否约束需求、广告是否同期加量、季节是否拐点、评论是否突变、渠道是否混杂、退货是否干扰——任一未核查则证据降等。

---

## ③ 代码模板

```python
"""定价三态治理：三态声明、EXPERIMENT 常态化、校准纪律、七假设检查"""

def pricing_order_gate(order: dict) -> dict:
    """调价单必须显性三态+证据等级"""
    if order.get("state") not in {"ACT", "WAIT", "EXPERIMENT"}:
        return {"approved": False, "reason": "无三态声明——退回"}
    if order["state"] == "ACT" and order.get("evidence_windows", 0) < 2:
        return {"approved": False, "reason": "单窗口校准斜率 0.22——禁直接 ACT，降等 EXPERIMENT"}
    return {"approved": True, "state": order["state"]}

def experiment_default(value_at_stake: float, experiment_cost: float, evidence: float) -> dict:
    """信息价值>成本且证据不足 → EXPERIMENT 是最优行动而非拖延"""
    if evidence < 0.6 and value_at_stake > experiment_cost:
        return {"state": "EXPERIMENT", "rule": "实验本身是一种有期望收益的决策"}
    if evidence >= 0.6:
        return {"state": "ACT"}
    return {"state": "WAIT"}

def seven_assumptions_checklist(checked: dict) -> dict:
    """七假设未核查则证据降等"""
    required = {"competitor_moves", "inventory_constraint", "ads_overlap", "season_turn",
                "review_shift", "channel_mix", "returns_noise"}
    missing = required - set(checked)
    return {"complete": not missing, "missing": sorted(missing),
            "rule": "任一未核查——证据降等"}

# 场景 1：单窗口 ACT 被降等
g = pricing_order_gate({"state": "ACT", "evidence_windows": 1})
assert not g["approved"] and "EXPERIMENT" in g["reason"]

# 场景 2：三态分派
e = experiment_default(value_at_stake=50000, experiment_cost=3000, evidence=0.4)
assert e["state"] == "EXPERIMENT"
assert experiment_default(50000, 3000, 0.8)["state"] == "ACT"

# 场景 3：假设检查
c = seven_assumptions_checklist({"competitor_moves": 1, "ads_overlap": 1})
assert not c["complete"] and len(c["missing"]) == 5
print(f"[✓] 定价三态：单据门禁、{e['state']} 常态、七假设降等")
```


---

## ④ 技能关联

- 同席联合决策：[Skill-Joint-Pricing-Advertising-Sequential-LLM](Skill-Joint-Pricing-Advertising-Sequential-LLM.md)——联合探索是三态中 EXPERIMENT 的执行形态
- 清仓节奏：[Skill-Markdown-Perishable-Exit-Strategy](Skill-Markdown-Perishable-Exit-Strategy.md)——markdown 触发同样是证据分级决策
- 实验方法论：[Skill-GeoExperiment-Structural-MMM-Calibration](../15-营销投放分析/Skill-GeoExperiment-Structural-MMM-Calibration.md)——实验校准的因果方法论家族

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——单据三态与检查单是流程变更 |
| 效果杠杆 | 高——消除证据不足的赌博式调价与无限拖延的双向损失 |
| 风险点 | EXPERIMENT 流量成本（5-10% 上限控制） |
| 母婴适配 | 大促高频调价品类，三态治理收益直接 |
