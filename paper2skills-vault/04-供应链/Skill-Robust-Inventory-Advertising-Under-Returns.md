---
title: Robust Inventory Advertising Under Returns — 广告同时刺激需求与退货时的联合鲁棒规划
doc_type: knowledge
module: 04-供应链
topic: robust-inventory-advertising-under-returns
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.16778
roadmap_phase: phase4
expert_seats:
  - AGT-016
---

# Skill Card: Inventory Planning under Product Return — 广告拉来的每一单都自带退货率

> **论文**：Data-Driven Robust Inventory Planning and Advertising under Product Return (2026)
> **arXiv**：2611.16778 | **画布机制**: `C-044 需求分析与预测` | **席位**: `AGT-016`
> **反直觉来源**：广告不只是刺激需求——通过把交易框架化为「低风险试用」，广告同时**提高了后续退货的可能性**；在退货耦合下做库存规划，忽略退货侧的需求预测会系统性高估净需求。更棘手的是「优化者诅咒」：样本内最优决策被采样噪声奉承，真金白银投产后表现必然回落——论文用鲁棒满足准则（target-based robust satisficing）替代点估计最优。
> **业务桥**：需求预测与补货计划席（AGT-016 知量）的补货公式修正——大促备货必须用「毛需求×(1-广告诱导退货率增量)」而非毛需求，且对「看起来最优」的备货量保持鲁棒折扣。

---

## ① 算法原理

### 核心思想

广告-需求-退货三角：广告提升转化率的同时改变购买动机结构（试用型购买占比上升），退货率随之攀升。库存规划若只看净销售额的事后数据，广告效果被高估；联合优化问题在基数约束下的广告投放向量是 NP-hard（supermodular maximization），且样本内最优化遭受「优化者诅咒」。论文的数据驱动鲁棒方法在不确定性下做满足型决策。

### 关键机制

- **退货内生**：退货不是外生噪声而是广告决策的内生后果。
- **优化者诅咒**：in-sample 最优被噪声奉承，决策越激进回落越深（Smith & Winkler 2006）。
- **鲁棒满足**：不追求点估计最优而追求在不确定集合内达标——保守 bias 是理性不是怯懦。

### 关键数字

Amazon 卖家 PPC 广告投入规模证据（2025 年日均量级）；基数约束下广告向量优化 NP-hard。

---

## ② 母婴出海应用案例

**AGT-016 知量的补货三道修正**：第一道，**广告诱导退货率分账**——大促期间广告放量 SKU 的退货率按「广告订单占比」加权上调：纸尿裤大促退货率从 baseline 8% 上调到 11-13% 量级（试用型购买涌入），补货量按净需求而非毛需求计算。第二道，**优化者诅咒折扣**——任何「数据算出来最优」的备货量必须打鲁棒折扣：历史样本越短、广告放量越大，折扣越深；大促新品首批备货按模型量的 80-90% 执行、保留快速补单通道，好过满仓赌点估计。第三道，**广告-补货联合会商**——广告组的放量计划是补货组的输入变量：大促排期表上广告预算翻倍的决定必须与补货组同步签署，「广告先斩后奏、库存被迫擦屁股」是组织级事故。

---

## ③ 代码模板

```python
"""退货耦合补货：净需求修正、优化者诅咒折扣、联合会商门"""

def net_demand(gross_demand: float, ad_share: float, baseline_return: float, ad_return_uplift: float) -> dict:
    """广告订单占比加权的退货率修正"""
    eff_return = baseline_return + ad_share * ad_return_uplift
    net = gross_demand * (1 - eff_return)
    return {"effective_return_rate": round(eff_return, 4), "net_demand": round(net, 1),
            "rule": "补货按净需求而非毛需求"}

def robust_discount(model_qty: float, sample_weeks: int, ad_scaling: float) -> dict:
    """优化者诅咒折扣：样本越短放量越大折扣越深"""
    discount = 1.0
    if sample_weeks < 12: discount -= 0.10
    if ad_scaling > 1.5: discount -= 0.05
    exec_qty = model_qty * discount
    return {"discount": round(discount, 2), "exec_qty": round(exec_qty, 1),
            "rule": "折扣执行+快速补单通道 > 满仓赌点估计"}

def joint_signoff_gate(ad_budget_scale: float, inventory_signoff: bool) -> dict:
    """广告放量必须补货联签"""
    if ad_budget_scale > 1.5 and not inventory_signoff:
        return {"approved": False, "reason": "广告先斩后奏=组织级事故"}
    return {"approved": True}

# 场景 1：净需求修正
n = net_demand(10000, ad_share=0.6, baseline_return=0.08, ad_return_uplift=0.06)
assert n["effective_return_rate"] == round(0.08+0.6*0.06, 4) and n["net_demand"] < 9000

# 场景 2：短样本+大放量的深折扣
d = robust_discount(5000, sample_weeks=6, ad_scaling=2.0)
assert d["discount"] == 0.85 and d["exec_qty"] == 4250.0

# 场景 3：联合会商
g = joint_signoff_gate(2.0, inventory_signoff=False)
assert not g["approved"]
assert joint_signoff_gate(2.0, inventory_signoff=True)["approved"]
print(f"[✓] 退货耦合补货：净需求 {n['net_demand']}、鲁棒折扣 {d['discount']}、联签门禁")
```


---

## ④ 技能关联

- 同席纵深：[Skill-HumanLLMOR-Inventory-Complementarity](Skill-HumanLLMOR-Inventory-Complementarity.md)——人机互补的补货决策与本卡净需求修正是同席双支柱
- 库存评估同族：[Skill-Stocktake-Knowing-Doing-Inventory-Audit](Skill-Stocktake-Knowing-Doing-Inventory-Audit.md)——知行差距审计覆盖「知道退货耦合却不改补货公式」的组织病
- 中断不确定性互补：[Skill-SupChain-Disruption-EarlyWarning-MinimalShare](Skill-SupChain-Disruption-EarlyWarning-MinimalShare.md)——供给端中断与需求端退货耦合的不确定性双源

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——修正公式与会商机制纯运营变更 |
| 效果杠杆 | 高——大促退货误判直接转化为滞销/缺货损失 |
| 风险点 | 退货率 uplift 参数需品类实测校准；联签流程增加协调成本 |
| 母婴适配 | 纸尿裤/奶粉等标品大促广告依赖度高，退货耦合最强品类之一 |
