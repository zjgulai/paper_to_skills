---
title: Joint Sales Inventory Forecasting Multi-Task — 销量与库存联合预测的多任务突围
doc_type: knowledge
module: 04-供应链
topic: joint-sales-inventory-forecasting-multitask
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2512.00370
roadmap_phase: phase4
expert_seats:
  - AGT-016
---

# Skill Card: Joint Forecasting — 销量和库存分开预测，等于让左手不知道右手在干什么

> **论文**：Multi-Task Temporal Fusion Transformer for Joint Sales and Inventory Forecasting in Amazon E-Commerce (2025)
> **arXiv**：2512.00370 | **画布机制**: `C-044 需求分析与预测` | **席位**: `AGT-016`
> **反直觉来源**：销量预测与库存预测通常分模型甚至分团队做，但两者共享同一批底层动力——需求趋势与库存动态互为因果（缺货压制销量观测、积压扭曲需求信号）。多任务 TFT 联合建模对比单任务：Sales RMSE -6.2%、Sales MAPE -12.7%、Inventory RMSE -6.4%、Inventory MAPE -12.4%——共享表示白捡的两位数精度改善。数据跨度 36 个月（2021-2023）多品类 Amazon 真实经营数据。
> **业务桥**：需求预测与补货计划席（AGT-016 知量）的预测体系重构——预测分模型的组织惯性本身就是误差源。

---

## ① 算法原理

### 核心思想

TFT（Temporal Fusion Transformer）多任务化：共享编码器学习需求与库存的共同动力，任务头分别输出销量与库存预测。单任务模型无法利用相关目标间的共享信息；联合训练让缺货期的销量观测被正确解读为「需求截尾」而非「需求下降」。

### 关键机制

- **共享表示**：需求趋势与库存动态的交互在共享层建模。
- **外部协变量**：营销活动、消费者情绪、宏观指标纳入协变量框架。
- **36 个月多品类**：电子/家电/办公/个护多类目验证泛化。

### 关键数字

vs 单任务 TFT：Sales RMSE -6.2%、MAPE -12.7%；Inventory RMSE -6.4%、MAPE -12.4%；36 个月 Amazon 数据。

---

## ② 母婴出海应用案例

**AGT-016 知量的预测体系三道重构**：第一道，**缺货期销量标记**——历史销量数据中所有缺货日必须打标，训练与复盘时区分「真实需求」与「被库存截尾的观测需求」；纸尿裤大促断货后的销量低谷不是需求低谷，把它当需求训练会造成下周期备货不足的恶性循环。第二道，**预测例会合并**——销量预测与库存预测在同一个例会评审、同一份误差分账表，禁止两个模型各说各话；联合误差指标（缺货天数+积压金额）优先于单模型精度指标。第三道，**协变量强制登记**——营销日历（大促/广告放量/达人排期）作为预测输入强制登记，未登记营销活动的预测误差不可归因，责任在排期方而非预测方。

---

## ③ 代码模板

```python
"""联合预测运营：缺货截尾标记、联合误差指标、协变量登记门"""

def stockout_censoring(sales_series: list) -> dict:
    """缺货日销量=需求截尾观测，非真实需求"""
    censored = [d for d in sales_series if d.get("stockout")]
    return {"censored_days": len(censored), "total_days": len(sales_series),
            "rule": "截尾观测当真实需求训练=备货不足恶性循环"}

def joint_error_metric(stockout_days: int, overstock_value: float, target_stockout: int = 3) -> dict:
    """联合误差优先于单模型精度"""
    balance = "缺货主导" if stockout_days > target_stockout else ("积压主导" if overstock_value > 50000 else "均衡")
    return {"stockout_days": stockout_days, "overstock_value": overstock_value, "balance": balance,
            "rule": "缺货天数与积压金额同表评审"}

def covariate_registry_gate(forecast_error: float, marketing_events_registered: bool) -> dict:
    """未登记营销活动的误差不可归因于预测方"""
    if forecast_error > 0.2 and not marketing_events_registered:
        return {"attributable": False, "responsibility": "排期方",
                "rule": "营销日历强制登记是预测可归因的前提"}
    return {"attributable": True}

# 场景 1：截尾识别
c = stockout_censoring([{"stockout": True}, {"stockout": False}, {"stockout": True}])
assert c["censored_days"] == 2

# 场景 2：联合误差
j = joint_error_metric(8, 20000)
assert j["balance"] == "缺货主导"

# 场景 3：协变量登记
g = covariate_registry_gate(0.25, marketing_events_registered=False)
assert not g["attributable"] and g["responsibility"] == "排期方"
print(f"[✓] 联合预测：截尾 {c['censored_days']} 天、{j['balance']}、归因门禁")
```


---

## ④ 技能关联

- 同席退货耦合：[Skill-Robust-Inventory-Advertising-Under-Returns](Skill-Robust-Inventory-Advertising-Under-Returns.md)——净需求修正是联合预测的需求侧输入
- 配置下游：[Skill-ORLA-MultiWarehouse-Allocation-SolverVerified](Skill-ORLA-MultiWarehouse-Allocation-SolverVerified.md)——预测是配置的上游输入
- 人机互补同族：[Skill-HumanLLMOR-Inventory-Complementarity](Skill-HumanLLMOR-Inventory-Complementarity.md)——预测体系与人机互补决策链

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——截尾标记与合并例会是流程变更 |
| 效果杠杆 | 高——MAPE 两位数改善有联合建模实证背书 |
| 风险点 | 营销登记执行力（跨部门协同）；36 个月数据要求 |
| 母婴适配 | 大促脉冲+季节性叠加品类，截尾与协变量效应最强 |
