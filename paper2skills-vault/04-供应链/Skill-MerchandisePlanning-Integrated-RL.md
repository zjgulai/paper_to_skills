---
title: Merchandise Planning Integrated RL — 预测、库存、定价三筒仓打通的商品规划
doc_type: knowledge
module: 04-供应链
topic: merchandiseplanning-integrated-rl
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2612.00913
roadmap_phase: phase4
expert_seats:
  - AGT-016
---

# Skill Card: Merchandise Planning — 对着不含促销的预测做促销：筒仓规划的自我踩踏

> **论文**：Retail Merchandise Planning using Reinforcement Learning (TrueGradient AI, 2026)
> **arXiv**：2612.00913 | **画布机制**: `C-044 需求分析与预测` | **席位**: `AGT-016`
> **反直觉来源**：零售规划把需求预测、库存、定价放在各自筒仓，即便一个职能的决策直接影响其他职能的结果。论文点破最典型的自我踩踏——**不协调刺激（uncoordinated stimulus）：对着一份不含该促销的预测启动降价促销，需求拉升到货时库存里没有它，lift 变成 lost sales**。解法是各职能保留自己的模型但暴露一小组「受批准的、概率化的动作」（sanctioned probabilistic actions），在单一决策系统内联动——World Models + RL 的整合规划框架。
> **业务桥**：需求预测与补货计划席（AGT-016 知量）的规划体系升级——继联合预测（JointSalesInventory）之后，把定价促销纳入同一个决策闭环。

---

## ① 算法原理

### 核心思想

预测/库存/定价三筒仓各自最优≠全局最优，因为决策互相污染对方的前提假设。整合框架不是建一个巨型模型，而是让各职能模型保留自治但暴露受批准的动作接口——促销动作一旦进入决策系统，预测自动条件化于该促销、库存按含 lift 的需求备货。

### 关键机制

- **不协调刺激**：促销对着无促销的预测发起=自我踩踏的结构性来源。
- **受批准动作接口**：职能间通过标准化概率动作通信而非自由发挥。
- **World Model+RL**：在环境模型内演练规划组合再上线。

### 关键数字

神经需求模型+概率预测+价格优化+库存优化单系统联动（TrueGradient 实战框架）。

---

## ② 母婴出海应用案例

**AGT-016 知量的反筒仓三规**：母婴大促是筒仓踩踏重灾区——运营定了秒杀排期，供应链的备货预测却按自然流量跑。第一规，**促销-预测条件化门禁**——任何促销/秒杀/降价排期进入计划系统的同一周内，需求预测必须重跑为「含该促销」的条件预测；**用无促销基线预测备货的促销等于裸奔**——门禁实现：促销登记字段是预测模型输入的必填协变量（R22 联合预测的「营销协变量强制登记」在此闭环）；第二规，**跨职能动作单**——定价/促销/备货的任何跨职能动作以标准动作单流转：动作（降 15%）×窗口（3 天）×预期 lift 分布（不是点估计）×库存依赖——拒绝口头同步，lift 必须给分布是因为备货要按分位数而非均值决策；第三规，**动作后复盘回填**——每次促销的实际 lift 回填进动作库，校准下一次的 lift 分布——没有回填的组织每次大促都在重新发明 lift 猜测。

---

## ③ 代码模板

```python
"""反筒仓：促销条件化门禁、跨职能动作单、lift 复盘回填"""

def promo_forecast_gate(promo: dict, forecast: dict) -> dict:
    """促销周预测必须条件化于该促销"""
    if not forecast.get("conditioned_on_promo"):
        return {"approved": False,
                "rule": "用无促销基线预测备货的促销=裸奔"}
    return {"approved": True}

def action_ticket(action: dict) -> dict:
    """跨职能动作单：lift 必须分布非点估计"""
    required = {"action", "window", "lift_distribution", "inventory_dependency"}
    missing = required - set(action)
    if missing:
        return {"valid": False, "missing": sorted(missing),
                "rule": "拒绝口头同步——lift 给分布是因为备货按分位数决策"}
    dist = action["lift_distribution"]
    return {"valid": True, "p90_lift": dist.get("p90"),
            "rule": "备货量按 p90 备货、资金按 p50 占用"}

def lift_feedback_loop(promo_log: list) -> dict:
    """实际 lift 回填校准下一次"""
    if len(promo_log) < 3:
        return {"status": "样本不足——继续积累", "n": len(promo_log)}
    errors = [abs(p["actual_lift"] - p["predicted_lift"]) / p["actual_lift"] for p in promo_log]
    mape = sum(errors) / len(errors)
    return {"lift_mape": round(mape, 3), "n": len(promo_log),
            "verdict": "lift 库可信" if mape < 0.3 else "lift 猜测漂移——重校准",
            "rule": "没有回填的组织每次大促都在重新发明 lift 猜测"}

# 场景 1：条件化门禁
assert not promo_forecast_gate({}, {"conditioned_on_promo": False})["approved"]
assert promo_forecast_gate({}, {"conditioned_on_promo": True})["approved"]

# 场景 2：动作单
t = action_ticket({"action": "降15%", "window": "3d", "lift_distribution": {"p50": 1.8, "p90": 2.6}, "inventory_dependency": "爆款仓"})
assert t["valid"] and t["p90_lift"] == 2.6

# 场景 3：回填
l = lift_feedback_loop([{"actual_lift": 2.0, "predicted_lift": 1.8}] * 4)
assert l["lift_mape"] == 0.1 and "可信" in l["verdict"]
print(f"[✓] 反筒仓三规：条件化门禁、动作单（p90 {t['p90_lift']}x）、lift MAPE {l['lift_mape']:.0%}")
```


---

## ④ 技能关联

- 同席联合预测：[Skill-JointSalesInventory-Forecasting-MultiTask](Skill-JointSalesInventory-Forecasting-MultiTask.md)——营销协变量强制登记的上游闭环
- 同席提案裁决：[Skill-SPORD-Simulation-Propose-OR-Dispose](Skill-SPORD-Simulation-Propose-OR-Dispose.md)——动作单即提案-裁决接口的载体
- 定价联动：[Skill-CausalPricingGov-ActWaitExperiment](../17-价格优化/Skill-CausalPricingGov-ActWaitExperiment.md)——EXPERIMENT 态促销是 lift 库的数据生产线

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——门禁与动作单是流程资产 |
| 效果杠杆 | 高——大促缺货与积压的双向损耗直接收敛 |
| 风险点 | lift 分布的冷启动（前 3 次促销靠类目先验） |
| 母婴适配 | 大促脉冲+标品可预测性强，条件化预测收益最大 |
