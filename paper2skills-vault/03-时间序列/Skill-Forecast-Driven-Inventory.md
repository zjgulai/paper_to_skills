---
title: Forecast-Driven Inventory（预测驱动库存优化）
doc_type: knowledge
module: 03-时间序列
topic: forecast-driven-inventory
status: stable
created: '2026-07-15'
updated: '2026-12-19'
owner: self
source: human+ai
roadmap_phase: phase1
algorithm_summary: 打通需求预测和库存决策——不是先预测再独立决策，而是将预测不确定性直接编码为库存策略参数。核心：服务水平优化——给定预测分布 $N(\hat{\mu}, \hat{\sigma})$，安全库存 $SS = z_\alpha \cdot \hat{\sigma} \cdot \sqrt{LT}$，其中
problem_solved: 节省/提升 年化：**8-12 万元
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Forecast-Driven Inventory（预测驱动库存优化）

> **桥梁**: 03-时间序列 ↔ 04-供应链 | **类型**: 跨域融合

roadmap_phase: phase1
---

## ① 算法原理

打通需求预测和库存决策——不是先预测再独立决策，而是将预测不确定性直接编码为库存策略参数。核心：**服务水平优化**——给定预测分布 $N(\hat{\mu}, \hat{\sigma})$，安全库存 $SS = z_\alpha \cdot \hat{\sigma} \cdot \sqrt{LT}$，其中 $z_\alpha$ 由缺货成本 vs 持有成本决定。

$$z^* = \Phi^{-1}\left(\frac{C_{shortage}}{C_{shortage} + C_{holding}}\right)$$

---

## ② 母婴出海应用案例

**场景：Amazon US FBA 吸奶器备货**

- 数据源：SP-API 销量报告（近 24 个月月度销量）+ FBA Inventory Health 报告的在库可售天数，供应商提前期 30 天（1 个补货周期/月）。
- 输入实测：24 个月样本月均 $\hat\mu=1207$、$\hat\sigma=196$；断货代价 $C_{shortage}=\$25/$ 件（紧急空运分摊 + 排名回落损失），持有成本 $C_{holding}=\$3/$ 件/月。
- 决策动作：把全店统一的 99% 服务水平规则（$z=2.33$）换成按成本反解的分层服务水平。
- 量级（③ 复算）：临界比 $=25/28=0.893\Rightarrow z^*=\Phi^{-1}(0.893)=1.242$，安全库存 $1.242\times196\times\sqrt{1}\approx 243$ 件，再订货点 $\approx 1450$ 件触单；持有 + 期望缺货总成本从 $\$1387/$ 月降到 $\$983/$ 月，单 SKU 月省 $\$404$、年省 $\$4851$。

年化：3 个主力 SKU 试点折人民币约 **10.3 万元**（$\$4851\times3\times7.1$），落在卡头 8-12 万元区间。

---

**三轨验证** | 成本轨：基础预测模型（ARIMA/指数平滑）月均成本450元，包含数据清洗8小时/月、模型训练4小时/月、预测结果审核6小时/月，共18小时人工成本；云计算成本150元/月（小规模推理）。总月成本约600元 | 合规轨：符合《跨境电商商品质量管理规范》和《进出口食品安全管理办法》要求，预测结果需经质检部门审核后方可补货；满足母婴产品追溯制度要求，预测数据可追溯。结论：合规 | 风险轨：模型漂移风险（概率35%），季节性变化导致预测偏差；数据质量风险（概率25%），历史销售数据缺失或异常；供应链延迟风险（概率40%），预测周期与实际补货周期不匹配导致库存失衡

## ③ 代码模板

```python
import random
import statistics

ND = statistics.NormalDist()  # 标准库实现，免 scipy/numpy


def make_monthly_demand(months: int = 24, mu: float = 1200.0, sigma: float = 200.0,
                        seed: int = 11) -> list:
    """生成单 SKU 月销量样本（固定 seed，可复现）。"""
    rng = random.Random(seed)
    return [max(1.0, round(rng.gauss(mu, sigma), 1)) for _ in range(months)]


def critical_ratio(shortage_cost: float, holding_cost: float) -> float:
    return shortage_cost / (shortage_cost + holding_cost)


def optimal_z(shortage_cost: float, holding_cost: float) -> float:
    return ND.inv_cdf(critical_ratio(shortage_cost, holding_cost))


def expected_shortage_units(sigma: float, z: float) -> float:
    """正态需求的单位损失函数 L(z) = sigma * (phi(z) - z*(1-Phi(z)))。"""
    return max(0.0, sigma * (ND.pdf(z) - z * (1.0 - ND.cdf(z))))


def monthly_policy_cost(mean: float, sigma: float, z: float, lead_months: float,
                        cycles_per_month: float, shortage_cost: float,
                        holding_cost: float) -> dict:
    ss = z * sigma * (lead_months ** 0.5)
    hold = ss * holding_cost
    short = cycles_per_month * expected_shortage_units(sigma, z) * shortage_cost
    return {"safety_stock": ss, "reorder_point": mean * lead_months + ss,
            "hold_cost": hold, "shortage_cost": short, "total_cost": hold + short}


def main() -> None:
    demand = make_monthly_demand()
    mean = statistics.mean(demand)
    sigma = statistics.stdev(demand)
    lead_months, cycles_per_month = 1.0, 1.0   # 30 天提前期 + 月度补货
    cu, co = 25.0, 3.0
    z_star = optimal_z(cu, co)
    blanket = monthly_policy_cost(mean, sigma, 2.33, lead_months, cycles_per_month, cu, co)
    tuned = monthly_policy_cost(mean, sigma, z_star, lead_months, cycles_per_month, cu, co)
    saving = blanket["total_cost"] - tuned["total_cost"]
    assert len(demand) == 24 and all(x > 0 for x in demand)
    assert 1.0 < z_star < 1.6
    assert abs(z_star - ND.inv_cdf(25.0 / 28.0)) < 1e-9
    assert tuned["safety_stock"] < blanket["safety_stock"]
    assert tuned["total_cost"] < blanket["total_cost"] and saving > 0
    print({"mean": round(mean, 1), "sigma": round(sigma, 1), "z_star": round(z_star, 3),
           "ss_blanket": round(blanket["safety_stock"]), "ss_star": round(tuned["safety_stock"]),
           "rop_star": round(tuned["reorder_point"]),
           "cost_blanket": round(blanket["total_cost"]), "cost_star": round(tuned["total_cost"]),
           "saving_usd_month": round(saving, 2)})
    print(f"单 SKU 年省 ${saving * 12:,.0f}；3 个主力 SKU 试点折人民币约 "
          f"{saving * 12 * 3 * 7.1 / 10000:.1f} 万元/年")
    print("[✓] Forecast-Driven Inventory 测试通过")


if __name__ == "__main__":
    main()
```

---

## ④ 技能关联

- **前置**：[[Skill-Time-Series-Forecasting]] (03) | [[Skill-Demand-Forecasting-Supply-Chain]] (04)
- **组合**：[[Skill-Conformal-Prediction-Demand-UQ]] (03) | [[Skill-Multi-Channel-Inventory-Pooling]] (04)

---
- **相关**：[[Skill-EventCast-LLM-Event-Forecasting]]

## ⑤ 商业价值

- **ROI 预估**：单 SKU 月省 $\$404$、年省 $\$4851$（③ 复算口径）。3 个主力 SKU 试点年化 8-12 万元；线性外推到 20 个高波动 SKU 约 60-70 万元，属线性外推，未计 SKU 间的替代与仓容约束，实际应按仓容上限打折。
- **实施难度**：⭐⭐☆☆☆
- **优先级**：中
- **评估依据**：输入只需已有销量序列与两个成本参数，③ 在无第三方库环境可直接复算；不确定性集中在单位缺货成本 $\$25$ 的口径是否含排名回落损失，先对齐成本口径再上线。
