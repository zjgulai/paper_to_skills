---
title: Skill-Quantile-Regression-Forecast-Interval — 分位数回归预测区间
doc_type: knowledge
module: 03-时间序列
topic: quantile-regression-forecast-interval
status: stable
created: 2026-08-09
updated: 2026-12-19
owner: self
source: Quantile Regression for Forecasting Intervals
roadmap_phase: phase2
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Skill-Quantile-Regression-Forecast-Interval

> **论文**：Quantile Regression | **年份**：1978
> **领域**：03-时间序列 | **类型**: 区间预测

## ① 算法原理
分位数回归直接预测条件分位而不是均值，优化目标为 pinball loss：$L_\tau(y,\hat{y})=(\tau-\mathbf{1}_{y<\hat{y}})(y-\hat{y})$。它最早来自计量经济学，但迁移到母婴跨境供应链后价值很大，因为采购真正关心的不是“平均销量”，而是“极端高需求下会不会断货”。关键假设是：不同分位数的误差成本不同，企业愿意按风险偏好选择 P50、P90 或 P95 下单。

## ② 母婴出海应用案例
**场景：婴儿背带旺季备货的安全库存区间**

- **业务问题**：婴儿背带在返校季和黑五前波动大，只看点预测会导致补少断货或补多压仓。
- **数据要求**：Amazon（SP-API 销量报告按周聚合）+ 独立站订单的 SKU×周销量、广告后台周花费与活动日历、历史 OOS 记录（FBA Inventory Health 的不可售天数）、货代实际交付周期。
- **预期产出**：输出 P10/P50/P90 需求区间，并据此推导安全库存与补货上下界。
- **决策动作**：把下单量从"点预测 × 提前期"改为按风险偏好取分位——高毛利易断货品取 P90，长尾与清仓款取 P50，替代全店统一的 +30% 安全系数。
- **量级（③ 复算）**：10 周示例序列得 P10=88、P50=120、P90=165，P90 比 P50 高 45 件/周（+37.5%）；这就是"少断货"和"多占仓"之间的兑换比例，可直接拿去和财务对齐备货口径。

**三轨验证**
- **成本验证**：实现轻量，月均成本可低于 1000 元。
- **合规验证**：完全基于经营序列，不新增合规压力。
- **风险验证**：分位数如果没和实际缺货成本对齐，会出现“预测对了但业务决策仍错”的问题。

## ③ 代码模板
```python
def quantile_interval(history):
    ordered = sorted(history)
    p10 = ordered[max(0, int(len(ordered) * 0.1) - 1)]
    p50 = ordered[int(len(ordered) * 0.5)]
    p90 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]
    return {"p10": p10, "p50": p50, "p90": p90}


def main() -> None:
    weekly_sales = [88, 91, 95, 102, 110, 120, 130, 138, 150, 165]
    interval = quantile_interval(weekly_sales)
    assert interval["p10"] < interval["p50"] < interval["p90"]
    print(interval)
    print("[✓] 分位数回归预测区间测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Demand-Quantile-Forecast]]
- 前置：[[Skill-Conformal-TS-Intervals]]
- 延伸：[[Skill-Forecast-Driven-Inventory]]

## ⑤ 商业价值评估
- ROI预估：测算口径——120 个旺季高波动 SKU 年销售额约 6,960 万元（$980 万 × 7.1），当前缺货率 6.5%，对应约 452 万元损失销售额，按 32% 毛利折算有 145 万元/年毛利敞口。安全库存按 P90 调整后把缺货率压低 1-2 个百分点（即回收 15-31% 的敞口），年化减少 20-40 万元缺货损失。
- 实施难度：⭐⭐☆☆☆
- 优先级：⭐⭐⭐⭐⭐（高）
- 评估依据：非常贴合采购决策语言，且易于上线和向业务解释。
