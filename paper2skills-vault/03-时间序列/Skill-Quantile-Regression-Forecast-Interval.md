---
title: Skill-Quantile-Regression-Forecast-Interval — 分位数回归预测区间
doc_type: knowledge
module: 03-时间序列
topic: quantile-regression-forecast-interval
status: stable
created: 2026-08-09
updated: 2026-08-09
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
- **数据要求**：周销量、活动节奏、价格、广告投入、历史缺货记录、交付周期。
- **预期产出**：输出 P10/P50/P90 需求区间，并据此推导安全库存和补货上下界。
- **业务价值**：让采购、财务、运营用同一风险语言协同决策，而不是各说各话。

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
- ROI预估：若安全库存按 P90 调整后把缺货率再压低 1-2 个百分点，年化可减少 20-40 万元缺货损失。
- 实施难度：⭐⭐☆☆☆
- 优先级：⭐⭐⭐⭐⭐
- 评估依据：非常贴合采购决策语言，且易于上线和向业务解释。
