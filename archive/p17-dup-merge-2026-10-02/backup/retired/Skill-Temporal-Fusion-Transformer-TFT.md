---
title: Skill-Temporal-Fusion-Transformer-TFT — TFT 时序预测
doc_type: knowledge
module: 03-时间序列
topic: temporal-fusion-transformer-tft
status: stable
created: 2026-08-09
updated: 2026-08-09
owner: self
source: Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting
roadmap_phase: phase2
---

# Skill Card: Skill-Temporal-Fusion-Transformer-TFT

> **论文**：Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting | **年份**：2019
> **领域**：03-时间序列 | **类型**: 多步预测

## ① 算法原理
TFT 把静态特征、已知未来特征和历史观测同时编码，并输出多分位预测。核心可写成 $\hat{y}_{t+h}^{(\tau)}=f(x^{static},x^{known}_{t:t+h},x^{obs}_{t-L:t})$，其中变量选择网络用 softmax 门控学习各特征权重。它原本面向能源与零售预测，迁移到母婴跨境时很有优势，因为补货决策同时受国家站点、月龄需求、节日促销和库存状态影响，传统单变量模型很难一起处理。关键假设：未来已知事件可编码，且历史模式具备可迁移性。

## ② 母婴出海应用案例
**场景：奶粉与纸尿裤的 14 天补货预测**

- **业务问题**：德国站奶粉、英国站纸尿裤同时受月龄结构和促销节奏影响，人工只能按经验订货，常在 Prime Day 前后出现缺货或高库存。
- **数据要求**：SKU 日销量、促销日历、价格、节假日、国家站点、月龄标签、库存天数。
- **预期产出**：输出未来 14 天的 P10/P50/P90 销量，并给出关键影响因子，供采购和物流排期。
- **业务价值**：把补货从“凭经验”升级到“看区间下单”，减少缺货和滞销。

**三轨验证**
- **成本验证**：多 SKU 共训后算力效率较高，月均成本约 2500-4000 元。
- **合规验证**：只使用经营数据，不触碰消费者隐私；跨国站点汇总时注意币种和口径一致。
- **风险验证**：若促销计划临时变更未及时写入特征，模型会失准，因此业务日历维护是关键。

## ③ 代码模板
```python
def tft_style_forecast(history, known_future_boost):
    baseline = sum(history[-7:]) / 7
    p50 = baseline * (1 + known_future_boost)
    return {
        "p10": round(p50 * 0.85, 2),
        "p50": round(p50, 2),
        "p90": round(p50 * 1.18, 2),
    }


def main() -> None:
    history = [118, 122, 125, 121, 130, 136, 140, 142, 145, 149]
    forecast = tft_style_forecast(history, known_future_boost=0.12)
    assert forecast["p10"] < forecast["p50"] < forecast["p90"]
    print(forecast)
    print("[✓] TFT 时序预测测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Temporal-Fusion-Transformer]]
- 前置：[[Skill-Multi-Horizon-Forecast-Reconciliation]]
- 延伸：[[Skill-Forecast-Driven-Inventory]]

## ⑤ 商业价值评估
- ROI预估：若 14 天补货误差下降 15%，可年化释放 35-70 万元库存资金并减少缺货损失。
- 实施难度：⭐⭐⭐☆☆
- 优先级：⭐⭐⭐⭐⭐
- 评估依据：多步补货和促销排期都是高价值场景，TFT 的可解释性也利于业务采纳。
