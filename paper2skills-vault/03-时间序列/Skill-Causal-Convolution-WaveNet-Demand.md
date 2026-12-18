---
title: Skill-Causal-Convolution-WaveNet-Demand — WaveNet 因果卷积需求预测
doc_type: knowledge
module: 03-时间序列
topic: causal-convolution-wavenet-demand
status: stable
created: 2026-08-09
updated: 2026-08-09
owner: self
source: WaveNet for Time Series Forecasting
roadmap_phase: phase2
expert_seats:
  - AGT-016
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Skill-Causal-Convolution-WaveNet-Demand

> **论文**：WaveNet: A Generative Model for Raw Audio | **年份**：2016
> **领域**：03-时间序列 | **类型**: 因果卷积预测

## ① 算法原理
WaveNet 用扩张因果卷积捕捉长依赖，单层感受野为 $r=(k-1)\cdot d+1$，多层堆叠后能在较少参数下看到很长历史。它原本是语音生成模型，但迁移到母婴需求预测很有意思：销量序列也像“信号”，尤其适合识别周周期、月度补货节奏和促销脉冲。关键假设：过去的局部模式对未来仍有预测价值，且卷积感受野足够覆盖补货周期。

## ② 母婴出海应用案例
**场景：奶瓶清洗液 30 天滚动需求预测**

- **业务问题**：奶瓶清洗液有明显周周期和短促销冲击，RNN 训练慢、传统模型又抓不住非线性波峰。
- **数据要求**：日销量、价格、广告点击、节假日、物流补货周期。
- **预期产出**：用因果卷积快速预测未来 30 天需求，给补货和广告配额提供依据。
- **业务价值**：降低快周转耗材的断货与紧急空运比例。

**三轨验证**
- **成本验证**：卷积结构推理快，线上成本可控，月均约 1500 元。
- **合规验证**：使用经营数据，无特殊合规风险。
- **风险验证**：如果促销跨度超过感受野，模型会漏掉长依赖，因此要按业务周期设计 dilation。

## ③ 代码模板
```python
def causal_convolution_sum(history, kernel, dilation):
    total = 0.0
    idx = len(history) - 1
    for weight in kernel:
        total += history[idx] * weight
        idx -= dilation
    return round(total, 2)


def main() -> None:
    history = [80, 82, 84, 90, 95, 98, 100, 104, 108, 112]
    kernel = [0.5, 0.3, 0.2]
    forecast = causal_convolution_sum(history, kernel, dilation=2)
    assert forecast > 100
    print({"forecast": forecast})
    print("[✓] WaveNet 因果卷积需求预测测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Streaming-Data-Forecasting]]
- 前置：[[Skill-SSM-Realtime-Signal-Tracking]]
- 延伸：[[Skill-Lead-Time-Demand-Integration-Model]]

## ⑤ 商业价值评估
- ROI预估：若短周期耗材预测误差下降 8-10%，可年化减少 15-35 万元紧急补货与缺货损失。
- 实施难度：⭐⭐⭐☆☆
- 优先级：⭐⭐⭐☆☆
- 评估依据：适合高频快消波动场景，但需要认真设定卷积感受野。
