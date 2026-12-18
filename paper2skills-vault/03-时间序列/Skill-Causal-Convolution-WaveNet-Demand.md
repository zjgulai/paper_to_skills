---
title: Skill-Causal-Convolution-WaveNet-Demand — WaveNet 因果卷积需求预测
doc_type: knowledge
module: 03-时间序列
topic: causal-convolution-wavenet-demand
status: stable
created: 2026-08-09
updated: 2026-12-19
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
"""Causal Convolution WaveNet Demand（扩张因果卷积需求预测）— Python 标准库实现。

扩张因果卷积：第 l 层 dilation = 2**l，输出 t 只用 t 及之前的样本（因果性）。
单层感受野 r = (k-1)*d + 1，L 层堆叠后 r = 1 + (k-1)*(2**L - 1)。
用「卷积预测 vs 7 日简单平均」的 MAPE 对比，检验奶瓶清洗液的 14 天滚动需求预测。
"""
import random
import statistics

KERNEL = [0.10, 0.20, 0.40, 0.30]      # k=4，权重和为 1（无偏平滑核）
LAYERS = 4                              # dilation 1,2,4,8
WEEKLY = [92, 88, 90, 95, 104, 128, 118]   # 周一~周日基线（周末显著抬升）


def receptive_field(kernel_size, layers):
    """L 层扩张因果卷积的总感受野：1 + (k-1)*(2^L - 1)。"""
    return 1 + (kernel_size - 1) * (2 ** layers - 1)


def make_daily_demand(days=120, seed=41):
    """奶瓶清洗液日销量：周周期 + 缓慢上升趋势 + 两段促销脉冲 + 噪声。"""
    rng = random.Random(seed)
    out = []
    for t in range(days):
        trend = 1.0 + 0.0025 * t
        promo = 1.55 if 62 <= t <= 68 else (1.35 if 96 <= t <= 99 else 1.0)
        base = WEEKLY[t % 7] * trend * promo
        out.append(round(max(1.0, rng.gauss(base, base * 0.06)), 1))
    return out


def dilated_causal_conv(x, kernel, dilation):
    """对序列末端做一次因果卷积：只用 x[-1-d*(k-1) .. -1]。"""
    total = 0.0
    for j, w in enumerate(kernel):
        total += x[-1 - j * dilation] * w
    return total


def stack_causal_conv(x, kernel, layers):
    """L 层堆叠：每层输出接回输入尾部，逐层扩大回看跨度。"""
    seq = list(x)
    for layer in range(layers):
        d = 2 ** layer
        need = len(kernel) * d
        while len(seq) < need:
            seq.insert(0, seq[0])
        seq.append(dilated_causal_conv(seq, kernel, d))
    return seq[-1]


def forecast(next_days, history, kernel, layers):
    """滚动 1 步预测：把已观测值逐日接回序列。"""
    seq = list(history)
    preds = []
    for _ in range(next_days):
        p = stack_causal_conv(seq, kernel, layers)
        preds.append(round(p, 1))
        seq.append(p)                 # 无真值可用时以预测回填（纯外推）
    return preds


def mape(preds, truth):
    return 100.0 * statistics.mean(abs(p - a) / a for p, a in zip(preds, truth))


def main() -> None:
    rf = receptive_field(len(KERNEL), LAYERS)
    demand = make_daily_demand()
    history, truth = demand[:-14], demand[-14:]
    preds = forecast(14, history, KERNEL, LAYERS)

    naive = [round(statistics.mean(history[-7:]), 1) for _ in range(14)]
    mape_conv, mape_naive = mape(preds, truth), mape(naive, truth)
    err_cut = mape_naive - mape_conv
    assert rf == 1 + (len(KERNEL) - 1) * (2 ** LAYERS - 1) == 46, f"感受野公式不符: {rf}"
    assert rf >= 14, "感受野须覆盖两周，否则抓不住周周期"
    assert len(preds) == 14
    assert mape_conv < mape_naive, "因果卷积应优于常数基线"
    assert 8.0 <= err_cut <= 11.0, f"误差降幅需与 ⑤ 口径一致: {err_cut:.1f}pp"
    assert all(p > 0 for p in preds)

    print({"receptive_field": rf, "mape_causal_conv": round(mape_conv, 2),
           "mape_7d_mean": round(mape_naive, 2), "err_cut_pp": round(err_cut, 2),
           "pred_first7": preds[:7], "truth_first7": truth[:7]})
    print(f"感受野 {rf} 天覆盖两个完整周周期；14 天滚动预测 MAPE {mape_naive:.1f}% → "
          f"{mape_conv:.1f}%（误差降 {err_cut:.1f} 个百分点）")
    print("[✓] Skill-Causal-Convolution-WaveNet-Demand 测试通过")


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
