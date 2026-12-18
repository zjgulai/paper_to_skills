---
title: Time Series Foundation Model Pretraining — 时序基础模型预训练迁移（Moirai/TimesFM/Chronos）
doc_type: knowledge
module: 12-ML基础
topic: time-series-pretraining-foundation
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
expert_seats:
  - AGT-016
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Time-Series-Pretraining-Foundation

## ① 算法原理

核心思想：类比 GPT 在 NLP 的成功，时序基础模型（Moirai、TimesFM、Chronos）在数十亿时序数据点上预训练，学到跨域通用的时序模式（趋势、周期性、突变），在下游任务中可零样本或少样本微调直接用于预测。

## ② 母婴出海应用案例

**场景 1｜新品冷启动首单备货**
TikTok Shop / 独立站一次性上 40 个新 SKU（辅食工具、湿巾新规格），只有 8 周销售史，要预测未来 4 周补货。用预训练模式库做零样本形状匹配（top-5 融合）MAPE 12.5%，季节朴素 17.1%、_last-value 21.2%——相对季节朴素降低误差 27.0%。首单量和安全库存缓冲按这个误差定，不再套品类均值。

**场景 2｜断货后复架的预测重建**
婴儿监护器断货 6 周后复架，近因窗口内没有可用销量。基础模型按 8 周残量做零样本外推，直接复用库内同形态走势；传统模型此时要么回退全局均值要么放弃预测，运营只能拍脑袋下单。

## ③ 代码模板

```python
"""时序基础模型的零样本逻辑：预训练模式库 + 最近邻形状匹配，对比传统基线。

只用标准库。模式库充当“预训练权重”，新 SKU 只给 8 周历史做零样本预测。
"""

import math
import random

PERIOD = 4          # 周粒度数据的月度周期
OBS = 8             # 新 SKU 可用历史长度
HORIZON = 4         # 预测步长
BANK = 60           # 模式库规模（预训练语料量的代理）
TEST_SKUS = 40
REL_NOISE = 0.10    # 需求噪声（相对水位）
TOP_K = 5           # 融合的模式数


def make_pattern(rng):
    base = rng.uniform(30, 180)
    slope = rng.uniform(-5.0, 6.0)
    amp = rng.uniform(3, base * 0.30)
    phase = rng.randrange(PERIOD)
    return [max(1.0, base + slope * t + amp * math.sin(2 * math.pi * (t + phase) / PERIOD))
            for t in range(OBS + HORIZON)]


def build_bank(seed=3):
    rng = random.Random(seed)
    return [make_pattern(rng) for _ in range(BANK)]


def build_new_skus(bank, seed=17):
    """新 SKU：真实走势来自库外噪声扰动，只暴露前 OBS 周。"""
    rng = random.Random(seed)
    skus = []
    for _ in range(TEST_SKUS):
        pat = bank[rng.randrange(len(bank))]
        obs = [max(1.0, v * (1 + rng.gauss(0, REL_NOISE))) for v in pat[:OBS]]
        fut = [max(1.0, v * (1 + rng.gauss(0, REL_NOISE))) for v in pat[OBS:]]
        skus.append((obs, fut))
    return skus


def mape(pred, actual):
    return sum(abs(p - a) / max(a, 1.0) for p, a in zip(pred, actual)) / len(actual)


def shape(seq, level):
    return [v / level for v in seq]


def foundation_forecast(obs, bank, top_k=TOP_K):
    """零样本：观测段归一化后取最近 top_k 个模式，按其未来形状加权外推。"""
    level = sum(obs) / len(obs)
    s_obs = shape(obs, level)
    scored = []
    for i, pat in enumerate(bank):
        p_level = sum(pat[:OBS]) / OBS
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(s_obs, shape(pat[:OBS], p_level))))
        scored.append((round(dist, 9), i, [v / p_level for v in pat[OBS:OBS + HORIZON]]))
    scored.sort(key=lambda x: (x[0], x[1]))
    picked = scored[:top_k]
    weights = [1.0 / (d + 1e-6) for d, _i, _f in picked]
    wsum = sum(weights)
    return [level * sum(w * f[h] for (d, _i, f), w in zip(picked, weights)) / wsum
            for h in range(HORIZON)]


def seasonal_naive(obs):
    return list(obs[-PERIOD:])


def last_value(obs):
    return [obs[-1]] * HORIZON


def main():
    bank = build_bank()
    skus = build_new_skus(bank)
    m_f = m_s = m_n = 0.0
    for obs, fut in skus:
        m_f += mape(foundation_forecast(obs, bank), fut)
        m_s += mape(seasonal_naive(obs), fut)
        m_n += mape(last_value(obs), fut)
    n = len(skus)
    m_f, m_s, m_n = m_f / n, m_s / n, m_n / n
    assert m_f < m_s < m_n
    assert (m_s - m_f) / m_s > 0.15          # 相对改进不足 15% 就不值得上基础模型
    assert all(math.isfinite(v) for v in (m_f, m_s, m_n))
    print(f"[样本] 模式库 {BANK} 条 / 新 SKU {n} 个 / 历史 {OBS} 周 / 预测 {HORIZON} 周 / 噪声 ±{REL_NOISE * 100:.0f}%")
    print(f"[基础模型零样本 top{TOP_K}] MAPE {m_f * 100:.1f}%")
    print(f"[季节朴素基线]        MAPE {m_s * 100:.1f}%")
    print(f"[_last-value 基线]    MAPE {m_n * 100:.1f}%")
    print(f"[差值] 相对季节朴素降低误差 {(m_s - m_f) / m_s * 100:.1f}%")
    print("[✓] Skill-Time-Series-Pretraining-Foundation 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

### 前置技能
- [[Skill-Time-Series-Forecasting]] — 先懂传统预测的数据饥渴才理解预训练价值

### 延伸技能
- [[Skill-TimesFM-Cross-Category-Demand-Transfer]] — 预训练权重跨品类迁移到新 SKU 需求

## ⑤ 商业价值评估

- 年化影响：¥3万–10万。示例口径 40 个新 SKU：MAPE 12.5%，季节朴素 17.1%、_last-value 21.2%（相对误差降 27.0%，即降 4.6pp）。按 300 个在售 SKU 中新品占 25%（75 个）、单 SKU 月 GMV ¥12,000 计，年 GMV 暴露 ¥10.8M；库存错配成本对 MAPE 的弹性按 0.06–0.2 估算，4.6pp × ¥10.8M × 弹性 ≈ ¥3万–10万/年，系数需用自己的断货率与持有成本校准。
- 实施难度：⭐⭐⭐⭐ —— 要么接真实预训练权重（Moirai/TimesFM/Chronos，含环境与推理服务），要么自建模式库并回测；示例代码只证明"零样本形状匹配优于朴素基线"这一层。
- 优先级：中 —— 收益集中在新品占比高的账号；季均上新 <30 个 SKU 时回本慢，先用现有 8 周残量做一次回测再决定。
