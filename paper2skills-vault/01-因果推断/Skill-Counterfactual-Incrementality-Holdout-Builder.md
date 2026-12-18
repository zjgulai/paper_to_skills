---
doc_type: skill-card
module: 01-因果推断
topic: 增量归因与反事实基线构造
title: Skill-Counterfactual-Incrementality-Holdout-Builder
domain: 01-因果推断
expert_seats: ["MGT-002"]
tags: [synthetic-control, incrementality, counterfactual, geo-lift, c-040, mgt-002]
source: arxiv:2609.18257
created: 2026-12-02
roadmap_phase: phase4
---

# 增量归因与合成控制反事实基线构造（Counterfactual Incrementality & Holdout Builder）

> **归属数字专家**：`MGT-002`（地利 · 首席增长官） | **画布定位**：`C-040` 经营口径与效果评估 · 增量归因与反事实构造

## ① 算法原理

广告平台后台自报的归因 ROAS（Platform-Reported ROAS）普遍把自然复购与品牌搜索老客抢归为广告功劳，虚高往往达 2~3 倍。为落实 `MGT-002` 的 **“增量归因与反事实构造”** 核心职责，本 Skill 基于 **合成控制法（Synthetic Control Method, SCM）** 与准实验干预测度（`arXiv:2609.18257`），构造“假如未追加该笔站外/红人投放，干预区域原本会产生多少自然销量”的反事实基线 $\hat{Y}_{1t}(0)$：

1. **干预前拟合权重求解**：在凸组合权重约束 $w_j \ge 0, \sum_{j=2}^{J+1} w_j = 1$ 下，用未投放对照区域（Control Geos/DMAs）拟合实验区干预前轨迹，校验干预前相对均方根误差 $\text{Pre-NRMSE} \le \epsilon$。
2. **真实增量毛利与 iROAS 判定**：
   $$\widehat{\text{Lift}} = \sum_{t > T_0} \left(Y_{1t} - \sum_{j=2}^{J+1} w_j^* Y_{jt}\right), \quad \text{iROAS} = \frac{\widehat{\text{Lift}}}{\text{IncrementalAdSpend}}$$
   若干预前基线拟合失真（$\text{Pre-NRMSE} > \epsilon$），直接拒绝输出增量结论并提示重选对照池，杜绝伪因果决策。

## ② 母婴出海应用场景

1. **美国州级（DMA）TikTok 达人种草对 Amazon 自然搜索外溢增量测算**：在德州与加州加投母婴红人矩阵，以佛州/俄亥俄等对照州合成反事实基线，测算包含 Amazon 端外溢订单在内的真实全渠道 iROAS。
2. **品牌词付费搜索竞价（Brand Search Ads）停投留白实验**：验证关停自身品牌词防御广告后自然点击承接比例，砍掉纯蚕食自然流量的冗余消耗。
3. **统一效果评估口径（`C-040`）**：将平台归因系数校准因子（Calibration Multiplier）回写给投放席位 `AGT-032`。

## ③ 代码模板

```python
import math
from typing import Dict, List


def evaluate_synthetic_incrementality(
    treated_pre: List[float],
    treated_post: List[float],
    donors_pre: List[List[float]],
    donors_post: List[List[float]],
    weights: List[float],
    incremental_spend: float,
    max_pre_nrmse: float = 0.08,
) -> Dict[str, object]:
    """用合成控制权重校验干预前反事实拟合优度并计算真实增量 iROAS."""
    synth_pre = [
        sum(w * donors_pre[j][t] for j, w in enumerate(weights))
        for t in range(len(treated_pre))
    ]
    mse = sum((treated_pre[t] - synth_pre[t]) ** 2 for t in range(len(treated_pre))) / len(treated_pre)
    mean_pre = sum(treated_pre) / len(treated_pre)
    pre_nrmse = round(math.sqrt(mse) / max(mean_pre, 1e-6), 4)

    if pre_nrmse > max_pre_nrmse:
        return {"valid_counterfactual": False, "pre_nrmse": pre_nrmse, "incremental_lift": None, "iroas": None}

    synth_post = [
        sum(w * donors_post[j][t] for j, w in enumerate(weights))
        for t in range(len(treated_post))
    ]
    lift = round(sum(treated_post[t] - synth_post[t] for t in range(len(treated_post))), 2)
    iroas = round(lift / max(incremental_spend, 1e-6), 4)
    return {
        "valid_counterfactual": True,
        "pre_nrmse": pre_nrmse,
        "incremental_lift": lift,
        "iroas": iroas,
    }


if __name__ == "__main__":
    t_pre = [100.0, 104.0, 98.0, 102.0]
    d_pre = [[90.0, 94.0, 88.0, 92.0], [110.0, 114.0, 108.0, 112.0]]
    t_post = [135.0, 142.0, 138.0]
    d_post = [[95.0, 98.0, 96.0], [115.0, 118.0, 116.0]]

    ok = evaluate_synthetic_incrementality(t_pre, t_post, d_pre, d_post, [0.5, 0.5], incremental_spend=30.0)
    assert ok["valid_counterfactual"] is True and ok["pre_nrmse"] == 0.0
    assert ok["incremental_lift"] == 96.0 and ok["iroas"] == 3.2

    bad = evaluate_synthetic_incrementality([100.0, 150.0], t_post, [[80.0, 82.0]], [d_post[0]], [1.0], 30.0)
    assert bad["valid_counterfactual"] is False
    print(f"[✓] 增量归因与反事实基线构造测试通过: lift={ok['incremental_lift']} iroas={ok['iroas']}")
```

## ④ 技能关联

- **异常分派与促销组合**：[Skill-Anomaly-Queue-Dispatch-Promo-Content-Mix](../15-营销投放分析/Skill-Anomaly-Queue-Dispatch-Promo-Content-Mix.md)
- **规则下沉与结算校准**：[Skill-Settlement-Reconciliation-Rule-Sink-Audit](../23-运营财务/Skill-Settlement-Reconciliation-Rule-Sink-Audit.md)

## ⑤ 商业价值评估

- **戳破广告后台自嗨归因泡沫**：识别真正带来新增母婴家庭的渠道，砍掉抢功型无效投放。
- **量化站外种草对站内成交的真实外溢价值**：解决 TikTok/YouTube 达人无法靠点击归因衡量全貌的难题。
