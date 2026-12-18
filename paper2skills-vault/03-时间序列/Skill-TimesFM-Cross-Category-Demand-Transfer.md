---
title: TimesFM-Cross-Category-Demand-Transfer
doc_type: knowledge
module: 03-时间序列
topic: timesfm-cross-category-demand-transfer
status: stable
created: 2026-08-07
updated: 2026-08-07
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-016
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: TimesFM 跨品类需求迁移

> **论文**：TimesFM: Time Series Foundation Model for Universal Forecasting（Das et al., Google, ICML 2025）

## ① 算法原理

TimesFM 把时序当"语言"建模：先把销量序列切成 patch token，用 decoder-only Transformer 预测未来分位数 P10/P50/P90。关键在于用跨行业海量序列预训练，学到"趋势+季节+波动"的通用语法，zero-shot 即可泛化到历史不足 30 天的新 SKU。**跨学科迁移**：把 NLP 大模型 pre-train → zero-shot transfer 的范式迁到时序预测，解决传统 Prophet/ARIMA 冷启动失灵问题。关键假设：新品销量模式与成熟品类有结构性相似；patch 长度匹配业务周期（建议 7 天）。

## ② 母婴出海应用案例

**场景A：新品上架首月需求预测**
- 业务问题：新款恒温奶瓶刷只有 21 天销量，广告刚起量，采购需决定首批追加量
- 数据要求：新品近 21-30 天日销量 + 同类成熟 SKU 历史销量（奶瓶/纸尿裤等）
- 预期产出：未来 14/28 天 P10/P50/P90 需求；建议补货区间；缺货概率
- 业务价值：年上新 120 个 SKU，首批误采从 ±40% 降到 ±20%，年化减少 36-96 万元

**三轨验证**：
- **成本**：接入约 3-5 人天；数据接入需日销量历史（自有即可）
- **合规**：仅用自有交易与库存数据，不触碰用户隐私
- **风险**：直接按 P90 激进下单会放大滞销风险，需结合现金流阈值做上限约束

**场景B：跨仓库需求分配优化**
- 业务问题：美东/美西仓共享安全库存，新品需求不稳，易出现一仓缺货一仓积压
- 数据要求：分仓销量、履约时效、仓租、调拨成本 + 分位数预测结果
- 预期产出：按 P50 做基线分仓，按 P90 预留缓冲，输出调拨建议
- 业务价值：减少紧急空运与跨仓调拨成本，库存周转改善 10-15%

**三轨验证**：
- **成本**：需 WMS/ERP 打通，实施成本中等
- **合规**：仓间调拨属内部运营；需保证报关与库存台账一致
- **风险**：若模型把营销脉冲误判为长期趋势会造成局部压货，需周级滚动重算

## ③ 代码模板

```python
from __future__ import annotations
import math
from statistics import mean
from typing import Dict, List

def percentile(vals: List[float], q: float) -> float:
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return vals[lo] if lo == hi else vals[lo]*(1-pos+lo) + vals[hi]*(pos-lo)

class MiniTimesFM:
    def __init__(self, patch_size: int = 7):
        self.patch_size = patch_size
        self.lib: List[Dict] = []

    def _norm(self, vals: List[float]) -> List[float]:
        b = mean(vals)
        return [v/b if b else 0.0 for v in vals]

    def fit(self, histories: Dict[str, List[float]]):
        for cat, series in histories.items():
            if len(series) < self.patch_size * 3:
                continue
            for s in range(len(series) - self.patch_size*2 + 1):
                ctx = series[s:s+self.patch_size]
                fut = series[s+self.patch_size:s+self.patch_size*2]
                self.lib.append({"ctx_n": self._norm(ctx), "fut_r": self._norm(fut)})

    def predict(self, series: List[float], horizon: int = 7) -> Dict[str, List[float]]:
        ctx = series[-self.patch_size:]
        ctx_n = self._norm(ctx)
        level = mean(ctx)
        dists = sorted(self.lib, key=lambda x: math.sqrt(sum((a-b)**2 for a,b in zip(ctx_n, x["ctx_n"]))))[:8]
        paths = [[max(0.0, level * r) for r in item["fut_r"][:horizon]] for item in dists]
        p10, p50, p90 = [], [], []
        for i in range(horizon):
            bucket = sorted(p[i] for p in paths)
            p10.append(round(percentile(bucket, 0.1), 2))
            p50.append(round(percentile(bucket, 0.5), 2))
            p90.append(round(percentile(bucket, 0.9), 2))
        return {"p10": p10, "p50": p50, "p90": p90}

if __name__ == "__main__":
    histories = {
        "diaper": [92,95,101,104,108,118,111,97,99,106,110,115,126,119,103,105,112,116,120,131,123],
        "bottle": [48,50,52,55,58,64,61,51,53,56,60,62,69,66,54,56,59,63,65,72,68],
    }
    new_sku = [12,13,15,16,18,20,19,14,15,16,18,19,22,21]
    model = MiniTimesFM(patch_size=7)
    model.fit(histories)
    fc = model.predict(new_sku, horizon=7)
    print("P10:", fc["p10"])
    print("P50:", fc["p50"])
    print("P90:", fc["p90"])
    assert len(fc["p50"]) == 7
    assert all(a<=b<=c for a,b,c in zip(fc["p10"], fc["p50"], fc["p90"]))
    print("[✓] TimesFM 跨品类需求迁移测试通过")
```

## ④ 技能关联

- 前置技能：[[Skill-TimeCMA-LLM-Forecasting]]、[[Skill-Adaptive-Forecast-Accuracy-Optimization]]
- 延伸技能：[[Skill-Conformal-Time-Series-Forecasting]]、分层需求调和预测
- 可组合：[[Skill-Adaptive-Reorder-Point-Kalman]]（预测→安全库存→补货链路）

## ⑤ 商业价值评估

- ROI预估：新品备货误差从 ±40% 降到 ±20%，年化减少 36-96 万元误采损失
- 实施难度：⭐⭐⭐☆☆
- 优先级评分：⭐⭐⭐⭐⭐
- 评估依据：适合历史短、决策快、SKU 多的母婴新品；收益直接体现为缺货减少和滞销减少
