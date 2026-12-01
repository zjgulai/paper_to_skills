---
title: Quarterly OKR Leading Indicator Early Warn — 季度目标先行指标偏离预警
doc_type: knowledge
module: 03-时间序列
topic: quarterly-okr-leading-indicator-early-warn
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:KPIRoot-leading-indicator
roadmap_phase: phase4
---

# Skill Card: Quarterly OKR Leading Indicator Early Warn — 季度目标先行指标预警

> **论文**：KPIRoot+ & Granger-Causal Leading Indicator Early Warning Systems (arXiv)
> **来源**：`arxiv-search:KPIRoot-leading-indicator` | **桥梁**: 03-时间序列 ↔ 01-因果推断 ↔ 23-运营财务 | **类型**: 先行指标预警
> **核心价值**：利用格兰杰因果先行关系（如“自然搜索排名/加购率/客诉率变化领先 GMV 与净毛利 10–14 天”），在滞后结果指标（GMV/利润）尚未掉下来之前提前发出早期预警，补厚 `SP-03` 并支撑 `AGT-001`（衡远）。

---

## ① 算法原理

### 核心思想

等月底财务 P&L 出来才发现利润不达标已经晚了一个月；**先行指标预警**监控领先滞后指标 $k$ 天的上游信号残差：

```
典型母婴电商先行→滞后链路:
  - 自然关键词首页占比下降 (Lead -14d) → 自然单量与 TACOS 恶化
  - 差评率/退货申请率上升 (Lead -10d) → 转化率下跌与毛利侵蚀
  - 核心 SKU 可售天数 (DOS) 跌破海运补货周期 (Lead -21d) → 断货停售

仅当“至少 2 个独立先行指标连续 3 天偏离预测区间 > 2σ”时触发预警（控制误报疲劳）
```

---

## ② 母婴出海应用场景

### 场景：季度经营目标周度早期预警例会（`SP-03`）

**业务痛点**：某主力奶瓶转化率看似正常，但其实是因为加大了低毛利站内广告勉强维持单量，背后自然排名已连续 5 天下滑、退货率悄然升了 1.2%。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 年度季度战略与目标体系）。
- **不越权红线（L4 人工门控）**：**先行指标预警仅用于触发经营复盘会审，严禁自动触发广告关停、调价或人员绩效扣分**。

---

## ③ 代码模板

```python
"""
Quarterly OKR Leading Indicator Early Warn
多先行指标残差偏离与连续确认防误报预警器
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class LeadingSignal:
    metric: str
    z_deviation: float
    consecutive_days: int
    lead_days_to_gmv: int


def evaluate_early_warning(signals: List[LeadingSignal], z_thresh: float = 2.0, min_days: int = 3) -> Dict[str, object]:
    triggered = [
        {"metric": s.metric, "z": s.z_deviation, "lead_days": s.lead_days_to_gmv}
        for s in signals
        if abs(s.z_deviation) >= z_thresh and s.consecutive_days >= min_days
    ]
    status = "EARLY_WARNING_RED" if len(triggered) >= 2 else ("WATCHLIST_AMBER" if len(triggered) == 1 else "ON_TRACK_GREEN")
    return {"status": status, "triggered_signals": triggered}


def run_demo():
    sigs = [
        LeadingSignal("Organic_Rank_Top10_Share", z_deviation=-2.6, consecutive_days=4, lead_days_to_gmv=14),
        LeadingSignal("Cart_Add_Rate", z_deviation=-2.2, consecutive_days=3, lead_days_to_gmv=10),
        LeadingSignal("Refund_Initiation_Rate", z_deviation=1.1, consecutive_days=2, lead_days_to_gmv=7),
    ]
    print("Quarterly OKR Leading Indicator Early Warn — 先行指标预警")
    res = evaluate_early_warning(sigs)
    print(f"  -> {res}")
    assert res["status"] == "EARLY_WARNING_RED" and len(res["triggered_signals"]) == 2
    print("[✓] Quarterly OKR Leading Indicator Early Warn 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游拆解**：[[Skill-Strategic-OKR-Causal-Decomposition]]（确定关键因果指标树）
- **协同岗位**：`AGT-001`（衡远）↔ `AGT-038`（VOC 体验预警）↔ `AGT-018`（库存预警）
- **下游联动**：[[Skill-Quarterly-Rolling-Forecast-Rebalancing]]（红灯预警触发滚动预算再平衡）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `SP-03` 提升至 4 卡，提前 10–14 天暴露经营风险。
- **预期价值**：通过连续多日双信号确认机制减少告警疲劳，留出充足纠偏时间。
- **实施难度**：⭐⭐☆☆☆（基于每日店铺运营指标序列即可运行）。
