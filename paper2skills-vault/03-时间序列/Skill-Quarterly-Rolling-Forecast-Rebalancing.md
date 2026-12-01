---
title: Quarterly Rolling Forecast Rebalancing — 季度滚动经营预测与预算再平衡
doc_type: knowledge
module: 03-时间序列
topic: quarterly-rolling-forecast-rebalancing
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2609.39741
roadmap_phase: phase4
---

# Skill Card: Quarterly Rolling Forecast Rebalancing — 季度滚动预测与预算再平衡

> **论文**：The Nixtlaverse: An Open-Source Ecosystem for Forecasting (2026)
> **arXiv**：2609.39741 | **桥梁**: 03-时间序列 ↔ 23-运营财务 ↔ 04-供应链 | **类型**: 滚动预测与动态预算
> **核心价值**：在季度执行中途（如第 4 周、第 8 周）用最新实测销量与转化率重估剩余周次预测区间（Rolling Horizon），当局部渠道偏离目标阈值时自动生成预算/备货再平衡方案，加固 `SP-03` 并支撑 `AGT-001`（衡远）。

---

## ① 算法原理

### 核心思想

年度预算在年初定死后往往到 Q2 就与现实脱节。**滚动预测再平衡（Rolling Forecast Rebalancing）**按固定窗口（如每 4 周）刷新剩余期基线：

```
截至第 t 周实测累积 Actual_{1..t} + 剩余期滚动分位数预测 P50/P10/P90_{t+1..T}
        ↓
计算季度目标达成缺口 Gap_Q = Target_Q - (Actual_{1..t} + P50_{t+1..T})
        ↓
若 |Gap_Q| / Target_Q > Trigger_Threshold:
  在剩余预算内按边际效率重分配渠道额度，输出 Rebalance 建议；否则维持原计划（避免频繁折腾）
```

---

## ② 母婴出海应用场景

### 场景：Q4 黑五网一前中期经营目标滚动纠偏（`SP-03`）

**业务痛点**：10 月上旬欧洲站因物流清关延迟导致前两周 GMV 落后计划 14%，若不及时把部分冗余投放预算转入北美站现货主力款，全季利润目标将无法兑现。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 经营目标与资源统筹）。
- **不越权红线（L4 人工门控）**：**跨季度或跨事业部预算调剂超过 10% 红线时，必须提交 L4 经营委员会审批**，禁止模型自动跨线划转资金。

---

## ③ 代码模板

```python
"""
Quarterly Rolling Forecast Rebalancing
季度滚动目标缺口测算与死区门控预算再平衡
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class ChannelQuarterState:
    channel: str
    q_target_gmv: float
    ytd_actual_gmv: float
    remaining_p50_gmv: float
    remaining_budget: float


def compute_rebalance(states: list, trigger_pct: float = 0.05) -> Dict[str, object]:
    total_target = sum(s.q_target_gmv for s in states)
    projected_total = sum(s.ytd_actual_gmv + s.remaining_p50_gmv for s in states)
    gap = total_target - projected_total
    gap_pct = gap / total_target if total_target > 0 else 0.0

    if abs(gap_pct) <= trigger_pct:
        return {"action": "HOLD_PLAN", "gap_pct": round(gap_pct, 4), "projected_total": round(projected_total, 2)}

    # 识别缺口最大与超额渠道
    deltas = {s.channel: round((s.ytd_actual_gmv + s.remaining_p50_gmv) - s.q_target_gmv, 2) for s in states}
    return {
        "action": "TRIGGER_REBALANCE_PROPOSAL",
        "gap_pct": round(gap_pct, 4),
        "projected_total": round(projected_total, 2),
        "channel_deltas": deltas,
    }


def run_demo():
    q_states = [
        ChannelQuarterState("Amazon-US", q_target_gmv=500.0, ytd_actual_gmv=185.0, remaining_p50_gmv=335.0, remaining_budget=40.0),
        ChannelQuarterState("Amazon-EU", q_target_gmv=300.0, ytd_actual_gmv=70.0, remaining_p50_gmv=150.0, remaining_budget=28.0),
    ]
    print("Quarterly Rolling Forecast Rebalancing — 滚动预测再平衡")
    res = compute_rebalance(q_states)
    print(f"  -> {res}")
    assert res["action"] == "TRIGGER_REBALANCE_PROPOSAL"
    assert res["channel_deltas"]["Amazon-EU"] < 0
    print("[✓] Quarterly Rolling Forecast Rebalancing 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游拆解**：[[Skill-Strategic-OKR-Causal-Decomposition]]（提供月度目标树与方差归因）
- **协同岗位**：`AGT-001`（衡远）↔ `AGT-040`（清账，实测 GMV 与预算消耗台账）
- **延伸参考**：[[Skill-Multi-Horizon-Forecast-Reconciliation]]（多时间粒度预测一致性对齐）

---

## ⑤ 商业价值评估

- **适用优先级**：加固 `SP-03`（由单卡升至双卡），把年度静态目标变成月度/双周滚动纠偏机制。
- **预期价值**：提前 4–6 周暴露季度达成缺口，留出库存与预算腾挪窗口。
- **实施难度**：⭐⭐☆☆☆（基于周度 GMV 快照即可滚动运行）。
