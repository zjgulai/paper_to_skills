---
title: New Product Launch Cannibalization Gate — 新品上市替代率评估与价格带隔离门禁
doc_type: knowledge
module: 06-增长模型
topic: new-product-launch-cannibalization-gate
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:concurrent-neural-cannibalization
roadmap_phase: phase4
expert_seats:
  - AGT-001
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: New Product Launch Cannibalization Gate — 新品上市替代率与价格带门禁

> **论文**：Concurrent Neural Networks & Choice-Based Assortment-Pricing under Cannibalization (arXiv)
> **来源**：`arxiv-search:concurrent-neural-cannibalization` | **桥梁**: 06-增长模型 ↔ 17-价格优化 ↔ 04-供应链 | **类型**: 新品上市门禁
> **核心价值**：在推出升级款母婴新品（如二代电动吸奶器、新款恒温调奶器）前，基于价格带重叠度与功能相似度估算对在售主力老品的替代率（Cannibalization Ratio），要求“净增量毛利 > 老品库存滞销折损”，否则强制调整价格带梯度或错峰上市，补厚 `SP-02` 并支撑 `AGT-001`（衡远）。

---

## ① 算法原理

### 核心思想

若二代新品仅微调外观且定价与一代主力款几乎重合，买家会直接放弃一代、导致仓库里的一代备货瞬间变成滞销死库存：

```
净上市增量 Net_Launch_Value =
  New_Sales * Margin_New
  - (New_Sales * Cannibalization_Rate) * Margin_Legacy
  - Legacy_Inventory_Markdown_Cost

若 Price_Gap_Pct < Min_Separation (如 <15%) 且 Feature_Overlap > 0.80:
  → 触发 PRICE_BAND_COLLISION_WARNING，建议拉大价差或先清一代库存
```

---

## ② 母婴出海应用场景

### 场景：二代智能恒温水壶上市定价与一代库存消化门禁（`SP-02`）

**业务痛点**：一代水壶在 FBA 还有 3,500 台库存，产品部急着把二代新品以 \$49.99（仅比一代贵 \$3）上线，结果一周内一代日销腰斩，被迫大促打骨折清仓。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 品牌与产品线组合设计），协同 `AGT-018`（老品库存水位）。
- **不越权红线（L4 人工门控）**：**新品上市定价与老品清仓退市联动方案必须由经营例会拍板批准**。

---

## ③ 代码模板

```python
"""
New Product Launch Cannibalization Gate
基于价格带重叠度与老品库存折损的新品上市净增量门禁
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class LaunchProposal:
    new_price: float
    legacy_price: float
    est_new_units: int
    new_unit_margin: float
    legacy_unit_margin: float
    legacy_markdown_risk_usd: float


def check_launch_gate(p: LaunchProposal) -> Dict[str, object]:
    price_gap_pct = (p.new_price - p.legacy_price) / p.legacy_price if p.legacy_price > 0 else 0.0
    # 价差越窄，替代率越高
    cannibal_rate = 0.75 if price_gap_pct < 0.12 else (0.45 if price_gap_pct < 0.25 else 0.20)
    new_gross = p.est_new_units * p.new_unit_margin
    cannibal_loss = p.est_new_units * cannibal_rate * p.legacy_unit_margin
    net_gain = new_gross - cannibal_loss - p.legacy_markdown_risk_usd
    return {
        "price_gap_pct": round(price_gap_pct, 3),
        "est_cannibal_rate": cannibal_rate,
        "net_incremental_profit_usd": round(net_gain, 2),
        "gate": "PASS_DIFFERENTIATED" if (net_gain > 0 and price_gap_pct >= 0.15) else "HOLD_WIDEN_PRICE_BAND_OR_CLEAR_LEGACY",
    }


def run_demo():
    bad = LaunchProposal(new_price=49.9, legacy_price=46.9, est_new_units=2000, new_unit_margin=18.0, legacy_unit_margin=17.0, legacy_markdown_risk_usd=14000.0)
    good = LaunchProposal(new_price=59.9, legacy_price=46.9, est_new_units=1800, new_unit_margin=24.0, legacy_unit_margin=17.0, legacy_markdown_risk_usd=2000.0)
    print("New Product Launch Cannibalization Gate — 新品上市替代门禁")
    r_bad = check_launch_gate(bad)
    r_good = check_launch_gate(good)
    print(f"  -> {r_bad}")
    print(f"  -> {r_good}")
    assert r_bad["gate"] == "HOLD_WIDEN_PRICE_BAND_OR_CLEAR_LEGACY"
    assert r_good["gate"] == "PASS_DIFFERENTIATED"
    print("[✓] New Product Launch Cannibalization Gate 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游组合**：[[Skill-Cannibalization-Aware-SKU-Line-Pruning]]（在售 SKU 组合瘦身）
- **协同岗位**：`AGT-001`（衡远）↔ `AGT-018`（供应链库存水位）↔ `AGT-024/025`（渠道定价）
- **延伸参考**：[[Skill-Capital-Allocation-Payback-Stress-Test]]（新品立项压测）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `SP-02` 提升至 4 卡，形成“上市前防自相残杀 + 上市后冗余精简”双门禁。
- **预期价值**：防止新品与老品价格带贴身肉搏造成老品库存减值损失。
- **实施难度**：⭐⭐☆☆☆（输入新品/老品定价、毛利与在库量即可测算）。
