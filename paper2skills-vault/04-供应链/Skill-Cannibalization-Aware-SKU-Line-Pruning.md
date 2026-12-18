---
title: Cannibalization-Aware SKU Line Pruning — 产品线防自相残杀精简优化
doc_type: knowledge
module: 04-供应链
topic: cannibalization-aware-sku-line-pruning
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2511.11646
roadmap_phase: phase4
expert_seats:
  - AGT-001
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Cannibalization-Aware SKU Line Pruning — 产品线防自相残杀精简

> **论文**：What-If Decision Support for Product Line Extension Using Conditional Deep Generative Models (2025)
> **arXiv**：2511.11646 | **桥梁**: 04-供应链 ↔ 17-价格优化 ↔ 23-运营财务 | **类型**: 产品线组合优化
> **核心价值**：量化同一产品线内近似 SKU 之间的需求转移率（Cannibalization Rate），在下架长尾冗余款时估算向保留主力款的需求回流（Recapture），避免“假高毛利尾部 SKU 占用仓储与备货资金却只分流主力款销量”，加固 `SP-02` 并支撑 `AGT-001`（衡远）。

---

## ① 算法原理

### 核心思想

盲目扩充颜色/容量 SKU 会摊薄单款备货深度、拉高 FBA 长库龄费；而直接按单品销量砍尾部款又担心流失整类买家。**防自相残杀精简（Cannibalization-Aware Pruning）**通过替代矩阵估算下架某 SKU 后的净毛利变化：

```
对候选下架 SKU j:
  1. 需求流失与转移: 原销量 D_j 中，比例 r_{j→i} 转移至同线保留主力款 i，(1 - Σ r_{j→i}) 真正流失
  2. 净毛利增量 ΔProfit(prune j) =
       Σ_i (D_j * r_{j→i} * Margin_i) - D_j * Margin_j + Saved_Holding_MOQ_Cost_j
  若 ΔProfit(prune j) > 0 → 建议精简合并该 SKU
```

---

## ② 母婴出海应用场景

### 场景：PPSU 奶瓶多容量/多配色 SKU 组合瘦身决策（`SP-02`）

**业务痛点**：奶瓶线衍生出 12 个配色×容量组合，后 4 个长尾配色月销不足 40 件却占用相同包装模具与海外仓安全库存。通过替代转移矩阵测算，下架后 72% 需求会回流至主色款，净毛利反而提升。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 经营目标与资源统筹），协同 `AGT-018`（供应链库存）。
- **不越权红线（L4 人工门控）**：**停产或下架品牌核心引流 SKU、或涉及海外线下渠道已签约供货清单的款号，必须由 `MGT` 与品牌负责人最终拍板**。

---

## ③ 代码模板

```python
"""
Cannibalization-Aware SKU Line Pruning
基于需求转移回流矩阵的 SKU 组合精简净收益测算
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class SkuLineItem:
    sku_id: str
    monthly_units: int
    unit_margin_usd: float
    monthly_holding_cost_usd: float
    is_hero_traffic: bool = False


def evaluate_prune_delta(
    candidate: SkuLineItem,
    hero: SkuLineItem,
    recapture_rate: float,
) -> Dict[str, object]:
    if candidate.is_hero_traffic:
        return {"sku_id": candidate.sku_id, "decision": "KEEP_HERO_PROTECTED", "net_delta_usd": 0.0}
    lost_margin = candidate.monthly_units * candidate.unit_margin_usd
    recaptured_margin = candidate.monthly_units * recapture_rate * hero.unit_margin_usd
    net_delta = recaptured_margin - lost_margin + candidate.monthly_holding_cost_usd
    return {
        "sku_id": candidate.sku_id,
        "decision": "PRUNE_RECOMMENDED" if net_delta > 0 else "KEEP_INCREMENTAL",
        "net_delta_usd": round(net_delta, 2),
    }


def run_demo():
    hero = SkuLineItem("BOTTLE-CLASSIC-240", monthly_units=1200, unit_margin_usd=8.5, monthly_holding_cost_usd=180.0, is_hero_traffic=True)
    tail_a = SkuLineItem("BOTTLE-PURPLE-240", monthly_units=40, unit_margin_usd=7.5, monthly_holding_cost_usd=140.0)
    tail_b = SkuLineItem("BOTTLE-NEON-150", monthly_units=60, unit_margin_usd=9.0, monthly_holding_cost_usd=60.0)

    print("Cannibalization-Aware SKU Line Pruning — 组合精简测算")
    r_a = evaluate_prune_delta(tail_a, hero, recapture_rate=0.72)
    r_b = evaluate_prune_delta(tail_b, hero, recapture_rate=0.25)
    print(f"  -> {r_a}")
    print(f"  -> {r_b}")
    assert r_a["decision"] == "PRUNE_RECOMMENDED" and r_a["net_delta_usd"] > 0
    assert r_b["decision"] == "KEEP_INCREMENTAL"
    print("[✓] Cannibalization-Aware SKU Line Pruning 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游组合**：[[Skill-Portfolio-Channel-Resource-Allocation]]（品牌与产品线资源上限）
- **协同岗位**：`AGT-001`（衡远）↔ `AGT-018`（供应链库存）
- **延伸参考**：[[Skill-Product-Opportunity-Scoring]]（新品导入评分）

---

## ⑤ 商业价值评估

- **适用优先级**：加固 `SP-02`（由单卡升至双卡），解决多 SKU 冗余稀释毛利问题。
- **预期价值**：释放长尾滞销库存占用的现金流与仓储费，集中备货深度到高周转主力款。
- **实施难度**：⭐⭐☆☆☆（基于同品类历史断货期销量迁移即可标定回流率）。
