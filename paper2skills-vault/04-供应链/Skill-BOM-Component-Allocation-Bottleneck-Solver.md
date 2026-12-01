---
title: BOM Component Allocation Bottleneck Solver — 共用物料瓶颈产能分配优化
doc_type: knowledge
module: 04-供应链
topic: bom-component-allocation-bottleneck-solver
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2601.03157
roadmap_phase: phase4
---

# Skill Card: BOM Component Allocation Bottleneck Solver — 共用物料瓶颈分配优化

> **论文**：Contract2Plan: Verified Contract-Grounded Retrieval-Augmented Optimization for BOM-Aware Procurement and Multi-Echelon Inventory Planning (2026)
> **arXiv**：2601.03157 | **桥梁**: 04-供应链 ↔ 23-运营财务 ↔ 06-增长模型 | **类型**: BOM 约束优化
> **核心价值**：当多个母婴 SKU 共用同一紧缺核心物料（如进口食品级 PPSU 颗粒、特定芯片温控模块或同款礼盒内衬）时，按“单位瓶颈物料贡献毛利 + 断货惩罚权重”求解最优生产排产分配方案，补厚 `SA-06` 并支撑 `AGT-018`（质守）。

---

## ① 算法原理

### 核心思想

当共用原料库存 $B$ 低于所有成品排产需求总和 $\sum_i u_i D_i$ 时，按“先到先得”或“均分”都会造成巨大毛利损失；线性规划/贪心按**单位瓶颈消耗毛利（Margin per Bottleneck Unit）**排序分配才是最优解：

```
对每个成品 SKU i:
  单位瓶颈原料贡献 = (Unit_Margin_i + Stockout_Penalty_i) / Bom_Usage_i
按该比值降序分配紧缺物料 B，确保每一克紧缺 PPSU 原料都流向边际贡献最高的成品
```

---

## ② 母婴出海应用场景

### 场景：进口 PPSU 原料断档期多规格奶瓶排产分配（`SA-06`）

**业务痛点**：日本进口 PPSU 粒子受船期影响本月仅到货 800kg，而 150ml 礼盒装、240ml 主力双支装与 B2B 定制款合计需要 1,250kg。必须科学决定优先保哪条产线。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-018`（质守 · 产能物料与生产执行协同），协同 `AGT-015`（采购）。
- **不越权红线（物料隔离与安全门控）**：**严禁为赶产而挪用已锁定的安全认证样品料或未经来料质检放行的替代料**。

---

## ③ 代码模板

```python
"""
BOM Component Allocation Bottleneck Solver
基于单位瓶颈物料边际贡献的多 SKU 最优产能分配
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class SkuDemand:
    sku_id: str
    max_demand_units: int
    bom_kg_per_unit: float
    unit_margin_usd: float


def allocate_bottleneck_material(skus: List[SkuDemand], available_kg: float) -> Dict[str, object]:
    ranked = sorted(skus, key=lambda s: s.unit_margin_usd / s.bom_kg_per_unit, reverse=True)
    left_kg = available_kg
    plan = []
    total_margin = 0.0
    for s in ranked:
        can_make = min(s.max_demand_units, int(left_kg // s.bom_kg_per_unit))
        used_kg = can_make * s.bom_kg_per_unit
        left_kg -= used_kg
        total_margin += can_make * s.unit_margin_usd
        plan.append({"sku_id": s.sku_id, "allocated_units": can_make, "used_kg": round(used_kg, 2)})
    return {"plan": plan, "total_margin_usd": round(total_margin, 2), "unused_kg": round(left_kg, 2)}


def run_demo():
    skus = [
        SkuDemand("BOTTLE-240-DUO", max_demand_units=3000, bom_kg_per_unit=0.22, unit_margin_usd=11.0),
        SkuDemand("BOTTLE-150-GIFT", max_demand_units=2000, bom_kg_per_unit=0.18, unit_margin_usd=12.6),
        SkuDemand("BOTTLE-OEM-LOW", max_demand_units=2500, bom_kg_per_unit=0.20, unit_margin_usd=4.5),
    ]
    print("BOM Component Allocation Bottleneck Solver — 瓶颈物料分配")
    res = allocate_bottleneck_material(skus, available_kg=800.0)
    print(f"  -> {res}")
    # 150-GIFT 单位原料贡献最高 (70$/kg) 应满额分配 2000 个
    assert res["plan"][0]["sku_id"] == "BOTTLE-150-GIFT" and res["plan"][0]["allocated_units"] == 2000
    print("[✓] BOM Component Allocation Bottleneck Solver 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游预警**：[[Skill-Supplier-OTIF-Leadtime-Drift-Predictor]]（原料延误时触发瓶颈求解）
- **协同岗位**：`AGT-018`（质守）↔ `AGT-015`（采购）↔ `AGT-001`（衡远，利润保底）
- **延伸参考**：[[Skill-Capacity-Constraint-Production-Schedule-KPI]]（产线工时排程约束）

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `SA-06`（产能物料协同），使缺料下的排产决策直接对齐总毛利最大化。
- **预期价值**：避免低毛利 OEM 单抢占紧缺原料导致主力高毛利款断货。
- **实施难度**：⭐⭐☆☆☆（基于 BOM 单耗与 SKU 毛利表即可运行）。
