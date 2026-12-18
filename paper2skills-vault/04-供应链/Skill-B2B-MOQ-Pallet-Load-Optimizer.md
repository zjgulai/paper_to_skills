---
title: B2B MOQ & Pallet Load Optimizer — B2B 整托整柜起订量与混装毛利优化
doc_type: knowledge
module: 04-供应链
topic: b2b-moq-pallet-load-optimizer
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:MILP-palletization-MOQ
roadmap_phase: phase4
expert_seats:
  - AGT-025
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: B2B MOQ & Pallet Load Optimizer — B2B 整托拼柜毛利优化

> **论文**：Integrated Lot-Sizing, Palletization & Container Loading Optimization (arXiv)
> **来源**：`arxiv-search:MILP-palletization-MOQ` | **桥梁**: 04-供应链 ↔ 17-价格优化 ↔ 18-物流履约 | **类型**: 装载与 MOQ 联合优化
> **核心价值**：在 B2B 批发报价中将单箱体积、托盘堆叠上限、海运整柜（20ft/40HQ）装载率与单品毛利联合优化，推荐“凑满整托/整柜的混装加单组合”以摊薄海运单件头程运费，补厚 `CO-08` 并支撑 `AGT-025`（联商）。

---

## ① 算法原理

### 核心思想

B2B 客户若只订半柜或散托，单位货值的海运与目的港拆箱费极高；而按固定 MOQ 硬性凑单又可能塞进低毛利占体积的货：

```
联合装载利润最大化:
  max_x  Σ_i x_i * Unit_Gross_Margin_i - Container_Fixed_Cost(x)
  s.t.   Σ_i x_i * Carton_CBM_i <= Container_Capacity_CBM
         Σ_i x_i * Carton_Weight_i <= Container_Max_Weight
         x_i >= MOQ_i (若激活 SKU i)
识别当前订单的剩余空间 (Slack_CBM)，优先推荐“单位体积毛利最高”的紧凑型母婴耗材填缝拼柜
```

---

## ② 母婴出海应用场景

### 场景：海外经销商 40HQ 混装拼柜凑单方案生成（`CO-08`）

**业务痛点**：经销商下了 18 CBM 婴儿推车（占体积但单立方毛利中等），距离 20ft 小柜（28 CBM）或 40HQ 还差 9 CBM。商务若引导其凑单高密度湿巾或奶瓶配件，可把整柜分摊运费压低 22%。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-025`（联商 · B2B 批发拓展），协同 `AGT-020`（物流履约）。
- **不越权红线（装载安全门控）**：**拼柜混装方案严禁违反危险品、带锂电池产品或易碎品的物理隔离与承重堆叠规范**。

---

## ③ 代码模板

```python
"""
B2B MOQ & Pallet Load Optimizer
利用集装箱剩余体积优先推荐单位 CBM 毛利最高的补货拼柜 SKU
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class WholesaleCarton:
    sku: str
    cbm_per_carton: float
    margin_per_carton_usd: float
    max_add_cartons: int


def fill_container_slack(
    items: List[WholesaleCarton],
    remaining_cbm: float,
) -> Dict[str, object]:
    ranked = sorted(items, key=lambda x: x.margin_per_carton_usd / x.cbm_per_carton, reverse=True)
    left_cbm = remaining_cbm
    added = []
    extra_margin = 0.0
    for it in ranked:
        qty = min(it.max_add_cartons, int(left_cbm // it.cbm_per_carton))
        if qty > 0:
            used = qty * it.cbm_per_carton
            left_cbm -= used
            extra_margin += qty * it.margin_per_carton_usd
            added.append({"sku": it.sku, "add_cartons": qty, "used_cbm": round(used, 2)})
    return {
        "recommended_fill": added,
        "extra_margin_usd": round(extra_margin, 2),
        "unused_cbm": round(left_cbm, 2),
    }


def run_demo():
    cands = [
        WholesaleCarton("NIPPLE_PACK_48", cbm_per_carton=0.04, margin_per_carton_usd=42.0, max_add_cartons=80),
        WholesaleCarton("BOTTLE_240_24", cbm_per_carton=0.08, margin_per_carton_usd=56.0, max_add_cartons=60),
        WholesaleCarton("BATH_TUB_LARGE", cbm_per_carton=0.25, margin_per_carton_usd=30.0, max_add_cartons=40),
    ]
    print("B2B MOQ & Pallet Load Optimizer — 拼柜填缝优化")
    res = fill_container_slack(cands, remaining_cbm=7.5)
    print(f"  -> {res}")
    assert res["recommended_fill"][0]["sku"] == "NIPPLE_PACK_48"
    assert res["extra_margin_usd"] > 5000.0
    print("[✓] B2B MOQ & Pallet Load Optimizer 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游报价**：[[Skill-B2B-Tiered-Contract-Quote-Optimization]]（确定基础阶梯单价）
- **协同岗位**：`AGT-025`（联商）↔ `AGT-020`（物流拼箱）↔ `AGT-018`（工厂出货包装）
- **延伸参考**：[[Skill-3D-Bin-Packing-Optimization]]（三维装箱空间布局）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `CO-08` 提升至 4 卡，把集装箱空舱浪费转化为 B2B 高密度耗材增量。
- **预期价值**：提升单柜毛利并降低客户单位分摊海运费，形成双赢议价抓手。
- **实施难度**：⭐⭐☆☆☆（基于外箱尺寸与单箱毛利表即可计算）。
