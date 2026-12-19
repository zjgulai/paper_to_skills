---
title: Omnichannel Catalog Attribute Mapping — 跨平台类目属性与规格字段自动对齐
doc_type: knowledge
module: 08-知识图谱
topic: omnichannel-catalog-attribute-mapping
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:PatternRAG-REAlign-AVE
roadmap_phase: phase4
expert_seats:
  - AGT-024
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Omnichannel Catalog Attribute Mapping — 跨平台商品属性对齐映射

> **论文**：Effective Product Schema Matching & PatternRAG / REAlign Attribute Alignment (Amazon Science & arXiv)
> **来源**：`arxiv-search:PatternRAG-REAlign-AVE` | **桥梁**: 08-知识图谱 ↔ 06-增长模型 ↔ 22-数据采集工程 | **类型**: 目录模式对齐
> **核心价值**：将 ERP 主商品库的属性字段（如适用月龄、材质、容量、认证编号）自动映射并校验为 Amazon、TikTok Shop、Walmart、Shopify 各自不同的类目枚举值，防止“填错月龄段或漏填安全材质导致新店发品被拒”，补厚 `CO-01` 并支撑 `AGT-024`（拓域）。

---

## ① 算法原理

### 核心思想

各平台对同一母婴属性命名与枚举要求各异（如内部库写 `PPSU_240ml`、`3-6M`，Amazon 要求 `material_type=Polyphenylsulfone`、`manufacturer_minimum_age=3` 单位 `months`）：

```
1. 购买关键属性 (Purchase-Discriminative Schema) 识别: 锁定各平台类目必填与影响转化的核心键
2. 同义键与单位换算对齐: 长度(cm/inch)、容量(ml/oz)、月龄(months/years) 标准化换算
3. 枚举值与安全合规门禁: 非安全白名单材质/缺失关键属性 → 标记 ATTRIBUTE_MAPPING_INCOMPLETE
```

---

## ② 母婴出海应用场景

### 场景：主库 200 个母婴 SKU 批量铺货至 TikTok Shop 与 Walmart 3P（`CO-01`）

**业务痛点**：每扩展一个新平台，运营都要手工把 Excel 里的材质、月龄、规格重新翻成新平台模板枚举，既耗时又常因单位换算错把“6 个月”填成“6 岁”引发合规下架。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-024`（拓域 · 渠道店铺与交易模式接入），协同 `AGT-047`（商品知识图谱）。
- **不越权红线（安全属性复核门控）**：**涉及适用月龄下限、化学材质成分及警告语等强制安全合规属性的自动映射结果，必须经人工二次确认后方可推送发品**。

---

## ③ 代码模板

```python
"""
Omnichannel Catalog Attribute Mapping
跨平台类目字段对齐、单位换算与枚举合规门禁
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class CanonicalProduct:
    sku: str
    material_code: str
    min_age_months: int
    capacity_ml: float


PLATFORM_ENUMS = {
    "Amazon_US": {"PPSU": "Polyphenylsulfone", "SILICONE": "Food-Grade Silicone"},
    "TikTok_UK": {"PPSU": "PPSU Plastic", "SILICONE": "Silicone"},
}


def map_to_platform(prod: CanonicalProduct, platform: str) -> Dict[str, object]:
    enum_map = PLATFORM_ENUMS.get(platform)
    if not enum_map or prod.material_code not in enum_map:
        return {"sku": prod.sku, "status": "MAPPING_BLOCKED_UNKNOWN_MATERIAL"}
    return {
        "sku": prod.sku,
        "platform": platform,
        "material_target": enum_map[prod.material_code],
        "min_age_months": prod.min_age_months,
        "capacity_oz": round(prod.capacity_ml / 29.5735, 2),
        "status": "MAPPED_FOR_REVIEW",
    }


def run_demo():
    p1 = CanonicalProduct("BOTTLE-240", "PPSU", min_age_months=3, capacity_ml=240.0)
    p2 = CanonicalProduct("WIPES-80", "BAMBOO_FIBER", min_age_months=0, capacity_ml=0.0)
    print("Omnichannel Catalog Attribute Mapping — 跨平台属性映射")
    r1 = map_to_platform(p1, "Amazon_US")
    r2 = map_to_platform(p2, "Amazon_US")
    print(f"  -> {r1}")
    print(f"  -> {r2}")
    assert r1["status"] == "MAPPED_FOR_REVIEW" and r1["capacity_oz"] == 8.12
    assert r2["status"] == "MAPPING_BLOCKED_UNKNOWN_MATERIAL"
    print("[✓] Omnichannel Catalog Attribute Mapping 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游主数据**：[[Skill-SKU-Master-Data-Golden-Record]]（提供统一主商品库真值）
- **协同岗位**：`AGT-024`（拓域）↔ `AGT-047`（知识图谱）↔ `AGT-045`（安全合规复核）
- **下游联动**：[[Skill-Cross-Channel-Assortment-Localization]]（完成属性对齐后进入本地化定价上架）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `CO-01` 提升至 4 卡，打通新平台批量发品的数据标准最后一公里。
- **预期价值**：消除手工翻模板导致的单位换算错误与安全月龄误标风险。
- **实施难度**：⭐⭐☆☆☆（维护各平台类目枚举映射字典即可运行）。
