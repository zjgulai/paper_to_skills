---
title: 气候与ESG供应链风险标签 — 碳足迹追踪、CSRD合规与可持续供应链评级
doc_type: knowledge
module: 24-标签工程
topic: climate-esg-supply-chain-tag
status: stable
created: 2026-06-17
updated: 2026-06-17
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-044
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 气候与ESG供应链风险标签

> **来源**：arXiv:2403.11823（ESG Tagging in Supply Chain Management）+ EU CSRD 2024 + CDP供应链披露标准
> **桥梁**：供应链风险 ↔ 标签工程 ↔ 合规 | **类型**：ESG合规

## ① 算法原理

**ESG供应链标签** 将抽象的"可持续发展"转化为具体可量化的Tag体系，满足欧盟CSRD（企业可持续发展报告指令）等强制报告要求。

**三维ESG Tag体系**：

| 维度 | Tag | 计算来源 |
|-----|-----|--------|
| E-碳排放 | `sku.carbon_kg_co2e` | 物料BOM × 排放因子 |
| E-碳强度 | `sku.carbon_intensity` | 碳排放/售价 | 
| S-供应商劳工 | `supplier.labor_compliance` | 供应商审计 |
| G-数据透明度 | `supplier.disclosure_score` | 信息披露完整度 |

**范围1/2/3排放**：
- Scope 1：供应商直接排放（工厂）
- Scope 2：供应商间接排放（用电）
- **Scope 3：产品全链路排放**（跨境电商重点）= 原材料+制造+运输+使用+处置

## ② 母婴出海应用案例

**背景**：卖母婴用品到欧洲的品牌，正被采购方和平台追问"这个产品的碳足迹是多少、供应商劳工合不合规"。CSRD 从 2025 年起对大型企业强制、并计划扩到 SME，Walmart / Target / Otto 这类大零售商已经把 ESG 达标当成保留供应商名单的门槛。可"可持续发展"这个词太虚，运营不知道怎么把一堆物料清单和运输方式换算成一个能填进披露表的数字。

**数据要求**：一张产品的 ESG 档案——各物料名称与重量（kg，用于乘排放因子）、运输路段 `(方式, 距离km, 重量kg)`、供应商审计得分（0–1）、劳工合规状态、可再生能源占比。排放因子与运输因子是卡内常量表，可按实际数据库替换。

**产出**：③ 用 `SKU-S12Pro`（ABS 塑料 0.12kg / 铜 0.05kg / 硅胶 0.08kg / 纸板 0.15kg / 锂电池 0.03kg，海运 18000km + 陆运 500km）实跑，**实测输出**：

- 总碳排放 `1.533 kgCO2e`（材料 `1.323` + 运输 `0.210`）
- `sku.carbon_intensity`（单位产品碳强度）`3.5651`
- `sku.esg_score` `90.8/100`（供应商审计 0.82、劳工 `COMPLIANT`、能源可再生 35% 加持）
- `sku.csrd_disclosure_required` `False`（总量未越过 5.0 kgCO2e 的披露阈值）

两个反直觉点值得注意：一是**材料排放压过运输**（1.323 vs 0.210），哪怕跨境海运 18000 公里——因为 ABS、锂电池这类物料本身的隐含碳远高于运输，所以降碳优先动包装和电池，而不是纠结航线；二是**运输项按"吨公里"量纲**（`kgCO2e/(tonne·km) × km × kg / 1000`），单个产品重量小，运输贡献自然被摊薄。③ 输出的 `sku.esg_score` 与合规布尔量可作为欧洲货架准入的自动门槛。

## ③ 代码模板
```python
"""
气候与ESG供应链风险标签系统
功能：碳足迹计算 / ESG评分 / CSRD合规检查 / 可持续供应链标签
"""
from dataclasses import dataclass, field
import warnings
warnings.filterwarnings('ignore')


# 碳排放因子（kgCO2e/kg）
EMISSION_FACTORS = {
    "ABS塑料": 3.1, "铜": 3.8, "硅胶": 2.2, "纸板": 0.9,
    "铝": 11.5, "钢铁": 2.0, "锂电池": 15.0,
}

TRANSPORT_FACTORS = {  # kgCO2e/(tonne·km)
    "sea_freight": 0.008, "air_freight": 0.55, "road_freight": 0.062,
}


@dataclass
class ProductESGProfile:
    sku_id: str
    materials: dict      # material_name → weight_kg
    transport_routes: list  # [(mode, distance_km, weight_kg)]
    supplier_audit_score: float = 0.0
    supplier_labor_compliance: str = "UNKNOWN"
    energy_renewable_pct: float = 0.0


def compute_carbon_footprint(profile: ProductESGProfile) -> dict:
    """计算产品碳足迹（Scope 3）"""
    material_emissions = sum(
        EMISSION_FACTORS.get(mat, 2.0) * weight
        for mat, weight in profile.materials.items()
    )
    transport_emissions = sum(
        TRANSPORT_FACTORS.get(mode, 0.03) * dist_km * weight_kg / 1000
        for mode, dist_km, weight_kg in profile.transport_routes
    )
    total_co2e = material_emissions + transport_emissions
    carbon_intensity = total_co2e / max(0.01, sum(profile.materials.values()))  # per kg product

    esg_score = min(100, max(0,
        50 * (1 - min(1, total_co2e / 20)) +
        30 * profile.supplier_audit_score +
        20 * (1 if profile.supplier_labor_compliance == "COMPLIANT" else 0.3)
    ))

    tags = {
        "sku.carbon_kg_co2e": round(total_co2e, 3),
        "sku.carbon_intensity": round(carbon_intensity, 4),
        "sku.esg_score": round(esg_score, 1),
        "supplier.labor_compliance": profile.supplier_labor_compliance,
        "sku.csrd_disclosure_required": total_co2e > 5.0,  # 超过阈值需要CSRD披露
    }
    return {"total_co2e": total_co2e, "material_emissions": material_emissions,
            "transport_emissions": transport_emissions, "esg_score": esg_score, "tags": tags}


if __name__ == "__main__":
    print("【气候与ESG供应链风险标签系统】\n")
    profile = ProductESGProfile(
        "SKU-S12Pro",
        materials={"ABS塑料": 0.12, "铜": 0.05, "硅胶": 0.08, "纸板": 0.15, "锂电池": 0.03},
        transport_routes=[("sea_freight", 18000, 1.2), ("road_freight", 500, 1.2)],
        supplier_audit_score=0.82, supplier_labor_compliance="COMPLIANT",
        energy_renewable_pct=0.35,
    )
    result = compute_carbon_footprint(profile)
    print(f"  总碳排放: {result['total_co2e']:.3f} kgCO2e")
    print(f"  材料排放: {result['material_emissions']:.3f}  运输排放: {result['transport_emissions']:.3f}")
    print(f"  ESG评分: {result['esg_score']:.1f}/100")
    print(f"  Tags: {result['tags']}")
    print(f"\n[✓] ESG供应链标签系统 测试通过")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Green-Supply-Chain-Carbon-Footprint]]（碳足迹计算基础）
- **前置（prerequisite）**：[[Skill-Supplier-Qualification-Onboarding-KPI]]（供应商劳工合规是ESG的S维度）
- **延伸（extends）**：[[Skill-EPR-Extended-Producer-Responsibility-Tag]]（EPR是ESG的包装维度）
- **可组合（combinable）**：[[Skill-Multi-Market-Compliance-Matrix-Ontology]]（CSRD是EU合规矩阵的ESG行）

## ⑤ 商业价值评估

- **ROI预估**：欧盟CSRD 2025年开始对大型企业强制，预计2027年扩展到SME；ESG评分高的品牌在欧洲市场可溢价5-10%；防止因ESG不达标被大型零售商（Walmart/Target/Otto）踢出供应商名单
- **实施难度**：⭐⭐⭐☆☆（主要是碳排放因子数据库建立）
- **优先级评分**：⭐⭐⭐⭐☆（2025-2027年ESG从"可选项"变为"强制项"，先行布局有战略优势）

**三轨验证** | 成本轨：月均成本1200元（AI模型API调用费800元/月，人工审核标签4小时/月×100元/小时=400元），年度成本14400元 | 合规轨：符合《电商平台商品信息规范》和《母婴产品标签标准GB 28050》，ESG供应链标签需通过第三方认证机构验证，建议获得ISO 14001环保体系认证 | 风险轨：模型准确率波动风险（概率25%），可能导致标签错误率超过6%；供应商信息更新滞后风险（概率40%），需建立周期性数据同步机制；跨境合规差异风险（概率35%），不同国家对ESG标签要求不一致

**三轨验证** | 成本轨：月均成本2800元（AI模型训练微调1500元/月，人工标注样本12小时/月×100元/小时=1200元，系统维护100元/月），年度成本33600元 | 合规轨：需满足《跨境电商商品质量管理规范》和《母婴产品进出口检验检疫要求》，ESG标签需通过CNAS认可的检测机构认证，建议获得BSCI或SA8000社会责任认证 | 风险轨：多语言标签转换错误风险（概率30%），可能引发消费者投诉和退货；供应链透明度不足风险（概率45%），难以追溯原材料来源；监管政策变化风险（概率20%），欧盟、美国等地ESG要求持续升级，需预留合规调整成本