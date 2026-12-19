---
doc_type: skill-card
module: 21-合规决策
topic: 母婴食品接触材料与化学迁移筛查
title: Skill-Baby-Food-Contact-Material-Migration-Screening
domain: 21-合规决策
expert_seats: ["AGT-011"]
tags: [food-contact-material, fcm, ficks-diffusion, migration-limit, ppsu, silicone, agt-011]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 母婴食品接触材料与化学迁移筛查（Baby Food-Contact Material Migration Screening）

> **归属数字专家**：`AGT-011`（砺器 · 硬件结构与材料工程） | **画布定位**：新品主链 · BOM 与材料分析、欧盟 EU 10/2011 与 FDA 迁移安全裕度预筛

## ① 算法原理

婴幼儿奶瓶、吸奶器喇叭罩、辅食碗与安抚奶嘴长期经历高温蒸汽消毒（100°C）与油脂类母乳接触，极微量的单体残留、增塑剂或挥发性硅氧烷迁移都可能触碰欧盟 **EU 10/2011**、德国 **LFGB** 或美国 **FDA 21 CFR** 红线。

基于 **Fick 第二扩散定律** 保守上界近似与特定迁移限量（SML, Specific Migration Limit）预筛模型，本 Skill 在送第三方实验室（SGS/TÜV）实测前对候选树脂与硅胶牌号做工程级阻断筛查：
1. **保守扩散迁移通量估算**：
   $$M(t, T) = 2 C_{p,0} \rho_p \sqrt{\frac{D(T) \cdot t}{\pi}} \cdot \frac{A}{m_{\text{food}}}$$
   其中 $C_{p,0}$ 为聚合物初始残留物浓度，$D(T)$ 为高温加速条件下的表观扩散系数，$A / m_{\text{food}}$ 为婴幼儿小容量容器特有的高接触面积体积比。
2. **禁限物质一票否决（Zero-Tolerance Ban List）**：检出 BPA、BPS、邻苯二甲酸盐（Phthalates）或未列入正面清单助剂的牌号直接判 `REJECT_MATERIAL`。
3. **安全裕度门限**：预测迁移值必须满足 $M(t, T) \le 0.5 \times \text{SML}$（预留 2 倍批次波动裕度）。

## ② 母婴出海应用场景

1. **温奶器发热盘密封硅胶与 PPSU 瓶身选型**：在接触 40°C~100°C 母乳油脂模拟液条件下，校核铂金硫化液态硅胶挥发份与低聚物迁移裕度。
2. **辅食储存格供应商牌号替代审查**：当二供申请替换 PP 粒子牌号时，强制校验医疗/食品级 COA 参数与迁移估算安全系数，禁止工业级回料混入。
3. **送检前预筛降本**：提前筛除高风险色母粒与涂层方案，避免数万元实验室全项测试挂科重测。

## ③ 代码模板

```python
import math
from typing import Dict, List


def screen_food_contact_material(
    material_grade: str,
    banned_substances_detected: List[str],
    initial_conc_mg_kg: float,
    density_g_cm3: float,
    diffusivity_cm2_s: float,
    contact_time_s: float,
    area_to_food_kg_cm2: float,
    sml_mg_kg: float,
    safety_ratio_cap: float = 0.5,
) -> Dict[str, object]:
    """基于 Fick 扩散保守上界估算特定迁移量并校验禁限物质与 SML 安全裕度."""
    if banned_substances_detected:
        return {
            "material_grade": material_grade,
            "predicted_migration_mg_kg": None,
            "sml_ratio": None,
            "decision": "REJECT_BANNED_SUBSTANCE",
            "reasons": sorted(banned_substances_detected),
        }

    # 单位换算简化保守核验：将初始浓度与扩散长度耦合计算相对迁移量 mg/kg
    diffusion_len_cm = 2.0 * math.sqrt((diffusivity_cm2_s * contact_time_s) / math.pi)
    migrated_mg_kg = round(initial_conc_mg_kg * 1e-3 * density_g_cm3 * diffusion_len_cm * area_to_food_kg_cm2, 5)
    sml_ratio = round(migrated_mg_kg / max(sml_mg_kg, 1e-6), 4)

    passed = sml_ratio <= safety_ratio_cap
    return {
        "material_grade": material_grade,
        "predicted_migration_mg_kg": migrated_mg_kg,
        "sml_ratio": sml_ratio,
        "decision": "APPROVE_FOR_LAB_TEST" if passed else "HOLD_EXCEEDS_SAFETY_MARGIN",
        "reasons": [] if passed else ["MIGRATION_MARGIN_INSUFFICIENT"],
    }


if __name__ == "__main__":
    ok = screen_food_contact_material(
        "PPSU-MED-01", [], initial_conc_mg_kg=8.0, density_g_cm3=1.29,
        diffusivity_cm2_s=1e-11, contact_time_s=7200, area_to_food_kg_cm2=600.0, sml_mg_kg=0.05,
    )
    assert ok["decision"] == "APPROVE_FOR_LAB_TEST"

    banned = screen_food_contact_material(
        "PC-RECYCLE-99", ["BPA"], initial_conc_mg_kg=20.0, density_g_cm3=1.2,
        diffusivity_cm2_s=1e-9, contact_time_s=7200, area_to_food_kg_cm2=600.0, sml_mg_kg=0.05,
    )
    assert banned["decision"] == "REJECT_BANNED_SUBSTANCE"
    print(f"[✓] 母婴食品接触材料迁移筛查测试通过: ok_ratio={ok['sml_ratio']} banned={banned['reasons']}")
```

## ④ 技能关联

- **BOM 与可制造性**：[Skill-DFM-BOM-Material-Reliability-Analysis](../04-供应链/Skill-DFM-BOM-Material-Reliability-Analysis.md)
- **阶段安规门禁**：[Skill-EVT-DVT-PVT-Stage-Gate-Verification](../16-智能体工程/Skill-EVT-DVT-PVT-Stage-Gate-Verification.md)

## ⑤ 商业价值评估

- **守住母婴生命健康零容忍红线**：从树脂牌号源头阻断双酚类与塑化剂召回风险。
- **提高 SGS/TÜV 一次过检率**：避免因盲目选材导致认证周期延误 4~6 周。
