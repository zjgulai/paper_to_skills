---
doc_type: skill-card
module: 20-AI视频生成
topic: 结构化视觉简报与场景卖点规范
title: Skill-Visual-Creative-Brief-Scene-Specification
domain: 20-AI视频生成
expert_seats: ["AGT-031"]
tags: [visual-brief, scene-specification, structured-caption, t2i, advertising, c-053, agt-031]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 结构化视觉简报与场景卖点规范生成（Structured Visual Brief & Scene Spec）

> **归属数字专家**：`AGT-031`（绘影 · 视觉视频与素材生产） | **画布定位**：`C-053` 共用制作支持 · 视觉简报、结构化场景图谱与卖点视觉转译

## ① 算法原理

运营或品牌向设计/AI 生图团队提需求时，如果只给一句模糊口令（如“做一张温馨的温奶器主图”），会导致生成的电商主图与 A+ 海报偏离真实产品比例、缺失核心信任背书且反复返工。参考结构化广告视觉简报框架（**Brief2Design / FIBO Structured Captions / LLM Blueprint**），本 Skill 将抽象营销意图编译为机器与设计师双可读的 **槽位化场景规范卡（Slot-Based Scene Specification）**：

1. **六槽位强制完备性契约**：主体产品与精确比例锚点（Scale Reference）、目标育儿场景与光线氛围、核心痛点对比视觉符号、合规安全姿态约束、版式留白安全区（Safe Zone for Typography）、品牌色温标准。
2. **卖点—视觉证据一一映射（Claim-to-Visual Grounding）**：确保每一条核心卖点（如“42dB 图书馆级静音”）都对应具体的画面可感知视觉元素（如熟睡婴儿背景+分贝微距UI），拒绝空洞堆砌形容词。

## ② 母婴出海应用场景

1. **Amazon 7 张套图（主图+6 张辅图）标准化视觉简报**：一键输出白底主图占屏比、使用痛点对比图、食品接触材质爆炸图、尺寸外出便携参照图的结构化规范。
2. **AI 文生图背景合成防比例失真控制**：锁定母婴产品物理毫米尺寸与成人手部/桌面参照物比例，防止 AI 把便携温奶器画成热水壶大小误导买家产生退货。
3. **跨渠道多尺寸安全留白预设**：一次简报同时锁定 Amazon 1:1、Meta 4:5 与 TikTok 9:16 字幕遮挡安全区。

## ③ 代码模板

```python
from typing import Dict, List


def compile_and_validate_visual_brief(
    sku_id: str,
    slots: Dict[str, object],
    claims_to_visuals: Dict[str, str],
) -> Dict[str, object]:
    """校验结构化视觉简报的必填槽位、物理尺寸比例锚点与卖点视觉映射完备性."""
    required_slots = [
        "hero_scale_reference_mm",
        "parenting_scene_lighting",
        "safety_posture_rule",
        "copy_safe_zone_ratio",
        "brand_color_palette",
    ]
    missing_slots = sorted(s for s in required_slots if not slots.get(s))
    unmapped_claims = sorted(c for c, vis in claims_to_visuals.items() if not str(vis).strip())

    ready = (not missing_slots) and (not unmapped_claims) and len(claims_to_visuals) > 0
    return {
        "sku_id": sku_id,
        "missing_slots": missing_slots,
        "unmapped_claims": unmapped_claims,
        "mapped_claim_count": len(claims_to_visuals) - len(unmapped_claims),
        "decision": "READY_FOR_SHOOT_OR_T2I" if ready else "INCOMPLETE_VISUAL_BRIEF",
    }


if __name__ == "__main__":
    valid_slots = {
        "hero_scale_reference_mm": "82x82x210mm_beside_standard_cup_holder",
        "parenting_scene_lighting": "warm_2700k_nursery_night",
        "safety_posture_rule": "upright_bottle_secure_cap",
        "copy_safe_zone_ratio": "top_25pct_clear",
        "brand_color_palette": "sage_ivory_warmgray",
    }
    ok = compile_and_validate_visual_brief(
        "WARMER-GO-V2", valid_slots,
        {"fast_3min_heat": "timer_graphic_plus_steam_free_milk", "car_cup_fit": "stroller_and_car_cupholder_inset"},
    )
    assert ok["decision"] == "READY_FOR_SHOOT_OR_T2I" and ok["mapped_claim_count"] == 2

    bad = compile_and_validate_visual_brief("WARMER-GO-V2", {"brand_color_palette": "sage"}, {"quiet_mode": ""})
    assert bad["decision"] == "INCOMPLETE_VISUAL_BRIEF"
    assert "hero_scale_reference_mm" in bad["missing_slots"] and bad["unmapped_claims"] == ["quiet_mode"]
    print(f"[✓] 结构化视觉简报与场景规范测试通过: ok_mapped={ok['mapped_claim_count']} bad_missing={len(bad['missing_slots'])}")
```

## ④ 技能关联

- **文化语境前置审查**：[Skill-Cultural-Taboo-Regulatory-Context-Screening](../11-AI人文/Skill-Cultural-Taboo-Regulatory-Context-Screening.md)
- **视频分镜合规验收**：[Skill-Video-Production-Collaboration-Shot-Compliance](Skill-Video-Production-Collaboration-Shot-Compliance.md)

## ⑤ 商业价值评估

- **把美工与拍摄沟通返工率压到最低**：用槽位化规格消灭“感觉不对”的反复试错。
- **杜绝“实物尺寸与渲染图不符”差评**：强制绑定真实毫米比例参照物，守住买家预期一致性。
