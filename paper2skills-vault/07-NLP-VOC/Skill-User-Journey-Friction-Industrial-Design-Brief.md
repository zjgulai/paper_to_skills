---
doc_type: skill-card
module: 07-NLP-VOC
topic: 使用旅程摩擦测绘与工业设计简报
title: Skill-User-Journey-Friction-Industrial-Design-Brief
domain: 07-NLP-VOC
expert_seats: ["AGT-010"]
tags: [user-journey, friction-mapping, industrial-design, qfd, voc, agt-010]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 使用旅程摩擦测绘与工业设计简报生成（User Journey Friction & ID Brief）

> **归属数字专家**：`AGT-010`（映物 · 工业设计与用户体验） | **画布定位**：新品主链 · 使用旅程、痛点摩擦测绘与工业设计简报

## ① 算法原理

从 VOC 评论直接跳到工业设计外观草图，往往遗漏真实育儿动线中的隐性卡点。参考 **User Journey Friction Mapping** 与 **质量功能展开（QFD）** 方法，本 Skill 把非结构化使用反馈映射为“使用阶段 × 摩擦类型（交互/认知/情绪）”矩阵，再转化为可交付结构工程师的工业设计简报（ID Brief）：

1. **三类摩擦分类**：
   - 交互摩擦（物理卡滞、清洗死角、单手难装）；
   - 认知摩擦（刻度难辨、提示灯歧义）；
   - 情绪摩擦（夜间噪音惊醒宝宝、漏奶焦虑）。
2. **摩擦严重度排序**：$\text{FrictionScore}_i = \text{Freq}_i \times \text{DropoffOrReturnWeight}_i$。
3. **QFD 工程规格映射**：将高频摩擦点绑定具体结构/交互设计目标值（如“按键盲操凸点高度 $\ge 0.8\text{ mm}$”、“清洗死角零件数 $\le 3$”），明确区分“应消除的意外摩擦”与“应保留的防误触安全摩擦”。

## ② 母婴出海应用场景

1. **吸奶器全动线（组装→佩戴→倾倒→消毒）摩擦测绘**：识别“半夜倒奶洒漏”与“阀门拆洗繁琐”两大高退货摩擦，在 ID 简报中锁定宽口防倾倒与少件一体化硅胶阀指标。
2. **安全座椅安装困惑点转视觉引导设计**：把欧美买家吐槽 ISOFIX 指示不清转化为“双色机械锁止视窗”工业设计要求。
3. **跨代际看护者可用性对齐**：兼顾年轻父母单手操作与祖辈低视力识别需求，避免纯极简无字面板导致的误用。

## ③ 代码模板

```python
from typing import Dict, List


def build_id_brief_priorities(
    friction_events: List[Dict[str, object]],
    min_priority_score: float = 12.0,
) -> Dict[str, object]:
    """按频次与退货影响度聚合使用旅程摩擦，输出工业设计简报 P0 规格清单."""
    scored: List[Dict[str, object]] = []
    for ev in friction_events:
        if ev.get("is_desirable_safety_friction"):
            continue
        score = round(float(ev["freq"]) * float(ev["impact_weight"]), 2)
        scored.append({
            "stage": ev["stage"],
            "friction_type": ev["friction_type"],
            "pain_point": ev["pain_point"],
            "design_spec": ev["design_spec"],
            "score": score,
            "priority": "P0" if score >= min_priority_score else "P1",
        })

    scored.sort(key=lambda x: (-float(x["score"]), str(x["stage"])))
    p0_specs = [x["design_spec"] for x in scored if x["priority"] == "P0"]
    return {"ranked_frictions": scored, "p0_specs": p0_specs}


if __name__ == "__main__":
    events = [
        {"stage": "night_feeding", "friction_type": "cognitive", "pain_point": "hard_to_read_scale", "freq": 8.0, "impact_weight": 2.0, "design_spec": "backlit_high_contrast_ml_scale", "is_desirable_safety_friction": False},
        {"stage": "cleaning", "friction_type": "interaction", "pain_point": "tiny_valve_lost", "freq": 5.0, "impact_weight": 1.8, "design_spec": "integrated_silicone_valve", "is_desirable_safety_friction": False},
        {"stage": "lock_release", "friction_type": "interaction", "pain_point": "two_step_child_lock", "freq": 9.0, "impact_weight": 3.0, "design_spec": "keep_dual_action_safety_lock", "is_desirable_safety_friction": True},
    ]
    res = build_id_brief_priorities(events)
    assert res["p0_specs"] == ["backlit_high_contrast_ml_scale"]
    assert len(res["ranked_frictions"]) == 2
    print(f"[✓] 使用旅程摩擦测绘与工业设计简报测试通过: p0={res['p0_specs']}")
```

## ④ 技能关联

- **可用性验证**：[Skill-Industrial-Design-Ergonomic-Usability-Validation](Skill-Industrial-Design-Ergonomic-Usability-Validation.md)
- **工程承接**：[Skill-Hardware-Engineering-Requirement-Tolerance-Review](../04-供应链/Skill-Hardware-Engineering-Requirement-Tolerance-Review.md)

## ⑤ 商业价值评估

- **让工业设计简报直击退货根因**：把散落的买家差评变成有优先级、有工程目标值的设计输入。
- **避免误删必要安全摩擦**：明确区分“体验卡点”与“防误触保护”，守住母婴产品安全底线。
