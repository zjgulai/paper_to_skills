---
doc_type: skill-card
module: 14-用户分析
topic: 跨渠道客诉聚类与质量改进追踪
title: Skill-Complaint-Clustering-Quality-Feedback-Loop
domain: 14-用户分析
expert_seats: ["AGT-038"]
tags: [complaint-clustering, root-cause, quality-feedback, voc, agt-038]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 跨渠道客诉聚类与质量改进闭环（Complaint Clustering & Quality Feedback Loop）

> **归属数字专家**：`AGT-038`（回声 · 体验洞察与质量反馈） | **画布定位**：持续经营主链 · 客诉聚类、体验分析与质量改进验证闭环

## ① 算法原理

售后客诉散落在 Amazon 退货原因、独立站工单、客服聊天与社媒评论中，若仅按总量排序，极易被“物流慢”等高频低危吐槽淹没，而漏掉“充电口发热”或“塑料件断裂”等低频高危质量隐患。

本 Skill 构建 **“风险加权客诉聚类 + 根因归属路由 + 改进后复测闭环”** 模型：
1. **缺陷簇聚合与风险加权优先级**：对每个问题簇计算：
   $$\text{PriorityScore}_c = \text{Count}_c \times \text{SeverityWeight}_c \times \left(1 + \alpha \cdot \mathbb{I}[\text{is\_safety\_or\_batch\_defect}_c]\right)$$
2. **跨席位根因路由**：将聚类结果自动分派至研发/结构（`AGT-011`）、质量控制（`AGT-018`）或售前说明书（`AGT-036`）。
3. **改进验证追踪**：对比整改批次上线前后的同口径缺陷率 $\Delta r_c$，只有显著下降才允许关闭反馈环。

## ② 母婴出海应用场景

1. **高危安全客诉长尾信号提前捕获**：即便某批次密封圈老化投诉仅占总工单 1.5%，通过安全严重度加权也能第一时间排入 P0 整改队列。
2. **区分“真质量缺陷”与“使用引导不足”**：通过语义聚合识别客户抱怨源于说明书不清还是零件公差问题，精准分派给对应责任席位。
3. **整改批次上市后 30 天复测**：自动比对新旧批次同类客诉率，验证问题是否真正被根治。

## ③ 代码模板

```python
from collections import defaultdict
from typing import Dict, List


def cluster_and_prioritize_complaints(
    tickets: List[Dict[str, object]],
    safety_multiplier: float = 2.5,
) -> Dict[str, object]:
    """按缺陷簇聚合跨渠道客诉，计算安全风险加权优先级并路由责任席位."""
    clusters: Dict[str, Dict[str, object]] = defaultdict(
        lambda: {"count": 0, "severity_sum": 0.0, "safety": False, "owner_seat": ""}
    )
    for t in tickets:
        cid = str(t["cluster_id"])
        c = clusters[cid]
        c["count"] = int(c["count"]) + 1
        c["severity_sum"] = float(c["severity_sum"]) + float(t["severity"])
        c["safety"] = bool(c["safety"]) or bool(t.get("is_safety"))
        c["owner_seat"] = str(t["owner_seat"])

    ranked = []
    for cid, info in clusters.items():
        cnt = int(info["count"])
        avg_sev = float(info["severity_sum"]) / max(cnt, 1)
        mult = safety_multiplier if info["safety"] else 1.0
        score = round(cnt * avg_sev * mult, 2)
        ranked.append({
            "cluster_id": cid,
            "count": cnt,
            "avg_severity": round(avg_sev, 2),
            "is_safety": info["safety"],
            "owner_seat": info["owner_seat"],
            "priority_score": score,
        })

    ranked.sort(key=lambda x: (-float(x["priority_score"]), str(x["cluster_id"])))
    return {"top_cluster": ranked[0]["cluster_id"] if ranked else None, "ranked": ranked}


if __name__ == "__main__":
    sample_tickets = [
        {"cluster_id": "MINOR-PACKAGING-DENT", "severity": 1.0, "is_safety": False, "owner_seat": "AGT-020"},
        {"cluster_id": "MINOR-PACKAGING-DENT", "severity": 1.0, "is_safety": False, "owner_seat": "AGT-020"},
        {"cluster_id": "MINOR-PACKAGING-DENT", "severity": 1.0, "is_safety": False, "owner_seat": "AGT-020"},
        {"cluster_id": "LATCH-CRACK-RISK", "severity": 4.0, "is_safety": True, "owner_seat": "AGT-011"},
    ]
    res = cluster_and_prioritize_complaints(sample_tickets)
    assert res["top_cluster"] == "LATCH-CRACK-RISK"
    assert res["ranked"][0]["priority_score"] == 10.0
    print(f"[✓] 跨渠道客诉聚类与质量反馈闭环测试通过: top={res['top_cluster']} score={res['ranked'][0]['priority_score']}")
```

## ④ 技能关联

- **结构整改承接**：[Skill-Hardware-Engineering-Requirement-Tolerance-Review](../04-供应链/Skill-Hardware-Engineering-Requirement-Tolerance-Review.md)
- **经验沉淀闭环**：[Skill-Experience-Candidate-Evidence-Promotion](../08-知识图谱/Skill-Experience-Candidate-Evidence-Promotion.md)

## ⑤ 商业价值评估

- **提前拦截批量召回风险**：不让高危长尾质量问题被低危高频物流吐槽掩盖。
- **打通售后到研发的闭环证据**：用批次前后的同口径缺陷率变化衡量改进成效。
