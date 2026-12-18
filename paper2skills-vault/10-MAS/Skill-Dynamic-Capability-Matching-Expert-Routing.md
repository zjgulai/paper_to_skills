---
doc_type: skill-card
module: 10-MAS
topic: 跨席位动态能力匹配与负载路由
title: Skill-Dynamic-Capability-Matching-Expert-Routing
domain: 10-MAS
expert_seats: ["AGT-002"]
tags: [capability-matching, agent-routing, congestion-aware, orchestration, agt-002]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 跨席位动态能力匹配与拥塞感知路由（Dynamic Capability Matching & Routing）

> **归属数字专家**：`AGT-002`（枢衡 · 场景自主编排与异常协调） | **画布定位**：`C-011` 共同能力 · 需求能力匹配、异构专家路由与队列负载均衡

## ① 算法原理

在异构多智能体系统（`3+50` 数字专家）中，不同席位拥有的专业工具与权限截然不同，不能像同构集群那样简单轮询（Round-Robin），否则会导致 **语义误路由（Semantic Misrouting）**；反之若只按静态标签指派单一席位，大促高峰期又会出现局部席位队首阻塞（Head-of-Line Blocking）。

参考异构多智能体能力约束路由与拥塞感知委派（Congestion-Aware Delegation）方法，本 Skill 实现两阶段匹配器：
1. **硬能力与权限交集过滤**：仅保留完全覆盖任务所需能力集合 $R_{\text{req}} \subseteq C_s$ 且通过资格门禁的候选席位池。
2. **效用-拥塞联合评分**：
   $$U(s) = \alpha \cdot \text{Proficiency}(s, R_{\text{req}}) - \beta \cdot \frac{Q_s}{Q_{\max}} - \gamma \cdot \text{Cost}_s$$
   在具备等效资质的主/协同席位间按历史准确率、当前排队深度 $Q_s$ 与调用成本择优派单。

## ② 母婴出海应用场景

1. **多站点新品上架复合任务拆包派单**：把“德语区温奶器首发”自动拆解并匹配至 `AGT-028`（本地化）、`AGT-044`（欧盟合规）与 `AGT-024`（新平台运营），杜绝错派给无合规资质的通用文案席位。
2. **大促客诉洪峰弹性分流**：当售后主席位 `AGT-037` 队列拥塞且工单属常规配件使用咨询时，在能力白名单内平滑分流至 `AGT-036 / AGT-039`。
3. **无匹配能力显式挂起**：当任务超出所有现有席位已验证能力范围时，拒绝强行猜测，直接升级人工主管分诊。

## ③ 代码模板

```python
from typing import Dict, List, Set


def match_and_route_expert(
    required_capabilities: Set[str],
    candidate_seats: List[Dict[str, object]],
) -> Dict[str, object]:
    """在严格满足能力子集约束的前提下，结合熟练度与队列拥塞度选择最优席位."""
    qualified: List[Dict[str, object]] = []
    for seat in candidate_seats:
        caps = set(seat.get("capabilities", []))
        if not required_capabilities.issubset(caps):
            continue
        prof = float(seat["proficiency"])
        queue_ratio = float(seat["queue_depth"]) / max(float(seat["max_queue"]), 1.0)
        utility = round(0.75 * prof - 0.25 * queue_ratio, 4)
        qualified.append({"seat_id": seat["seat_id"], "utility": utility, "queue_ratio": round(queue_ratio, 4)})

    if not qualified:
        return {"decision": "ESCALATE_NO_CAPABLE_SEAT", "selected_seat": None, "candidates": []}

    qualified.sort(key=lambda x: (-float(x["utility"]), str(x["seat_id"])))
    return {
        "decision": "ROUTED",
        "selected_seat": qualified[0]["seat_id"],
        "candidates": qualified,
    }


if __name__ == "__main__":
    seats = [
        {"seat_id": "AGT-037", "capabilities": ["refund_policy", "bottle_usage_qa"], "proficiency": 0.92, "queue_depth": 48, "max_queue": 50},
        {"seat_id": "AGT-036", "capabilities": ["bottle_usage_qa", "fit_guide"], "proficiency": 0.90, "queue_depth": 6, "max_queue": 50},
        {"seat_id": "AGT-030", "capabilities": ["copywriting"], "proficiency": 0.95, "queue_depth": 1, "max_queue": 50},
    ]
    r1 = match_and_route_expert({"bottle_usage_qa"}, seats)
    assert r1["decision"] == "ROUTED" and r1["selected_seat"] == "AGT-036"

    r2 = match_and_route_expert({"customs_tariff_ruling"}, seats)
    assert r2["decision"] == "ESCALATE_NO_CAPABLE_SEAT"
    print(f"[✓] 跨席位动态能力匹配与路由测试通过: routed={r1['selected_seat']} fallback={r2['decision']}")
```

## ④ 技能关联

- **承接胜任力审查**：[Skill-Role-Competency-Agent-Qualification-Audit](../11-AI人文/Skill-Role-Competency-Agent-Qualification-Audit.md)
- **异常冻结恢复**：[Skill-Dynamic-Workflow-Triage-Freeze-Recovery](Skill-Dynamic-Workflow-Triage-Freeze-Recovery.md)

## ⑤ 商业价值评估

- **消除跨专业乱派单导致的低级错误**：坚持“先过能力硬门禁、再做拥塞均衡”。
- **显著削峰大促排队时延**：在合规协同席位池内自动削峰填谷，提高端到端响应速度。
