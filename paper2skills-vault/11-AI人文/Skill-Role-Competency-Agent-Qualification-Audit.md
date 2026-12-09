---
doc_type: skill-card
module: 11-AI人文
topic: 岗位胜任力与人Agent承接资格审查
title: Skill-Role-Competency-Agent-Qualification-Audit
domain: 11-AI人文
expert_seats: ["AGT-004"]
tags: [competency, qualification, capability-matching, hr, c-017, agt-004]
source: arxiv:2505.06698
created: 2026-12-01
roadmap_phase: phase4
---

# 岗位胜任力与人/Agent 承接资格审查（Role Competency & Agent Qualification Audit）

> **归属数字专家**：`AGT-004`（知人 · 组织能力与人事行政） | **画布定位**：`C-017` 能力、资格与协作 · “方法有效 ≠ 具体承接者胜任”

## ① 算法原理

三宝画布明确指出：“写清楚 ≠ 方法已经有效，方法有效 ≠ 具体承接者胜任”。无论是人类岗位还是数字专家 Agent，在承接高风险经营动作（如独立站合规宣称发布、跨境税务核对、供应链主供应商准入）前，必须经过与角色能力矩阵对齐的 **资格审查（Qualification Audit）**。

参考细粒度能力评估框架 **SCAN**（`arXiv:2505.06698`）与能力接地规划（CGAP），本 Skill 定义三维度胜任力匹配度：
1. **硬性准入资格（Hard Prerequisites）**：如持证资质、语言等级、历史无重大失误记录，任一缺失直接否决承接。
2. **能力实现间隙（Capability Realization Gap）**：
   $$\Delta_c = \max(0, R_c - C_c), \quad \text{MatchScore} = 1 - \frac{\sum_c w_c \cdot \Delta_c}{\sum_c w_c \cdot R_c}$$
   其中 $R_c$ 为岗位/任务对维度 $c$ 的要求等级，$C_c$ 为承接者实测等级。
3. **协同补位建议**：若个体或单个 Agent 存在局部能力缺口，输出所需导师带教或伴随复核席位。

## ② 母婴出海应用场景

1. **人/Agent 混编席位承接资格校验**：在允许数字专家自动起草 FDA/CE 合规宣称或大额采购比价单前，核验其当前版本实测能力是否达标。
2. **跨境团队关键岗位招聘与培训缺口诊断**：针对欧美本土化运营与客服骨干，量化“语言语境、育儿常识、平台规则”三维能力差距并生成针对性培训清单。
3. **高风险任务动态降级兜底**：当承接人或模型版本能力得分低于阈值时，自动要求双人复核或转交资深席位。

## ③ 代码模板

```python
from typing import Dict, List


def audit_qualification(
    assignee_id: str,
    required_levels: Dict[str, float],
    weights: Dict[str, float],
    observed_levels: Dict[str, float],
    hard_certs_required: List[str],
    hard_certs_held: List[str],
    min_match_score: float = 0.85,
) -> Dict[str, object]:
    """核验承接者（人或 Agent）的硬性资质与多维胜任力匹配度."""
    missing_certs = sorted(set(hard_certs_required) - set(hard_certs_held))
    weighted_req = sum(weights.get(k, 1.0) * req for k, req in required_levels.items()) or 1.0
    weighted_gap = sum(
        weights.get(k, 1.0) * max(0.0, req - observed_levels.get(k, 0.0))
        for k, req in required_levels.items()
    )
    match_score = round(1.0 - weighted_gap / weighted_req, 4)
    skill_gaps = sorted(
        k for k, req in required_levels.items() if observed_levels.get(k, 0.0) < req
    )

    qualified = (not missing_certs) and (match_score >= min_match_score)
    return {
        "assignee_id": assignee_id,
        "match_score": match_score,
        "missing_certs": missing_certs,
        "skill_gaps": skill_gaps,
        "decision": "QUALIFIED" if qualified else "REQUIRE_SUPERVISION_OR_TRAINING",
    }


if __name__ == "__main__":
    req = {"compliance_literacy": 4.0, "domain_judgment": 4.0, "tool_execution": 3.0}
    wts = {"compliance_literacy": 0.4, "domain_judgment": 0.4, "tool_execution": 0.2}
    ok = audit_qualification(
        "EMP-US-01", req, wts,
        {"compliance_literacy": 4.0, "domain_judgment": 3.8, "tool_execution": 3.5},
        ["EU_GPSR_TRAINING"], ["EU_GPSR_TRAINING"],
    )
    assert ok["decision"] == "QUALIFIED"
    gap = audit_qualification(
        "AGT-NEW-V1", req, wts,
        {"compliance_literacy": 2.0, "domain_judgment": 3.0, "tool_execution": 4.0},
        ["EU_GPSR_TRAINING"], [],
    )
    assert gap["decision"] == "REQUIRE_SUPERVISION_OR_TRAINING"
    assert gap["missing_certs"] == ["EU_GPSR_TRAINING"]
    print(f"[✓] 岗位胜任力与承接资格审查测试通过: ok={ok['match_score']} gap={gap['match_score']}")
```

## ④ 技能关联

- **权限隔离**：[Skill-Least-Privilege-Action-Authorization-Gate](Skill-Least-Privilege-Action-Authorization-Gate.md)
- **独立复核**：[Skill-Conflict-Of-Interest-Sampling-Audit](Skill-Conflict-Of-Interest-Sampling-Audit.md)

## ⑤ 商业价值评估

- **杜绝“有流程无能力”导致的线上事故**：把画布 `C-017` 胜任力原则落成可审计门禁，避免未达标人手或未验证 Agent 直接上岗。
- **聚焦培训与赋能 ROI**：精准定位岗位能力短板，替代泛化培训，缩短新人与新席位的达产周期。
