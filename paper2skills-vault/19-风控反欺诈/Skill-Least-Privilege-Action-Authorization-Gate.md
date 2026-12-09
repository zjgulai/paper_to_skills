---
doc_type: skill-card
module: 19-风控反欺诈
topic: 最小权限与行动授权门禁
title: Skill-Least-Privilege-Action-Authorization-Gate
domain: 19-风控反欺诈
expert_seats: ["AGT-050"]
tags: [least-privilege, authorization, policy-enforcement, security, c-016, agt-050]
source: arxiv:2504.11703
created: 2026-12-01
roadmap_phase: phase4
---

# 最小权限与行动授权门禁（Least-Privilege Action Authorization Gate）

> **归属数字专家**：`AGT-050`（门卫 · 信息安全与权限） | **画布定位**：`C-016` 对象、资源与前提 · “方法描述不授予行动权限”

## ① 算法原理

三宝画布 `C-016` 确立了一条不可逾越的安全边界：**“方法描述不授予行动权限”**——即使某个 Skill 或数字专家说明了如何调价、如何退款、如何导出客户 PII 数据或如何合并主数据，也不代表该席位在运行时自动拥有执行该写操作的权限。

参考可编程权限控制框架 **Progent**（`arXiv:2504.11703`）与最小权限工具审计研究，本 Skill 实现 **确定性符号化策略求值（Deterministic Policy Enforcer）**：
1. **显式作用域匹配**：每次工具或写操作调用必须携带 `(actor_seat, action_verb, resource_scope, amount_or_count, approval_token)`。
2. **默认拒绝与单调收缩（Fail-Closed & Monotonic Contraction）**：策略默认拒绝未授权动作；在会话或异常冻结期间，权限只允许收缩，绝不允许通过上下文提示词自我提权。
3. **高危动作分级审批**：涉及大额资金划拨、批量客户数据导出、线上店铺配置变更时，强制要求有效治理签批令牌（`approval_token`）。

## ② 母婴出海应用场景

1. **客服与运营 Agent 退款/赔付额度门禁**：限制 `AGT-037` 在单笔 50 美元以内可自动审批，超出阈值必须挂起等待财务或主管签批。
2. **欧盟 GDPR / 儿童隐私数据最小化访问**：拦截未脱敏买家邮箱、宝宝出生日期等 PII 批量导出请求，仅对合规审计白名单放行脱敏视图。
3. **广告预算与定价批量修改防越权**：防止提示注入或异常策略循环触发全店清仓级降价或预算暴涨。

## ③ 代码模板

```python
from typing import Dict, List


def evaluate_action_authorization(
    actor_seat: str,
    action: str,
    resource_scope: str,
    impact_value: float,
    has_human_approval: bool,
    policy_rules: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    """按最小权限原则对数字专家的写操作或敏感数据访问执行门禁判定."""
    rule = policy_rules.get(action)
    if not rule:
        return {"allowed": False, "reason": "DEFAULT_DENY_UNKNOWN_ACTION"}

    allowed_seats: List[str] = list(rule.get("allowed_seats", []))
    allowed_scopes: List[str] = list(rule.get("allowed_scopes", []))
    auto_limit = float(rule.get("auto_limit", 0.0))

    if actor_seat not in allowed_seats:
        return {"allowed": False, "reason": "SEAT_NOT_AUTHORIZED"}
    if resource_scope not in allowed_scopes:
        return {"allowed": False, "reason": "SCOPE_OUT_OF_BOUND"}
    if impact_value > auto_limit and not has_human_approval:
        return {"allowed": False, "reason": "EXCEEDS_AUTO_LIMIT_NEED_APPROVAL"}

    return {"allowed": True, "reason": "AUTHORIZED_BY_LEAST_PRIVILEGE"}


if __name__ == "__main__":
    policies = {
        "issue_refund": {"allowed_seats": ["AGT-037", "AGT-040"], "allowed_scopes": ["order_refund"], "auto_limit": 50.0},
        "export_pii": {"allowed_seats": ["AGT-044", "AGT-050"], "allowed_scopes": ["masked_audit_view"], "auto_limit": 0.0},
    }
    ok = evaluate_action_authorization("AGT-037", "issue_refund", "order_refund", 35.0, False, policies)
    assert ok["allowed"] is True
    deny_seat = evaluate_action_authorization("AGT-030", "issue_refund", "order_refund", 10.0, False, policies)
    assert deny_seat["allowed"] is False and deny_seat["reason"] == "SEAT_NOT_AUTHORIZED"
    deny_limit = evaluate_action_authorization("AGT-037", "issue_refund", "order_refund", 120.0, False, policies)
    assert deny_limit["allowed"] is False and deny_limit["reason"] == "EXCEEDS_AUTO_LIMIT_NEED_APPROVAL"
    print(f"[✓] 最小权限与行动授权门禁测试通过: ok={ok['reason']} deny={deny_limit['reason']}")
```

## ④ 技能关联

- **承接资格**：[Skill-Role-Competency-Agent-Qualification-Audit](Skill-Role-Competency-Agent-Qualification-Audit.md)
- **编排冻结**：[Skill-Dynamic-Workflow-Triage-Freeze-Recovery](Skill-Dynamic-Workflow-Triage-Freeze-Recovery.md)

## ⑤ 商业价值评估

- **防止自主 Agent 越权造成资金与合规事故**：将画布 `C-016` 原则工程化，确保即便推理链受污染也无法突破执行边界。
- **满足跨境隐私与内控审计要求**：每次放行与拦截均有确定性策略原因，便于事后溯源。
