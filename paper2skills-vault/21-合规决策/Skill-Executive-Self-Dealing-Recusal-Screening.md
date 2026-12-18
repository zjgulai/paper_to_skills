---
doc_type: skill-card
module: 21-合规决策
topic: 高管自涉争议与利益相关性回避筛查
title: Skill-Executive-Self-Dealing-Recusal-Screening
domain: 21-合规决策
expert_seats: ["MGT-001", "MGT-003"]
tags: [self-dealing, conflict-of-interest, recusal, related-party-graph, governance, mgt-001, mgt-003]
source: arxiv:2605.26984
created: 2026-12-02
roadmap_phase: phase4
---

# 高管自涉争议识别与利益相关性回避筛查（Self-Dealing & Related-Party Recusal Screening）

> **归属数字专家**：`MGT-001`（天時 · 首席执行官） / `MGT-003`（人和 · 首席治理官） | **画布定位**：`C-010` 经营治理 · 自涉争议识别与回避、利益相关性图谱筛查

## ① 算法原理

三宝画布在 `MGT-001` 与 `MGT-003` 职责中双双写明：**“自涉争议识别与回避”** 与 **“利益相关性筛查与回避”**。无论是在人类高管审批（供应商引入、代理商返点、自己早期主导项目的追加注资），还是在数字专家治理议程中（评估由本席位自身生成的预算方案），一旦决策者与被审对象存在直接/间接股权、亲属、历史主责或绩效挂钩关联，就必须强制触发 **表决回避（Mandatory Recusal）**。

参考关联方交易异构图检测 **TED**（`arXiv:2605.26984`）与企业治理关系图谱审计（`arXiv:2502.19305`），本 Skill 在“主体—股权/亲属/主责项目—交易对手”异构图上执行 $k$-跳（$k \le 3$）路径筛查：
1. **三类冲突边检测**：经济利益关联（关联实体/返佣受益）、组织自审关联（提案发起人=终审签批人）、管辖连带关联（KPI 直接绑定被审例外豁免）。
2. **法定有效票数重算（Quorum After Recusal）**：自动剥离触发回避的席位投票权，并核验剩余独立席位是否仍满足最低法定签批人数（Quorum），不足则升级独立治理委员会。

## ② 母婴出海应用场景

1. **OEM 模具厂与跨境物流商准入关联方穿透筛查**：在签署年度框架合同前，对提名与评审成员做 3 跳关联关系图谱比对，命中关联自动锁死其评分权重为 0 并记录回避凭证。
2. **战略新项目追加投资与止损评审防“父爱主义”**：当 `MGT-001` 曾亲自发起某实验品类时，该品类止损复核自动切换由 `MGT-003` 与独立财务口径主导定案。
3. **高额达人MCN机构独家保底协议会签审查**：确保商务经办人与治理复核人无共同外部利益关系。

## ③ 代码模板

```python
from collections import deque
from typing import Dict, List, Set, Tuple


def screen_conflict_and_enforce_recusal(
    target_entity: str,
    voting_seats: List[str],
    proposer_seat: str,
    relation_edges: List[Tuple[str, str]],
    min_independent_quorum: int = 2,
    max_hops: int = 3,
) -> Dict[str, object]:
    """在利益相关性图上执行 k-跳穿透筛查，强制自涉席位回避并核验独立法定人数."""
    adj: Dict[str, Set[str]] = {}
    for u, v in relation_edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    # 从被审实体反向/双向搜索 max_hops 内的关联席位
    related_nodes: Dict[str, int] = {target_entity: 0}
    q = deque([(target_entity, 0)])
    while q:
        node, dist = q.popleft()
        if dist >= max_hops:
            continue
        for nb in adj.get(node, set()):
            if nb not in related_nodes:
                related_nodes[nb] = dist + 1
                q.append((nb, dist + 1))

    recused: Set[str] = set()
    for seat in voting_seats:
        if seat == proposer_seat or seat in related_nodes:
            recused.add(seat)

    eligible_voters = sorted(s for s in voting_seats if s not in recused)
    quorum_met = len(eligible_voters) >= min_independent_quorum
    return {
        "recused_seats": sorted(recused),
        "eligible_voters": eligible_voters,
        "quorum_met": quorum_met,
        "decision": "PROCEED_INDEPENDENT_VOTE" if quorum_met else "ESCALATE_EXTERNAL_AUDIT_BOARD",
    }


if __name__ == "__main__":
    edges = [("SUPPLIER-X", "HOLDING-CO-A"), ("HOLDING-CO-A", "EXEC-SEAT-2")]
    r1 = screen_conflict_and_enforce_recusal(
        "SUPPLIER-X", ["MGT-001", "MGT-003", "EXEC-SEAT-2"],
        proposer_seat="MGT-002", relation_edges=edges, min_independent_quorum=2,
    )
    assert r1["recused_seats"] == ["EXEC-SEAT-2"]
    assert r1["eligible_voters"] == ["MGT-001", "MGT-003"]
    assert r1["decision"] == "PROCEED_INDEPENDENT_VOTE"

    r2 = screen_conflict_and_enforce_recusal(
        "SUPPLIER-X", ["MGT-001", "EXEC-SEAT-2"],
        proposer_seat="MGT-001", relation_edges=edges, min_independent_quorum=2,
    )
    assert r2["decision"] == "ESCALATE_EXTERNAL_AUDIT_BOARD"
    print(f"[✓] 高管自涉争议与利益相关性回避测试通过: recused={r1['recused_seats']} esc={r2['decision']}")
```

## ④ 技能关联

- **内控抽样审计**：[Skill-Conflict-Of-Interest-Sampling-Audit](Skill-Conflict-Of-Interest-Sampling-Audit.md)
- **战略止损联动**：[Skill-Strategic-Stop-Kill-Decision-Criteria](../06-增长模型/Skill-Strategic-Stop-Kill-Decision-Criteria.md)

## ⑤ 商业价值评估

- **补齐顶层治理最关键的“权力制衡”拼图**：确保重大资源配置与供应商选型不因个人偏好或隐蔽关联失真。
- **留下可穿透审计的合规回避铁证**：支撑未来融资尽调与跨国实体合规审查。
