---
title: Strategic Stop & Reallocation Gate — 首席执行官全局排序、战略停止与自涉回避
doc_type: knowledge
module: 21-合规决策
topic: strategic-stop-and-reallocation-gate
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
expert_seats: ["MGT-001"]
source: arxiv-search:portfolio-reallocation-governance
roadmap_phase: phase4
---

# Skill Card: Strategic Stop & Reallocation Gate — 战略停止与跨域资源再分配

> **论文**：End-to-End Portfolio Reallocation under Regime Shifts & Decision Governance Guardrails (arXiv)
> **来源**：`arxiv-search:portfolio-reallocation-governance` | **桥梁**: 21-合规决策 ↔ 23-运营财务 ↔ 01-因果推断 | **类型**: 管理层治理决策
> **核心价值**：对应 `sanbao-identity-boundaries.html` 画布 `C-010` 经营治理主链与 **`MGT-001`（天時 · 首席执行官）** 四项核心技能（`SKILL-MGT-001-01` 全局组合排序、`02` 跨域资源再分配、`03` 战略停止评估、`04` 自涉争议识别与回避），防止沉没成本谬误导致亏损业务线持续失血。

---

## ① 算法原理

### 核心思想

企业经营中最难的不是“加投赢家”，而是**在沉没成本压力下及时停止（Strategic Stop）连续跌破可行区间的项目并把资源重配给高胜率方向**：

```
三层治理裁决:
  1. 自涉争议回避 (Self-Dealing Recusal): 若提议方同时为当前项目受益 Owner → 强制回避，转独立复核
  2. 战略停止门禁 (Strategic Stop Gate): 连续两季净贡献低于机会成本底线且无结构性改善证据 → 触发 STOP_OR_PIVOT
  3. 跨域再分配排序: 按风险调整后边际回报率重排剩余预算池，优先流向 Top-K 胜率项目
```

---

## ② 母婴出海应用场景

### 场景：`MGT-001`（天時）季度经营取舍会与亏损站点停止裁决（`C-010` / `CVS-03`）

**业务痛点**：某海外小语种测试站点连续 2 个季度净亏且自然复购率不足 4%，但原拓新负责人以“前期已投 20 万建站费”为由要求继续追加预算。

### 3+50 岗位职责边界与不越权红线

- **主责数字专家**：`MGT-001`（天時 · 首席执行官），直接落地 `SKILL-MGT-001-01..04`。
- **不越权红线（治理与回避门控）**：**凡涉及裁决自身直接提议或有利益关联的资源分配事项，必须执行自涉回避（`RECUSAL_REQUIRED`）并交由 `MGT-003`（人和）与 `AGT-005`（守衡）独立复核**。

---

## ③ 代码模板

```python
"""
Strategic Stop & Reallocation Gate
MGT-001 全局组合排序、战略停止门禁与自涉争议回避校验
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class InitiativeProposal:
    init_id: str
    proposer_seat: str
    owner_seat: str
    two_quarter_net_margin: float
    expected_marginal_roi: float


def adjudicate_initiatives(
    items: List[InitiativeProposal],
    decider_seat: str,
    stop_margin_floor: float = -0.05,
) -> List[Dict[str, object]]:
    out = []
    for p in sorted(items, key=lambda x: x.expected_marginal_roi, reverse=True):
        if p.proposer_seat == decider_seat or p.owner_seat == decider_seat:
            out.append({"init_id": p.init_id, "decision": "RECUSAL_REQUIRED_TRANSFER_TO_MGT003"})
            continue
        if p.two_quarter_net_margin < stop_margin_floor:
            out.append({"init_id": p.init_id, "decision": "STRATEGIC_STOP_AND_REALLOCATE"})
        else:
            out.append({"init_id": p.init_id, "decision": "FUND_BY_PRIORITY_RANK", "roi": p.expected_marginal_roi})
    return out


def run_demo():
    props = [
        InitiativeProposal("INIT-US-CORE", "AGT-021", "AGT-021", two_quarter_net_margin=0.18, expected_marginal_roi=2.4),
        InitiativeProposal("INIT-BLEED-TEST", "AGT-024", "AGT-024", two_quarter_net_margin=-0.14, expected_marginal_roi=0.6),
        InitiativeProposal("INIT-SELF-CONFLICT", "MGT-001", "MGT-001", two_quarter_net_margin=0.10, expected_marginal_roi=1.9),
    ]
    print("Strategic Stop & Reallocation Gate — MGT-001 治理裁决")
    res = adjudicate_initiatives(props, decider_seat="MGT-001")
    for r in res:
        print(f"  -> {r}")
    assert res[0]["decision"] == "FUND_BY_PRIORITY_RANK"
    assert res[1]["decision"] == "RECUSAL_REQUIRED_TRANSFER_TO_MGT003"
    assert res[2]["decision"] == "STRATEGIC_STOP_AND_REALLOCATE"
    print("[✓] Strategic Stop & Reallocation Gate 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Portfolio-Channel-Resource-Allocation]]（提供各组合单元量化情景）
- **协同专家**：`MGT-001`（天時）↔ `MGT-002`（地利，增长组合）↔ `MGT-003`（人和，回避复核）
- **延伸参考**：[[Skill-Capital-Allocation-Payback-Stress-Test]]（战略停止前的现金流回撤依据）

---

## ⑤ 商业价值评估

- **适用优先级**：直接落地 `MGT-001` 在画布 `C-010` 经营治理层全部 4 项核心能力。
- **预期价值**：打破沉没成本陷阱，把止损释放的预算重配给高边际增量项目。
- **实施难度**：⭐⭐☆☆☆（基于季度经营复盘表与权责席位映射即可运行）。
