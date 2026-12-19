---
title: Portfolio & Channel Resource Allocation — 品牌/产品线/渠道组合多目标资源分配
doc_type: knowledge
module: 23-运营财务
topic: portfolio-channel-resource-allocation
status: stable
created: 2026-12-01
updated: 2026-12-18
owner: self
source: arxiv:2309.02669
roadmap_phase: phase4
expert_seats: ["AGT-001"]
---

# Skill Card: Portfolio & Channel Resource Allocation — 品牌/产品线/渠道组合资源分配

> **论文**：Marketing Budget Allocation with Offline Constrained Deep Reinforcement Learning (2023)
> **arXiv**：2309.02669 | **桥梁**: 23-运营财务 ↔ 13-广告分析 ↔ 06-增长模型 | **类型**: 决策优化
> **核心价值**：解决多品牌、多产品线与多渠道（Amazon / 独立站 / 批发）之间的预算与资源竞争，在毛利下限与现金流约束下生成可比较的资源情景方案，支撑 `AGT-001`（衡远）开展 `SKILL-AGT-001-02`（资源情景比较）。

---

## ① 算法原理

### 核心思想

跨渠道与产品线组合资源分配本质上是一个**带约束的多目标序列决策问题**：不同渠道/产品线的边际回报呈凹函数递减（饱和效应），且存在现金流回收期差异与最低 ROI 红线。

```
状态 s_t (各渠道/产品线当前投放、库存周转、毛利率、CAC)
   ↓
离线约束策略 / 拉格朗日对偶优化：
   max_x  Σ_i w_gmv * GMV_i(x_i) + w_margin * NetProfit_i(x_i)
   s.t.   Σ_i x_i <= Total_Budget
          ROI_i(x_i) >= ROI_min_i       (渠道效益红线)
          L_i <= x_i <= U_i             (品牌与供应链承接上下界)
   ↓
输出：多组 Pareto 情景（保守保利 / 平衡增长 / 激进拓新）及边际影子价格
```

### 与传统均分/按历史 GMV 分配的差异

- **传统经验法**：按上季度 GMV 占比切预算，导致成熟渠道边际效益已饱和却继续吃预算，高潜新品/新渠道饥饿。
- **约束拉格朗日分配**：基于响应曲线（Hill / 对数饱和模型）计算每增加 1 万元预算的边际净贡献，优先流向边际收益高于对偶乘子 $\lambda$ 的组合单元，并显式给出违反约束时的影子成本。

### 三条约束的软硬之分（R38 补强）

原卡把 `margin_floor` 写成了**软权重**：接近底线时给高毛利单元的打分乘一个系数，方案照样输出。这在业务上是错的——毛利底线是经营红线，不是偏好参数。补强后区分两类约束：

| 约束 | 性质 | 违约后果 |
|------|------|---------|
| 容量上界 $U_i$、最低维持预算 $L_i$ | 边界 | 该步不选，预算留在未分配池 |
| **组合毛利率 $\ge$ margin_floor** | **硬约束** | 该步不被接受；跑完仍低于底线 → 方案判 `infeasible`，不产出可用数字 |
| **逐期累计投放 $\le$ 逐期累计可动用现金** | **硬约束** | 现金时序上无处安放的预算一律不配（名义预算 ≠ 可执行预算）；连各线最低维持预算都兜不住 → `infeasible` |

```
硬约束版贪心（每步同时过两道门）：
   起点 alloc_i = L_i（先按现金时序排布，排不下即不可行）
   for 每一档 step:
       slot = 最早能满足 Σ_{t'≤t} spend_{t'} ≤ Σ_{t'≤t} cash_{t'} 的期次   ← 现金时序门
       候选步要求: blended_margin(alloc ⊕ step→i) ≥ margin_floor           ← 毛利底线门
                   若起点已在线下 → 改为「毛利修复优先」，先选能最大化组合毛利的单元
   收尾校验: 仍破线 / 现金时序破防 → status=infeasible + violations[]
```

**为什么修复臂必须单独存在**：各线最低维持预算锁死后，起配组合毛利可能天然低于底线（低毛利的 B2B 与拓新线占比高）。此时若仍按边际规模排序，贪心会把预算继续灌进大盘低毛利线、离红线更远；修复臂在该阶段只看毛利率，达线后立刻切回边际排序，两个臂的切换点就是「方案能不能上桌」的边界。

**版本化审批出口**：每套情景方案带 `version`（分配向量 + 底线 + 现金池的 sha1 内容指纹，改一分钱换版本、同方案重跑必得同版本）与 `approval_state`。触发下列任一条件即转 `pending_l4` 交 `MGT` 经营委员会（L4 真人 Owner），`self_approve_ok=False`：方案不可行（破任一硬约束）、已配额度超 `l4_budget_limit`、可动用现金占用比高于 `1 - cash_headroom_min`（默认 95%，即现金安全垫不足 5%）。只有三项全过门的方案才允许 `AGT-001` 在自批权限内做情景对比，且**始终不改写财务预算系统**。

---

## ② 母婴出海应用场景

### 场景：大促前多品牌 × 多渠道季度预算情景推演（`SP-02`）

**业务痛点**：母婴出海企业同时运营核心奶瓶线（Amazon US/DE）、高复购纸尿裤/辅食线（独立站）与 B2B 分销线。每逢 Q4 旺季，`AGT-001` 需要向管理层提交至少 3 套预算情景（保利润 / 稳份额 / 冲新品），传统 Excel 手算无法量化各线饱和点与现金回笼约束。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 经营目标与资源统筹），直接支撑 `SKILL-AGT-001-02`（资源情景比较）。
- **协同边界**：输入来自 `AGT-040`（清账，真实毛利与回款周期）及 `AGT-023/024/025`（各渠道容量上限）。
- **不越权红线（L4 人工门控）**：本 Skill 仅输出多情景数值对比、边际回报与风险敏感度区间；**最终年度/季度预算拍板与跨品牌资金划拨必须由 `MGT` 管理层（L4 真人 Owner）批准**，不得自动改写财务预算系统额度。
- **超限触发口径（R38 补强）**：L4 不再是一句口号，而是代码里的可判定条件——`version` + `approval_state` 随方案一起交付，破毛利底线、超 `l4_budget_limit` 授权额度、可动用现金占用比 > 95% 三类情形一律自动标 `pending_l4` 并附 `triggers[]` 违约清单，`MGT` 会上直接按版本号逐条质询；未标 `pending_l4` 的方案只允许用于情景比较，`AGT-001` 自批范围不覆盖资金划拨本身。
- **现金时序输入口径（R38 补强）**：`cash_by_period` 取 `AGT-040`（清账）与 [[Skill-Cross-Border-Cash-Flow-Forecasting]] 的**逐期可动用现金**（回款到账后净额，非销售额、非授信额度），不是季度总额——母婴出海 Q4 的常态是备货付款在前、平台回款在后，总额够而首期现金不够，按总额分配会做出「纸面可行、实际下不了单」的方案。

---

## ③ 代码模板

```python
"""
Portfolio & Channel Resource Allocation
基于饱和响应曲线与拉格朗日松弛的多情景预算分配
R38 补强：margin_floor 由软权重改为硬约束 + 逐期可动用现金时序 + 版本化审批出口
"""
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class PortfolioUnit:
    unit_id: str
    name: str
    alpha: float       # 最大潜在净贡献 (万元)
    beta: float        # 半饱和预算点 (万元)
    min_budget: float  # 最低维持预算 (万元)
    max_budget: float  # 供应链/容量上限 (万元)
    margin_rate: float # 边际毛利率


def hill_contribution(u: PortfolioUnit, spend: float) -> float:
    if spend <= 0:
        return 0.0
    return u.alpha * (spend / (spend + u.beta))


def marginal_return(u: PortfolioUnit, spend: float) -> float:
    return u.alpha * u.beta / ((spend + u.beta) ** 2)


def blended_margin_of(units: List[PortfolioUnit], alloc: Dict[str, float]) -> float:
    total_gmv = sum(hill_contribution(u, alloc[u.unit_id]) for u in units)
    if total_gmv <= 0:
        return 0.0
    total_profit = sum(hill_contribution(u, alloc[u.unit_id]) * u.margin_rate for u in units)
    return total_profit / total_gmv


def cumulative_cash_ok(period_spend: List[float], cash_by_period: List[float]) -> bool:
    """逐期硬门禁：任一时点累计投放不得超过累计可动用现金（现金按时序滚存，非只看总额）。"""
    cum_spend = 0.0
    cum_cash = 0.0
    for spend, cash in zip(period_spend, cash_by_period):
        cum_spend += spend
        cum_cash += cash
        if cum_spend > cum_cash + 1e-6:
            return False
    return True


def earliest_cash_slot(period_spend: List[float], cash_by_period: List[float], amount: float) -> int:
    """能容纳 amount 的最早投放期次索引；现金时序上无处安放则返回 -1。"""
    for t in range(len(cash_by_period)):
        trial = list(period_spend)
        trial[t] += amount
        if cumulative_cash_ok(trial, cash_by_period):
            return t
    return -1


def allocate_scenario(
    units: List[PortfolioUnit],
    total_budget: float,
    margin_floor: float,
    cash_by_period: List[float],
    step: float = 5.0,
) -> Dict[str, object]:
    """贪心分配：毛利底线与现金时序都是硬约束 —— 违约的方案不可行，而不是被降权后照样输出。"""
    alloc = {u.unit_id: u.min_budget for u in units}
    used = sum(alloc.values())
    if used > total_budget:
        raise ValueError("Total budget below sum of minimum budgets")
    if len(cash_by_period) == 0 or sum(cash_by_period) <= 0:
        raise ValueError("cash_by_period must carry positive available cash")

    period_spend = [0.0] * len(cash_by_period)
    min_blocked = False
    for u in units:
        slot = earliest_cash_slot(period_spend, cash_by_period, u.min_budget)
        if slot < 0:
            min_blocked = True
            break
        period_spend[slot] += u.min_budget

    blocked_by = "cash_timing" if min_blocked else ""
    remaining = total_budget - used
    while (not min_blocked) and remaining >= step - 1e-9:
        slot = earliest_cash_slot(period_spend, cash_by_period, step)
        if slot < 0:
            blocked_by = "cash_timing"
            break
        base_margin = blended_margin_of(units, alloc)
        repair = base_margin + 1e-12 < margin_floor
        best_uid: str = ""
        best_score = float("-inf")
        for u in units:
            cur = alloc[u.unit_id]
            if cur + step > u.max_budget + 1e-9:
                continue
            trial = dict(alloc)
            trial[u.unit_id] = cur + step
            margin = blended_margin_of(units, trial)
            if repair:
                # 尚未达线：优先把组合毛利拉回底线之上（此时不看边际规模）
                score = margin
            else:
                # 已在底线之上：按边际净贡献排序，但任何一步都不得把组合毛利跌破底线
                if margin + 1e-12 < margin_floor:
                    continue
                score = (hill_contribution(u, cur + step) - hill_contribution(u, cur)) / step
            if score > best_score + 1e-12:
                best_score = score
                best_uid = u.unit_id
        if best_uid == "":
            blocked_by = "margin_floor" if repair else "capacity"
            break
        alloc[best_uid] += step
        period_spend[slot] += step
        remaining -= step

    total_gmv = sum(hill_contribution(u, alloc[u.unit_id]) for u in units)
    total_profit = sum(hill_contribution(u, alloc[u.unit_id]) * u.margin_rate for u in units)
    blended = total_profit / total_gmv if total_gmv > 0 else 0.0
    committed = round(sum(alloc.values()), 2)
    cash_total = round(sum(cash_by_period), 2)
    margin_ok = blended + 1e-12 >= margin_floor
    cash_ok = cumulative_cash_ok(period_spend, cash_by_period)
    status = "feasible" if (margin_ok and cash_ok and not min_blocked) else "infeasible"
    violations: List[str] = []
    if not margin_ok:
        violations.append(f"margin_below_floor:{blended:.4f}<{margin_floor:.4f}")
    if not cash_ok or min_blocked:
        violations.append("cash_timing_breach")
    if blocked_by == "capacity":
        violations.append("capacity_exhausted")
    return {
        "allocations": {k: round(v, 2) for k, v in alloc.items()},
        "period_spend": [round(v, 2) for v in period_spend],
        "committed_budget": committed,
        "unallocated_budget": round(total_budget - committed, 2),
        "total_gmv": round(total_gmv, 2),
        "total_profit": round(total_profit, 2),
        "blended_margin": round(blended, 4),
        "margin_floor": round(margin_floor, 4),
        "cash_available": cash_total,
        "cash_utilization": round(committed / cash_total, 4) if cash_total > 0 else 0.0,
        "status": status,
        "violations": violations,
    }


def plan_version(scenario_label: str, plan: Dict[str, object]) -> str:
    """版本号 = 分配向量的内容指纹：改一分钱预算就换版本，重跑同方案必得同版本。"""
    canonical = json.dumps(
        {"scenario": scenario_label, "allocations": plan["allocations"],
         "margin_floor": plan["margin_floor"], "cash_available": plan["cash_available"]},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:12]


def review_gate(
    scenario_label: str,
    plan: Dict[str, object],
    l4_budget_limit: float,
    cash_headroom_min: float = 0.05,
) -> Dict[str, object]:
    """版本化审批出口：方案带版本 + 审批态；破硬约束、超授权额度或现金余量不足一律升 L4 经营委员会。"""
    triggers: List[str] = []
    if plan["status"] != "feasible":
        triggers.extend(plan["violations"])
    if plan["committed_budget"] > l4_budget_limit + 1e-9:
        triggers.append(f"budget_over_l4_limit:{plan['committed_budget']:.0f}>{l4_budget_limit:.0f}")
    if plan["cash_utilization"] > 1.0 - cash_headroom_min:
        triggers.append(f"cash_headroom_below:{plan['cash_utilization']:.2%}<{1.0 - cash_headroom_min:.2%}")
    if triggers:
        return {"scenario": scenario_label, "version": plan_version(scenario_label, plan),
                "approval_state": "pending_l4", "approver": "L4 经营委员会",
                "self_approve_ok": False, "triggers": triggers}
    return {"scenario": scenario_label, "version": plan_version(scenario_label, plan),
            "approval_state": "approved_agt001", "approver": "AGT-001（衡远）",
            "self_approve_ok": True, "triggers": []}


def run_demo():
    units = [
        PortfolioUnit("U1", "Amazon-US-喂养核心线", alpha=1200.0, beta=90.0, min_budget=40.0, max_budget=220.0, margin_rate=0.34),
        PortfolioUnit("U2", "独立站-月龄辅食复购线", alpha=750.0, beta=60.0, min_budget=20.0, max_budget=150.0, margin_rate=0.42),
        PortfolioUnit("U3", "新兴市场-欧洲站拓新线", alpha=520.0, beta=55.0, min_budget=15.0, max_budget=120.0, margin_rate=0.26),
        PortfolioUnit("U4", "B2B-区域母婴批发线", alpha=680.0, beta=80.0, min_budget=25.0, max_budget=160.0, margin_rate=0.22),
    ]
    # 逐期可动用现金（万元）：Q4 四周，回款集中在后半月，前两周现金紧
    cash_q4 = [45.0, 60.0, 140.0, 120.0]
    scenarios = [
        ("保利润情景", 260.0, 0.31),
        ("平衡增长情景", 340.0, 0.27),
        ("激进拓新情景", 420.0, 0.24),
    ]
    print("Portfolio & Channel Resource Allocation — 多情景比较")
    for label, budget, floor in scenarios:
        res = allocate_scenario(units, budget, floor, cash_q4, step=5.0)
        gate = review_gate(label, res, l4_budget_limit=300.0)
        print(f"  [{label}] 预算={budget:.0f}w | 已配={res['committed_budget']}w | 状态={res['status']} | "
              f"预计GMV={res['total_gmv']}w | 毛利={res['total_profit']}w ({res['blended_margin']:.1%} ≥ 底线{res['margin_floor']:.1%}) | "
              f"现金={res['cash_available']}w 占用{res['cash_utilization']:.1%} | 逐期投放={res['period_spend']}")
        print(f"      分配={res['allocations']} | 违约={res['violations']} | 版本={gate['version']} | 审批={gate['approval_state']}→{gate['approver']}")
        assert res["total_gmv"] > 0 and res["total_profit"] > 0
        assert res["cash_utilization"] <= 1.0

    # ── R38 fixture F1：底线抬到 0.45 后旧代码只降权照样出方案，新代码必须判不可行 ──
    tight = allocate_scenario(units, 340.0, 0.45, cash_q4, step=5.0)
    assert tight["status"] == "infeasible", tight["status"]
    assert tight["violations"][0].startswith("margin_below_floor"), tight["violations"]
    assert tight["blended_margin"] < 0.45
    print(f"  [F1 硬底线] 底线0.45 → {tight['status']} 实测毛利={tight['blended_margin']:.1%} 违约={tight['violations']}")

    # ── R38 fixture F2a：现金按周滚存，前松后紧 → 名义预算 340w 只能执行到现金兜得住的部分 ──
    lumpy = [50.0, 40.0, 30.0, 20.0]
    capped = allocate_scenario(units, 340.0, 0.20, lumpy, step=5.0)
    assert capped["status"] == "feasible", capped["status"]
    assert capped["unallocated_budget"] > 0.0, capped["unallocated_budget"]
    assert cumulative_cash_ok(capped["period_spend"], lumpy)
    assert sum(capped["period_spend"]) == capped["committed_budget"]
    print(f"  [F2a 名义≠可执行] 现金{sum(lumpy):.0f}w → 已配{capped['committed_budget']}w "
          f"未配{capped['unallocated_budget']}w 逐期投放={capped['period_spend']}")

    # ── R38 fixture F2b：现金总额兜不住各线最低维持预算 → 方案直接不可行（旧代码无此门）──
    starved = [15.0, 15.0, 15.0, 15.0]
    late = allocate_scenario(units, 340.0, 0.20, starved, step=5.0)
    assert late["status"] == "infeasible", late["status"]
    assert "cash_timing_breach" in late["violations"], late["violations"]
    print(f"  [F2b 现金硬缺] 四周各15w（合计60w<最低维持100w）→ {late['status']} 违约={late['violations']}")

    # ── R38 fixture F3：同一方案两次分配版本一致；改一档预算即换版本 ──
    base = allocate_scenario(units, 260.0, 0.31, cash_q4, step=5.0)
    again = allocate_scenario(units, 260.0, 0.31, cash_q4, step=5.0)
    bumped = allocate_scenario(units, 265.0, 0.31, cash_q4, step=5.0)
    v_base = plan_version("保利润情景", base)
    assert v_base == plan_version("保利润情景", again)
    assert v_base != plan_version("保利润情景", bumped), "预算变了版本必须变"
    print(f"  [F3 版本化] 同方案版本={v_base} | +5w 预算版本={plan_version('保利润情景', bumped)}")

    # ── R38 fixture F4：额度超 L4 上限 → 强制升经营委员会，不得自动执行 ──
    over = review_gate("激进拓新情景", base, l4_budget_limit=100.0)
    assert over["approval_state"] == "pending_l4", over
    assert over["self_approve_ok"] is False
    assert any(t.startswith("budget_over_l4_limit") for t in over["triggers"]), over["triggers"]
    print(f"  [F4 超限升级] 上限100w vs 已配{base['committed_budget']}w → {over['approval_state']} 触发={over['triggers']}")

    # ── R38 fixture F5：额度与余量都在门内 → AGT-001 自批；现金余量不足同样升 L4 ──
    ok_gate = review_gate("保利润情景", base, l4_budget_limit=300.0)
    assert ok_gate["approval_state"] == "approved_agt001", ok_gate
    assert ok_gate["self_approve_ok"] is True and ok_gate["triggers"] == []
    tight_cash = allocate_scenario(units, 365.0, 0.24, cash_q4, step=5.0)
    cash_gate = review_gate("平衡增长情景", tight_cash, l4_budget_limit=400.0)
    assert any(t.startswith("cash_headroom_below") for t in cash_gate["triggers"]), cash_gate["triggers"]
    assert cash_gate["approval_state"] == "pending_l4"
    print(f"  [F5 门内自批/现金余量门] {ok_gate['approval_state']} 占用={base['cash_utilization']:.1%} | "
          f"占用{tight_cash['cash_utilization']:.1%} → {cash_gate['approval_state']}")

    # ── R38 fixture F6：底线守卫必须逐步生效 —— 去掉守卫后贪心会把预算灌进高 alpha 低毛利的走量线，收尾跌破 0.32 ──
    sink_units = [
        PortfolioUnit("A", "走量低毛利线", alpha=900.0, beta=40.0, min_budget=20.0, max_budget=300.0, margin_rate=0.12),
        PortfolioUnit("B", "高毛利精品线", alpha=260.0, beta=45.0, min_budget=20.0, max_budget=200.0, margin_rate=0.62),
    ]
    guarded = allocate_scenario(sink_units, 200.0, 0.32, [90.0, 90.0, 90.0], step=5.0)
    assert guarded["status"] == "feasible", guarded["violations"]
    assert guarded["blended_margin"] >= 0.32, guarded["blended_margin"]
    assert guarded["allocations"] == {"A": 20.0, "B": 180.0}, guarded["allocations"]
    print(f"  [F6 逐步守线] 底线0.32 → {guarded['status']} 毛利={guarded['blended_margin']:.1%} "
          f"分配={guarded['allocations']} 已配={guarded['committed_budget']}w")

    # ── R38 fixture F7：起配就在线下 → 修复臂必须优先高毛利单元而非大边际 ──
    repair_units = [
        PortfolioUnit("C", "大盘低毛利线", alpha=300.0, beta=50.0, min_budget=30.0, max_budget=200.0, margin_rate=0.15),
        PortfolioUnit("D", "小盘高毛利线", alpha=120.0, beta=40.0, min_budget=20.0, max_budget=100.0, margin_rate=0.60),
    ]
    repaired = allocate_scenario(repair_units, 120.0, 0.33, [50.0, 50.0, 50.0], step=5.0)
    assert repaired["status"] == "feasible", repaired["violations"]
    assert repaired["allocations"] == {"C": 30.0, "D": 90.0}, repaired["allocations"]
    assert repaired["blended_margin"] >= 0.33, repaired["blended_margin"]
    print(f"  [F7 达线修复] 起配毛利线下 → {repaired['status']} 分配={repaired['allocations']} "
          f"毛利={repaired['blended_margin']:.1%}")

    print("[✓] Portfolio & Channel Resource Allocation 测试通过")


if __name__ == "__main__":
    run_demo()
```

### R38 补强复跑记录（U-9 · 席位 `AGT-001`）

- **抽取方式**：卡内 ③ 代码块原文抽出存 `tmp/scratch/r38-u9/card-extract.py`（目录名带本项 id 后缀防并行覆写），与卡内代码逐字节一致（`diff` 空输出）；Python 3.12.13。
- **哈希口径如实写**：批次命令 `python3 -I -W error` 三跑，另做真定盐组 `PYTHONHASHSEED=1/7/42 python3 -S -W error` 各一跑。实测 CPython 3.12.13 上 `-X hashseed=N` 与 `-X hash_seed=N` **都不是**哈希种子开关：未知 `-X` 键被静默接受，只落进 `sys._xoptions`（`python3 -I -X hash_seed=7 -c "import sys;print(sys._xoptions)"` → `{'hash_seed': '7'}`），字符串哈希仍每进程随机化，两个写法都钉不住种子。唯一能钉盐的是环境变量 `PYTHONHASHSEED=N`，且必须去掉 `-I`（`-I` 隐含 `-E`，会把环境变量连同 `PYTHONHASHSEED` 一起屏蔽）改用 `-S`（跳过 site、保留 env）。代码输出无 `set` 迭代、无内建 `hash()`，版本号用 `hashlib.sha1` 内容指纹（与进程种子无关），分配序全靠 list 与插入序 dict，故输出与哈希盐无关，而非「三颗种子一致」。
- **六跑结果**：随机盐组（`-I -W error`）三跑 + 真定盐组（`PYTHONHASHSEED=1/7/42 python3 -S -W error`）三跑共六次，退出码全 `0`；stderr 六段全 0 字节（`-W error` 下无告警）；stdout MD5 六次均为 `61bce410a4f8861deb796d429db7cb0b`（两组逐字节一致）；末行均为 `[✓] Portfolio & Channel Resource Allocation 测试通过`。原卡主循环的四条产品线参数、三套情景（保利润 / 平衡增长 / 激进拓新）与原有 `total_gmv`/`total_profit` 断言均保留，只在打印行补上已配额度、可行状态、现金占用与版本字段，并在其后追加 F1–F7 补强样例。
- **分支咬住说明（变异测试 10 个变异体全杀、0 存活）**：① 把底线守卫还原成旧软权重（删 `if margin + 1e-12 < margin_floor: continue`）→ F6 掉到 0.3070、F7 掉到 0.3290，双双 `infeasible`（即新代码不再"降权照样出方案"，且两条 fixture 独立钉住同一守卫）；② `cumulative_cash_ok` 恒真 → F2b 失败；③ 删 `budget_over_l4_limit` 触发 → F4 失败；④ 删 `cash_headroom_below` 触发 → F5 失败；⑤ 修复臂 `score = margin` 换成边际排序 → F6 变 `{'A':140,'B':60}`、F7 变 `{'C':85,'D':35}`（贪心把预算灌进高 alpha 低毛利线，毛利 0.2075 / 0.2529 永远达不到线），两条均失败；⑥ `status` 只看毛利不看现金 → F2b 失败；⑦ 版本号丢掉 `allocations` → F3 失败（改预算不换版本）；⑧ 最低维持预算排布不检查现金 → F2b 失败；⑨ 违规清单不写入 → F1 失败；⑩ 把 `pending_l4` 分支的 `self_approve_ok` 误标为 `True`（超限方案被当成可自批）→ F4 失败。字段原名 `auto_executable`，因与本卡「不得自动改写财务预算系统额度」红线读起来冲突，改名 `self_approve_ok`（权限归 `AGT-001`，不等于对预算系统写回）。
- **新旧对照实测**：取 `git show HEAD:` 的原 ③ 代码单跑（同产品线参数、预算 340w、底线 0.45）→ 旧实现输出 `blended_margin=0.3276` 且返回值里没有 `status`/`violations` 任何违约字段；新实现同输入判 `infeasible`。这是本项补强真正改变的行为，不是重构。
- **fixture 口径**：`cash_q4 = [45, 60, 140, 120]` 周度可动用现金、`l4_budget_limit=300w`、现金安全垫 5% 均为教学/业务假设；四条产品线的 `alpha/beta` 沿用原卡数值，F6/F7 的 A/B/C/D 四条线是为本项断言专门构造的教学样例，均非论文 `arXiv:2309.02669` 或生产系统测量值。
- **未覆盖**：真实回款曲线是按渠道账期与平台放款周期分布的，本卡用「逐期定额 + 累计滚存」近似，未建模单期内多方案并发抢现金（需外部锁/事务，跨进程一致性走 [[Skill-Return-Refund-Idempotent-Budget-Gate]] 同套业务键幂等）；`version` 只做内容指纹、不含审批历史链，历史留痕走 [[Skill-Decision-Audit-Trail-Ontology]]；响应曲线参数仍由历史拟合给定，未按 [[Skill-Geo-Incrementality-DML]] 换成实测增量。

---

## ④ 技能关联

- **上游输入**：[[Skill-Cross-Border-Cash-Flow-Forecasting]]（提供季度可用现金池与回款约束）
- **现金时序上游（R38）**：[[Skill-Operating-Cash-Flow-Forecast]]（`cash_by_period` 逐期可动用现金取该卡的期末可动用余额口径，非销售额）
- **协同岗位**：`AGT-001`（衡远，决策情景输出）↔ `AGT-040`（清账，毛利校准）↔ `AGT-023/024/025`（渠道容量上报）
- **下游联动**：[[Skill-Strategic-OKR-Causal-Decomposition]]（预算锁定后拆解至各渠道月度指标）
- **延伸优化**：[[Skill-Geo-Incrementality-DML]]（用实测增量 ROAS 替代平台归因响应曲线）
- **同门硬约束（R38）**：[[Skill-Cash-Runway-Resource-Constraint-Stress-Model]]（现金跑道约束压力测试，那张卡判「撑多久」，本卡判「这笔预算按周排得下吗」）
- **审批留痕（R38）**：[[Skill-Decision-Audit-Trail-Ontology]]（`version` + `approval_state` 是决策审计的对象，超限升级要在本体上留下触发条件）

---

## ⑤ 商业价值评估

- **适用优先级**：`SP-02` 零主卡硬缺口首卡，直接补全 `AGT-001` 核心情景模拟能力。
- **预期价值**：通过边际饱和对齐避免成熟渠道无效加投，使跨渠道预算切换具备可量化边际收益依据。
- **实施难度**：⭐⭐⭐☆☆（需整合各渠道历史投入-毛利时间序列拟合响应参数）。
- **R38 补强价值**：底线由软权重转硬约束后，情景表的每一行都是「真能执行的方案」而非「偏好排序后的数字」。按 F1 口径实测（同四条产品线、同 340w 预算）：旧实现把毛利红线抬到 0.45 时仍照常输出方案、组合毛利只有 **32.76%**（差 12.2 个百分点且不带任何违约标记），新实现判 `infeasible` 并在 `violations[]` 里写出 `margin_below_floor` —— 差别不在能不能达到线（两边都达不到），而在于旧实现把不可行方案当成可用选项送进 `MGT` 决策会。版本指纹 + `pending_l4` 进一步让超限方案在流程上无法被静默自批，审批可追溯到具体分配版本。
