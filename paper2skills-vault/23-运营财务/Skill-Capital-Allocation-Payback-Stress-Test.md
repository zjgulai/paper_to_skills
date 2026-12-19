---
title: Capital Allocation Payback Stress Test — 新品与新市场资本开支回收期压力测试
doc_type: knowledge
module: 23-运营财务
topic: capital-allocation-payback-stress-test
status: stable
created: 2026-12-01
updated: 2026-12-18
owner: self
source: arxiv:2609.03552
roadmap_phase: phase4
expert_seats: ["AGT-001", "AGT-041"]
---

# Skill Card: Capital Allocation Payback Stress Test — 资本开支回收期压力测试

> **论文**：An Entropic Factor Model for Robust Portfolio Replication (2026)
> **arXiv**：2609.03552 | **桥梁**: 23-运营财务 ↔ 04-供应链 ↔ 06-增长模型 | **类型**: 鲁棒压力测试
> **核心价值**：在新品开模、海外仓备货或新市场冷启动立项前，对“销量达成率、退货率、海运运费与汇兑波动”施加最坏情景（Entropic/Worst-Case）联合冲击，测算真实回本周期（Payback Period）与最大现金流回撤，补厚 `SP-04` 并支撑 `AGT-001`（衡远）。

---

## ① 算法原理

### 核心思想

常规立项测算只看“中性预期”，忽略了跨境电商中**退货率上升 + 广告 CPC 涨价 + 备货周转拉长**往往同时发生（尾部相关性）：

```
情景矩阵 (Base / Moderate_Stress / Severe_Tail_Stress):
  在每期净现金流 CF_t = Sales_t * (1 - Return_t) * GrossMargin - AdSpend_t - FixedCost_t 上施加压力因子
  计算:
    1. 累计现金流首次转正月份 (Payback_Months)
    2. 最低累计现金谷底 (Max_Cash_Drawdown)
    3. 鲁棒放行门禁: 若 Severe_Tail 下回撤突破安全现金垫 → 标记 STRESS_FAIL_STAGE_GATE
```

### R38 补强（U-15）：GO/NO-GO 从硬布尔解成「参数后验下的条件集合」

上面第 3 行原本是**单点 + 单布尔**：三档情景点是拍出来的三个数，判据是「Severe_Tail 那一点破不破现金垫」，换个安全垫口径就得改代码。补强后拆成三层：

1. **参数后验**：销量达成率 `a` 与毛利冲击 `Δm` 各由「先验 + 试销周度实测」做正态共轭更新得到后验 `(μ, σ)`（`conjugate_posterior`）。无观测时退回先验——没有数据就不假装有信息。
2. **尾部同向情景网格**：`a` 与 `Δm` 按同一分位 `q` 配对（comonotonic，ρ=1 的最坏耦合），产出 `cells` 个等权情景取代三个硬编码点。取 ρ=1 是保守假设而非拟合结果——本卡的核心命题正是「退货率上升 + CPC 涨价 + 周转拉长同时发生」。
3. **条件集合**：门禁不再是 `PASS/FAIL`，而是一组 `(metric, comparator, threshold, kind)` 条件。`hard` 违反即 `NO_GO`；`soft` 违反降为 `CONDITIONAL_GO`，且未过项**直接转成放款释放条件与回滚触发器**（`evaluate_go_nogo`）。原 `STRESS_FAIL_STAGE_GATE` 变成集合里的 `C2_CASH_TROUGH_P05_WITHIN_CUSHION`，判据由点值改为「悲观 5% 分位现金谷底」，安全垫与分位水平都是入参。

三态而非两态是重点：`CONDITIONAL_GO` 的含义是**可以给第一笔、不能给整笔**。它把压测结论变成可执行的分阶段放款条件，而不是把一个模糊的「失败」踢回给管理层重做。

---

## ② 母婴出海应用场景

### 场景：新款智能温奶器/安全座椅开模与首单备货立项压测（`SP-04`）

**业务痛点**：新品立项投入模具费 + 首批 MOQ 备货 + 认证费共 80 万元，乐观预计 5 个月回本；一旦遇到欧洲认证延期 2 个月或首批退货率高出 4 个百分点，现金流峰值占用会翻倍并挤占旺季主线备货资金。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 经营目标与资源统筹），协同 `AGT-040`（清账，现金流口径）、`AGT-041`（守金 · 经营财务与资金，R38 补强席位，接走划拨建议包并发起放款申请）。
- **不越权红线（L4 人工门控）**：**压力测试仅输出下行风险边界与分阶段里程碑止损建议；重大资本开支立项与项目撤出必须由 `MGT` 管理层裁定**。
- **建议包 ≠ 许可（R38 / U-15）**：本卡只**出包**，出包不等于钱能动。`build_allocation_pack()` 产出的划拨建议包必须交 [[Skill-Least-Privilege-Action-Authorization-Gate]] 按最小权限判定放行；`approver.seat` 必须落在该卡审批白名单内，本卡涉及的席位（含 `AGT-041`）**无权自批自己出的包**。

### 场景补强（R38 / U-15）：压测结论落成一张可被授权门消费的划拨建议包（`SP-04` / `AGT-041`）

**业务痛点**：压测算完只留一句「Severe_Tail 下回撤击穿安全垫」，`AGT-041` 拿去申请拨款时，管理层追问的四件事没有一件有结构化答案——**钱从哪个池子出、到哪个项目、按什么里程碑给、出事了怎么收回来**。答案散在会议纪要里，事后无法归因；同一份立项材料被两个 Agent 各申请一次就是双花，没有幂等键拦不住。

**补强产出**：`build_allocation_pack()` 把门禁结论固化成六字段划拨建议包 —— `amount`（划拨额度）/ `source`（来源池与币种）/ `destination`（去向项目或 SKU 批次）/ `conditions`（释放条件，取自 ① 条件集合的 soft 未过项）/ `approver`（审批席位与层级，额度超 `mgt_approval_floor` 强制升 `MGT`）/ `rollback_point`（回滚点，必须绑到具体 `trigger_cid`，不允许写自由文本）。另带 W2-09 幂等键 `effect_id = sha256(pack_id|action)[:12]`。

**本例数值（fixture F1–F3）**：EU 温奶器总额 80 万只申请首段 **32 万元**；试销 3 周达成率均值 0.96、4 周毛利冲击均值 −2.5pct，共轭后后验 `a=(0.9204, 0.0600)`、`Δm=(−0.0320, 0.0212)`；21 格情景网格得 `payback_p50=8 / cash_trough_p05=−80.0 / ending_cash_p05=−24.29 / payback_support=0.619` → 三条 hard 全过（`C3` 余量仅 0.119，勉强过线）、soft `C4` 未过 → **`CONDITIONAL_GO`**，`C4` 同时成为回滚触发器：里程碑复跑仍不达标即冻结未释放额度并召回未发货 PO。对照实验：把现金垫从 −95 收紧到 −70，`C2` 立刻违反 → `NO_GO` 且不出包（F4）——阈值确实是入参，不是焊死的布尔。

---

## ③ 代码模板

```python
"""
Capital Allocation Payback Stress Test
多因子联合冲击下的项目回本周期与最大现金流回撤测算
"""
import hashlib
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, List


@dataclass(frozen=True)
class CapexProject:
    name: str
    upfront_capex: float
    monthly_base_rev: float
    gross_margin: float
    monthly_opex: float


def simulate_stress(p: CapexProject, rev_mult: float, margin_shift: float, months: int = 12) -> Dict[str, object]:
    cum_cf = -p.upfront_capex
    min_cf = cum_cf
    payback_month = None
    eff_margin = max(0.05, p.gross_margin + margin_shift)
    for m in range(1, months + 1):
        net_cf = p.monthly_base_rev * rev_mult * eff_margin - p.monthly_opex
        cum_cf += net_cf
        min_cf = min(min_cf, cum_cf)
        if payback_month is None and cum_cf >= 0:
            payback_month = m
    return {
        "payback_month": payback_month,
        "max_drawdown": round(min_cf, 2),
        "ending_cf_12m": round(cum_cf, 2),
    }


# ---- R38 补强（U-15）：参数后验 → GO/NO-GO 条件集合 → 划拨建议包 ----------------

_ND = NormalDist()

# W2-09 幂等键，与 [[Skill-Idempotent-Outbox-Connector-Receipt-Adapter]] ③ 同一实现（协议必须逐字一致）
def effect_id(task_id: str, action: str) -> str:
    return "E-" + hashlib.sha256((task_id + "|" + action).encode()).hexdigest()[:12]


def conjugate_posterior(prior_mu: float, prior_sd: float, pilot: List[float],
                        obs_sd: float) -> tuple:
    """正态-正态共轭后验。pilot 为空时退回先验——没有观测就不假装有信息。"""
    if prior_sd <= 0 or obs_sd <= 0:
        raise ValueError("prior_sd 与 obs_sd 必须为正")
    if not pilot:
        return (prior_mu, prior_sd)
    prec_p = 1.0 / (prior_sd * prior_sd)
    prec_d = len(pilot) / (obs_sd * obs_sd)
    post_var = 1.0 / (prec_p + prec_d)
    post_mu = (prior_mu * prec_p + (sum(pilot) / len(pilot)) * prec_d) * post_var
    return (round(post_mu, 6), round(math.sqrt(post_var), 6))


def comonotonic_stress_grid(p: CapexProject, post_att: tuple, post_marg: tuple,
                            months: int = 12, cells: int = 21) -> List[Dict[str, object]]:
    """把「销量达成率」与「毛利冲击」按同一分位配对（尾部同向 ρ=1 的保守耦合），
    产出 cells 个等权情景，取代原先三个硬编码情景点。
    shortcut: 尾部同向即最坏耦合，未拟合真实 copula；有足够周度成对观测后再换拟合依赖。"""
    if cells < 3:
        raise ValueError("cells 至少 3，否则分位数无意义")
    rows = []
    for i in range(cells):
        z = _ND.inv_cdf((i + 0.5) / cells)
        att = post_att[0] + post_att[1] * z
        msh = post_marg[0] + post_marg[1] * z
        rows.append({"q": round((i + 0.5) / cells, 4), "attainment": round(att, 4),
                     "margin_shift": round(msh, 4), **simulate_stress(p, att, msh, months)})
    return rows


def _quantile(sorted_vals: List[float], level: float) -> float:
    """等权分位网格的经验分位数：取第 ceil(level*cells) 个序统计量（含等号边界）。"""
    idx = math.ceil(level * len(sorted_vals)) - 1
    return sorted_vals[min(len(sorted_vals) - 1, max(0, idx))]


def stress_posterior_stats(rows: List[Dict[str, object]], months: int,
                           cap_months: float) -> Dict[str, float]:
    """由情景网格聚合出条件集合要用的后验统计量。payback 未达成记 months+1（截尾而非丢弃）。"""
    pb = sorted((months + 1) if r["payback_month"] is None else r["payback_month"] for r in rows)
    trough = sorted(r["max_drawdown"] for r in rows)      # 负数，越小越坏
    ending = sorted(r["ending_cf_12m"] for r in rows)
    return {
        "payback_p50": _quantile(pb, 0.50),
        "cash_trough_p05": _quantile(trough, 0.05),
        "ending_cash_p05": _quantile(ending, 0.05),
        "payback_support": round(sum(1 for v in pb if v <= cap_months) / len(pb), 4),
    }


@dataclass(frozen=True)
class GoNoGoCondition:
    cid: str
    kind: str          # hard → 违反即 NO_GO；soft → 违反降级 CONDITIONAL_GO 并转为放款释放条件
    label: str
    metric: str
    comparator: str    # "<=" | ">="
    threshold: float
    remedy: str


# 阈值全部是入参化的条件，不是散在 if 里的常量：改门禁只改这张表
DEFAULT_GO_NOGO_SET = (
    GoNoGoCondition("C1_PAYBACK_MEDIAN_WITHIN_CAP", "hard", "回本周期中位数不超过上限",
                    "payback_p50", "<=", 9.0, "首段只覆盖模具与认证，备货段等回本证据"),
    GoNoGoCondition("C2_CASH_TROUGH_P05_WITHIN_CUSHION", "hard",
                    "悲观分位现金谷底不击穿现金安全垫（替代 STRESS_FAIL_STAGE_GATE 硬布尔）",
                    "cash_trough_p05", ">=", -95.0, "追加现金垫或压缩首单 MOQ"),
    GoNoGoCondition("C3_PAYBACK_SUPPORT_RATIO", "hard", "能在上限内回本的情景占比不低于下限",
                    "payback_support", ">=", 0.50, "改毛利结构或降低月固定支出"),
    GoNoGoCondition("C4_ENDING_CASH_P05_NONNEG", "soft", "悲观分位 12 个月期末现金不为负",
                    "ending_cash_p05", ">=", 0.0, "第二笔划拨改为里程碑释放，未达标即冻结剩余额度"),
)


def evaluate_go_nogo(stats: Dict[str, float],
                     conditions=DEFAULT_GO_NOGO_SET) -> Dict[str, object]:
    """条件集合求值：全部 hard 通过才 GO，soft 未过降为 CONDITIONAL_GO 并把未过项交给下游做回滚触发。"""
    results, hard_fail, release = [], [], []
    for c in conditions:
        if c.metric not in stats:
            raise KeyError(f"条件 {c.cid} 引用了未产出的统计量 {c.metric}")
        if c.comparator not in ("<=", ">="):
            raise ValueError(f"条件 {c.cid} 的比较符 {c.comparator} 未实现")
        v = stats[c.metric]
        passed = v <= c.threshold if c.comparator == "<=" else v >= c.threshold
        results.append({"cid": c.cid, "kind": c.kind, "label": c.label, "metric": c.metric,
                        "value": v, "comparator": c.comparator, "threshold": c.threshold,
                        "passed": passed,
                        "signed_slack": round(v - c.threshold, 4)})  # "<=" 为负即安全，">=" 为正即安全
        if not passed:
            (hard_fail if c.kind == "hard" else release).append(c.cid)
    decision = "NO_GO" if hard_fail else ("CONDITIONAL_GO" if release else "GO")
    return {"decision": decision, "conditions": results, "hard_fail": hard_fail,
            "release_conditions": release, "posterior": stats}


def _rollback_from_gate(gate: Dict[str, object], owner_seat: str) -> Dict[str, object]:
    """回滚点必须绑到具体条件 id：优先挂 soft 未过项；全过则挂余量最小的那条，保证回滚点恒有活触发器。"""
    cands = [c for c in gate["conditions"] if c["cid"] in gate["release_conditions"]]
    if not cands:
        cands = [min(gate["conditions"], key=lambda c: abs(c["signed_slack"]))]
    trig = cands[0]
    return {"trigger_cid": trig["cid"], "monitored_metric": trig["metric"],
            "breach_comparator": trig["comparator"], "breach_threshold": trig["threshold"],
            "value_at_issue": trig["value"],
            "action": "freeze_unreleased_tranche_and_recall_unshipped_po",
            "owner_seat": owner_seat,
            "recheck": "每个放款里程碑前重跑本条件集合"}


REQUIRED_PACK_FIELDS = ("pack_id", "tranche_action", "amount", "source", "destination", "scope", "conditions",
                        "approver", "rollback_point", "gate_decision", "condition_set_version",
                        "effect_id")


def validate_pack_fields(pack: Dict[str, object]) -> List[str]:
    """建议包结构校验：必填字段任一为空/缺失即返回缺失清单（空清单 = 结构完整）。"""
    return [f for f in REQUIRED_PACK_FIELDS if pack.get(f) in (None, "", [], {})]


def build_allocation_pack(project_name: str, pack_id: str, tranche_action: str, amount: float,
                          source: str, destination: str, scope: str, approver_seat: str,
                          mgt_approval_floor: float, gate: Dict[str, object],
                          rollback_owner: str = "AGT-041") -> Dict[str, object]:
    """划拨建议包字段模板：额度 / 来源 / 去向 / 条件 / 审批人 / 回滚点（+ W2-09 幂等键）。
    本函数只出「建议包」，授权由 [[Skill-Least-Privilege-Action-Authorization-Gate]] 判定。"""
    if amount <= 0:
        raise ValueError("划拨额度必须为正")
    if gate["decision"] == "NO_GO":
        return {"status": "BLOCKED_BY_GATE", "blocked_by": gate["hard_fail"], "pack": None,
                "project": project_name}
    pack = {
        "pack_id": pack_id,
        "tranche_action": tranche_action,           # 幂等键的另一半：授权侧必须能重算 effect_id
        "project": project_name,
        "amount": amount,                       # 划拨额度（万元）
        "source": source,                       # 来源：预算池 / 币种
        "destination": destination,             # 去向：项目或 SKU 批次
        "scope": scope,                         # 授权作用域，交给授权门做作用域匹配
        "conditions": [{"cid": c["cid"], "metric": c["metric"], "comparator": c["comparator"],
                        "threshold": c["threshold"],
                        "value_at_issue": c["value"],
                        "release_required": c["cid"] in gate["release_conditions"]}
                       for c in gate["conditions"]],
        "approver": {"seat": approver_seat,
                     "tier": "MGT" if amount > mgt_approval_floor else "AGT",
                     "token_required": amount > mgt_approval_floor},
        "rollback_point": _rollback_from_gate(gate, rollback_owner),
        "gate_decision": gate["decision"],
        "posterior_basis": gate["posterior"],
        "condition_set_version": "r38u15-v1",
        "effect_id": effect_id(pack_id, tranche_action),
    }
    missing = validate_pack_fields(pack)
    if missing:
        return {"status": "INCOMPLETE_PACK", "missing": missing, "pack": None,
                "project": project_name}
    return {"status": "ISSUED", "pack": pack}


def run_demo():
    proj = CapexProject("智能便携温奶器_EU", upfront_capex=80.0, monthly_base_rev=95.0, gross_margin=0.40, monthly_opex=22.0)
    scenarios = [
        ("Base", 1.00, 0.00),
        ("Moderate_Stress", 0.85, -0.04),
        ("Severe_Tail", 0.70, -0.07),
    ]
    print("Capital Allocation Payback Stress Test — 资本开支压力测试")
    out = {}
    for label, rm, ms in scenarios:
        res = simulate_stress(proj, rm, ms)
        out[label] = res
        print(f"  [{label}] -> {res}")
    assert out["Base"]["payback_month"] is not None
    assert out["Severe_Tail"]["ending_cf_12m"] < out["Base"]["ending_cf_12m"]

    # ---- R38 / U-15 补强样例 -------------------------------------------------
    # F1：后验由「先验 + 试销周度实测」共轭更新，不是拍一个点
    post_att = conjugate_posterior(0.85, 0.10, [0.94, 0.99, 0.95], 0.13)
    post_marg = conjugate_posterior(-0.05, 0.04, [-0.02, -0.04, -0.03, -0.01], 0.05)
    assert post_att == (0.920362, 0.060028), post_att
    assert post_marg == (-0.032022, 0.0212), post_marg
    assert post_att[1] < 0.10 and post_marg[1] < 0.04     # 有观测 → 后验必须比先验收窄

    # F2：条件集合判定 —— 三条 hard 过、一条 soft 不过 → CONDITIONAL_GO（不是硬布尔 PASS/FAIL）
    rows = comonotonic_stress_grid(proj, post_att, post_marg, 12, 21)
    assert len(rows) == 21 and rows[0]["q"] < rows[-1]["q"] and rows[0]["attainment"] < rows[-1]["attainment"]
    stats = stress_posterior_stats(rows, 12, 9.0)
    assert stats == {"payback_p50": 8, "cash_trough_p05": -80.0,
                     "ending_cash_p05": -24.29, "payback_support": 0.619}, stats
    gate = evaluate_go_nogo(stats)
    assert gate["decision"] == "CONDITIONAL_GO", gate["decision"]
    assert gate["hard_fail"] == [] and gate["release_conditions"] == ["C4_ENDING_CASH_P05_NONNEG"]
    c3 = next(c for c in gate["conditions"] if c["cid"] == "C3_PAYBACK_SUPPORT_RATIO")
    assert 0.10 < c3["signed_slack"] < 0.13, c3        # 支撑率只是勉强过线，余量最小

    # F3：划拨建议包六字段齐全 + W2-09 幂等键稳定
    issued = build_allocation_pack(proj.name, "AP-EU-WARMER-T1", "release_tranche_1", 32.0,
                                   "CAPEX_POOL_2026Q1_CNY", "PRJ-EU-WARMER-01",
                                   "capex_tranche_release", "MGT-001", 25.0, gate)
    assert issued["status"] == "ISSUED", issued
    pack = issued["pack"]
    assert set(REQUIRED_PACK_FIELDS).issubset(set(pack))
    assert pack["amount"] == 32.0 and pack["source"] == "CAPEX_POOL_2026Q1_CNY"
    assert pack["effect_id"] == effect_id(pack["pack_id"], pack["tranche_action"])  # 授权侧重算依据
    assert pack["destination"] == "PRJ-EU-WARMER-01"
    assert pack["approver"] == {"seat": "MGT-001", "tier": "MGT", "token_required": True}
    assert pack["rollback_point"]["trigger_cid"] == "C4_ENDING_CASH_P05_NONNEG"
    assert pack["rollback_point"]["action"] == "freeze_unreleased_tranche_and_recall_unshipped_po"
    assert pack["effect_id"] == "E-" + hashlib.sha256(
        b"AP-EU-WARMER-T1|release_tranche_1").hexdigest()[:12], pack["effect_id"]
    assert effect_id("AP-EU-WARMER-T1", "release_tranche_1") == pack["effect_id"]   # 同包重发同键
    assert len(pack["conditions"]) == 4
    assert [c["cid"] for c in pack["conditions"] if c["release_required"]] == ["C4_ENDING_CASH_P05_NONNEG"]

    # F4：门槛整体收紧（安全垫从 -95 收到 -70）→ hard 违反 → NO_GO 且不出包
    tight = tuple(GoNoGoCondition(c.cid, c.kind, c.label, c.metric, c.comparator,
                                  -70.0 if c.cid == "C2_CASH_TROUGH_P05_WITHIN_CUSHION" else c.threshold,
                                  c.remedy) for c in DEFAULT_GO_NOGO_SET)
    gate_tight = evaluate_go_nogo(stats, tight)
    assert gate_tight["decision"] == "NO_GO"
    assert gate_tight["hard_fail"] == ["C2_CASH_TROUGH_P05_WITHIN_CUSHION"]
    assert build_allocation_pack(proj.name, "AP-X", "a", 32.0, "S", "D", "capex_tranche_release",
                                 "MGT-001", 25.0, gate_tight)["status"] == "BLOCKED_BY_GATE"

    # F5：全 soft 也过 → GO，此时回滚点退挂余量最小的 hard 项（回滚点不允许为空）
    loose_stats = dict(stats, ending_cash_p05=12.0)
    gate_go = evaluate_go_nogo(loose_stats)
    assert gate_go["decision"] == "GO" and gate_go["release_conditions"] == []
    pack_go = build_allocation_pack(proj.name, "AP-GO-T1", "release_tranche_1", 20.0, "S1", "D1",
                                    "capex_tranche_release", "AGT-041", 25.0, gate_go)["pack"]
    assert pack_go["approver"]["tier"] == "AGT" and pack_go["approver"]["token_required"] is False
    assert pack_go["rollback_point"]["trigger_cid"] == "C3_PAYBACK_SUPPORT_RATIO"
    assert pack_go["rollback_point"]["monitored_metric"] == "payback_support"

    # F6：字段缺失必须拦住（回滚点被人为抹掉 → INCOMPLETE_PACK，不允许静默出包）
    broken = dict(pack)
    broken["rollback_point"] = {}
    assert validate_pack_fields(broken) == ["rollback_point"]
    assert validate_pack_fields(pack) == []

    print(f"  [R38/U-15] posterior={post_att}/{post_marg} decision={gate['decision']} "
          f"release={gate['release_conditions']} rollback->{pack['rollback_point']['trigger_cid']} "
          f"effect={pack['effect_id']}")
    print("[✓] Capital Allocation Payback Stress Test 测试通过")


if __name__ == "__main__":
    run_demo()
```


### R38 / U-15 最小 fixture（输入 → 期望输出，全部 assert 兜底）

| # | 输入 | 期望输出 | 钉住的分支 |
|---|------|----------|-----------|
| F1 | `conjugate_posterior(0.85, 0.10, [0.94, 0.99, 0.95], 0.13)`<br>`conjugate_posterior(-0.05, 0.04, [-0.02,-0.04,-0.03,-0.01], 0.05)` | `(0.920362, 0.060028)`<br>`(-0.032022, 0.0212)` | 有实测 → 后验 σ 必须**窄于**先验 σ；共轭权重算错即红 |
| F2 | 上述后验 + `cells=21` + `cap_months=9` 的 `stress_posterior_stats` | `payback_p50=8` / `cash_trough_p05=-80.0` / `ending_cash_p05=-24.29` / `payback_support=0.619` → `decision="CONDITIONAL_GO"`，`release_conditions=["C4_ENDING_CASH_P05_NONNEG"]`，`C3` 余量 0.119 | 三态判定（非硬布尔）；未回本情景按 `months+1` 截尾；分位数取 `ceil(level*cells)` 的序统计量 |
| F3 | `build_allocation_pack(..., pack_id="AP-EU-WARMER-T1", action="release_tranche_1", amount=32.0, floor=25.0, approver="MGT-001")` | `status="ISSUED"`；六字段齐全；`approver={"seat":"MGT-001","tier":"MGT","token_required":True}`；`rollback_point.trigger_cid="C4_ENDING_CASH_P05_NONNEG"`；`effect_id="E-b2424e949a9c"` | 额度超 `mgt_approval_floor` 才升 MGT；回滚点绑 soft 未过项；W2-09 键只由 `pack_id|action` 决定（同包重发同键） |
| F4 | 同 F2 但把 `C2` 安全垫从 `-95.0` 收紧到 `-70.0` | `decision="NO_GO"`，`hard_fail=["C2_CASH_TROUGH_P05_WITHIN_CUSHION"]`，`build_allocation_pack → status="BLOCKED_BY_GATE"` 且 `pack=None` | hard 违反必须否决且**不出包**；阈值是入参不是常量 |
| F5 | `ending_cash_p05` 改为 `12.0`（soft 也过）、`amount=20.0 < floor` | `decision="GO"`，`release_conditions=[]`，`approver.tier="AGT"`、`token_required=False`，`rollback_point.trigger_cid="C3_PAYBACK_SUPPORT_RATIO"` | 无 soft 未过项时回滚点退挂**余量最小**的 hard 项——回滚点不允许为空 |
| F6 | F3 的包，手工把 `rollback_point` 置为 `{}` | `validate_pack_fields(broken) == ["rollback_point"]`；完整包返回 `[]` | 字段缺失必须被检出（走的是 `build_allocation_pack` 同一函数，不是 fixture 里另写一遍） |

### R38 补强复跑记录（U-15 · 席位 `AGT-041` · 2026-12-18）

- **抽取方式**：③ 代码块原样抽出存 `tmp/scratch/r38-u15/card-capital-allocation-payback-stress-u15.py`（文件名带本项 id 后缀防并行覆写；tmp 产物不入库，③ 是代码真值），与卡内代码块 `diff` 空输出；Python 3.12.13。原卡的 `CapexProject` / `simulate_stress` / 三情景主循环与两条原有断言**逐行未动**（对 `git show HEAD:` 抽取的原 ③ 做 diff，删除行数 0），补强全部以新增函数与 F1–F6 追加。
- **哈希口径如实写**：批次命令 `python3 -I -W error`（原记的 `-X hashseed=<1|7|42>` 不起作用）三跑退出码全 `0`、stderr 三段全 0 字节（`-W error` 下无告警）、stdout MD5 三跑均为 `2722a8d4c817f1623616dfafd547d261`、末行均为 `[✓] Capital Allocation Payback Stress Test 测试通过`。**`-X hashseed=N` 不是 CPython 的哈希种子开关**：本机 3.12.13 实测 `python3 -I -X hashseed=7 -c "import sys;print(sys._xoptions)"` → `{'hashseed': '7'}`，未知 `-X` 键被静默接受进 `_xoptions`，字符串哈希仍每进程随机化——这三跑实际跑在**随机盐**下。原先补做的那组 `-X hash_seed=<1|7|42>` 同样钉不住：`-X hash_seed=` 也不被 3.12 识别、只落进 `sys._xoptions`（实测 `-X hash_seed=7` 三跑 `hash("abc")` 得三个不同值），两组 MD5 同值只说明输出与盐无关。真定盐写法是去掉 `-I` 改用 `-S`——`-I` 已隐含 `-E`（屏蔽环境变量并把脚本目录移出 `sys.path`），`-S` 只跳 site、保留环境变量：`PYTHONHASHSEED=1/7/42 python3 -S -W error` 三跑 MD5 仍是 `2722a8d4c817f1623616dfafd547d261`，与随机盐三跑逐字节一致，`PYTHONHASHSEED=1 python3 -W error` 亦同值。结论口径是**输出与哈希盐无关**，不是「三颗种子一致」。稳定原因是本卡 ③ 不用内建 `hash()`、不遍历 `set`（网格按 `range(cells)` 生成、统计量全部 `sorted(...)`、条件表 `DEFAULT_GO_NOGO_SET` 是 tuple，`set(...)` 只出现在 `issubset` 成员比较），幂等键用 `hashlib.sha256`（与进程种子无关）。
- **分支咬住（变异测试 14 体全杀、0 存活，脚本 `tmp/scratch/r38-u15/mutants-u15-a.py`）**：M1 回滚点写死 `C1` → F3 杀；M2 hard 违反不否决（去掉 `NO_GO` 分支）→ F2/F4 杀；M3 未回本情景不截尾而是丢弃 → F2 统计量变、杀；M4 分位数 off-by-one（`ceil(level*n)` 不减 1）→ F2 杀；M5 比较符方向反 → F2 杀；M6 尾部改反向配对（`-post_marg[1]*z`，即 ρ=−1）→ F2 统计量变、杀；M7 字段校验恒返回空 → F6 杀；M8 后验无视实测（`prec_d=0`）→ F1 杀；M9 `NO_GO` 也照样出包 → F4 杀；M10 幂等键丢掉 `action` → F3 的 `E-b2424e949a9c` 变、杀（并连带该卡 G1 协议断言）；M11 `tier` 恒 `MGT` → F5 杀；M12 支撑率改严格小于 → F2 的 `0.619` 变、杀；M13 全通过时不挂回滚点（`cands=[]` → IndexError）→ F5 杀；M14 `release_required` 恒真 → F3 杀。
- **新旧对照实测**：原 ③ 只能输出 `Base/Moderate_Stress/Severe_Tail` 三个点值字典，无 `decision`、无 `conditions`、无建议包；同参数（`upfront=80 / rev=95 / margin=0.40 / opex=22`、`cap=9` 月、安全垫 95 万）下新实现给出 `CONDITIONAL_GO` + 一张 32 万首段划拨建议包，而按原硬布尔口径（只看 Severe_Tail 的 `max_drawdown=-80.66` 未破 -95）会判**放行且不附任何释放条件**——即原实现既漏掉了「12 个月期末现金悲观值 −24.29 万」这个真实风险，也不产出任何可审计的放款条件。这是本项补强改变的行为，不是重构。
- **fixture 口径**：试销周度达成率 `[0.94, 0.99, 0.95]`、周度毛利冲击 `[-0.02, -0.04, -0.03, -0.01]`、观测噪声 `σ=0.13 / 0.05`、现金安全垫 95 万、回本上限 9 月、首段额度 32 万、`mgt_approval_floor=25` 万元、`cells=21` 均为教学/业务假设，非 `arXiv:2609.03552` 或生产系统测量值。项目参数（80/95/0.40/22）沿用原卡 ② 的立项示例。
- **未做/留痕**：两卡互链见 ④——**建议包的授权判定与幂等去重全部在 [[Skill-Least-Privilege-Action-Authorization-Gate]] 侧**，本卡不实现 `receipts` 台账也不校验审批人是否有权（越界即重复实现，两侧口径会漂）；`comonotonic` 尾部耦合未拟合真实 copula（代码内 `shortcut:` 已标）；`ending_cf_12m` 键名沿用原函数（默认 12 个月），改月数需一并改名；周度实测的自相关性未建模，3 周样本的后验宽度只是演示收窄方向，不能当置信区间卖。

---

## ④ 技能关联

- **上游协同**：[[Skill-Portfolio-Channel-Resource-Allocation]]（确定年度整体预算池）
- **协同岗位**：`AGT-001`（衡远）↔ `AGT-040`（清账，资金成本与回款口径）↔ `AGT-041`（守金 · 经营财务与资金，R38 补强席位，发起划拨申请）↔ `MGT-001..003`（立项拍板）
- **延伸参考**：[[Skill-Cross-Border-Cash-Flow-Forecasting]]（公司级现金流预测）
- **授权下游（R38 / U-15）**：[[Skill-Least-Privilege-Action-Authorization-Gate]] — 本卡 ③ 的 `build_allocation_pack()` 产物由该卡 `authorize_allocation_pack()` 判定放行。**两卡共用同一 `effect_id` 实现**，`pack_id="AP-EU-WARMER-T1"` + `action="release_tranche_1"` 的期望值 `E-b2424e949a9c` 在本卡 F3 与该卡 G1 各自断言一次，协议漂移会在两侧同时爆红。
- **回执协议来源（R38 / U-15，W2-09）**：[[Skill-Idempotent-Outbox-Connector-Receipt-Adapter]] — `effect_id` / `ledger_sequence` / 同键重发返回首次回执这套幂等口径出自该卡；本卡只负责**造键**，去重与台账序号由授权侧落地。
- **回滚留痕（R38 / U-15）**：[[Skill-Decision-Audit-Trail-Ontology]] — `rollback_point.trigger_cid` 与 `condition_set_version` 是审计本体的事件对象，触发即留痕，不留痕的「已回滚」不算回滚。

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `SP-04`（资本与项目投产决策），防止新品重资产投入挤垮现金流。
- **预期价值**：将“拍脑袋乐观回本”替换为可量化的尾部回撤与分阶段止损门槛。
- **补强增量（R38 / U-15）**：价值不在压得更准，而在**把「不给办」变成「先给一半」**。三态判定后，`CONDITIONAL_GO` 让首段资金（本例 32 万，占总投入 40%）按期释放，其余按里程碑释放——按母婴新品首单备货资金占用 3 个月、年化资金成本 6% 估，把「一次全额投放」改为「首段投放 + 里程碑复核」**推迟的资金占用约 48 万 × 3/12 × 6% ≈ 0.72 万元/项目**（业务假设，非生产实测）；真正的大头是**防错**：`rollback_point` 绑死 `trigger_cid` 后，撤资决策从「发现问题→开会→拍板→执行」（经验值 2–4 周）压到「触发即冻结未释放额度」（≤ 1 周），按单项目未释放额度 48 万、月均现金恶化 12 万估，一次成功截断避免 **12–24 万元** 的沉没追加。另加 `effect_id` 幂等键，重复申请从「靠人眼查重」变成结构性不可能。
- **实施难度**：⭐⭐☆☆☆（输入立项预算表即可输出三档压力结果）→ 补强后 **⭐⭐⭐☆☆**：多出的不是算法而是**数据**——`conjugate_posterior` 要试销期周度达成率与周度毛利冲击的成对观测（新品冷启动期通常只有 2–4 周，后验区间会很宽，此时应接受宽区间而不是硬编先验冒充实测）；划拨建议包要接预算池主数据（`source`）与采购订单状态（`rollback_point` 的「召回未发货 PO」要能查到 PO 是否已发货）；`condition_set_version` 要与 [[Skill-Least-Privilege-Action-Authorization-Gate]] 的审批台账版本约定同一把锁，两侧版本不一致必须拒绝放行而不是各算各的。
