---
title: Strategic OKR Causal Decomposition — 年度季度经营目标拆解与方差因果归因
doc_type: knowledge
module: 01-因果推断
topic: strategic-okr-causal-decomposition
status: stable
created: 2026-12-01
updated: 2026-12-18
owner: self
source: arxiv:2608.29735
expert_seats:
  - AGT-001
  - AGT-003
roadmap_phase: phase4
---

# Skill Card: Strategic OKR Causal Decomposition — 经营目标树拆解与方差归因

> **论文**：A Unified Approach to Interpretable Causal Root Cause Attribution (2026)
> **arXiv**：2608.29735 | **桥梁**: 01-因果推断 ↔ 23-运营财务 ↔ 06-增长模型 | **类型**: 因果归因
> **核心价值**：将年度/季度 GMV 与净利润目标沿因果指标树拆解，并在月度复盘时区分真实因果驱动与表面相关性波动，支撑 `AGT-001`（衡远）执行 `SKILL-AGT-001-01`（经营目标拆解）与 `SKILL-AGT-001-03`（月度经营复盘）。

---

## ① 算法原理

### 核心思想

传统财务 KPI 方差拆解（如简单的连环替代法或观测 Shapley）假定子指标相互独立，但在电商经营中**客单价、转化率、退货率与广告曝光存在结构性因果依赖**（如降价既提升转化率又拉低毛利率）。

```
结构因果指标树 (SCM):
  流量(Traffic) ──┐
  价格(Price)   ──┼──→ 转化率(CVR) ──→ 订单量(Orders) ──┐
                  │                                    ├──→ 净毛利(NetProfit)
                  └──→ 客单价(AOV) ──→ 毛利率(Margin) ──┘

因果根因归因步骤:
1. 建立上下游结构方程 f_j(pa(j), U_j)
2. 对比基期(Target/Plan)与当期(Actual)的结构噪声偏移 ΔU_j
3. 按拓扑序计算干预分布下各根节点的反事实增量贡献，保证 Σ 归因 = 总方差 ΔKPI
```

### 偏差解释底稿：置信分层与反例字段（强制件，非可选注释）

归因表交出去时读者看到的是一列带正负号的数字，他会本能地把每一行读成「事实」。但这张表里**没有一行贡献是事实**：只有计划值、实际值、总偏差 Δ（恒等式，Σ 归因 = Δ 无需模型）和每个因子的输入读数是账目原值；每个因子的**贡献**都是沿结构方程 + 拓扑序算出来的推断。所以归因表不得裸交，必须随附一张**偏差解释底稿**，逐因子填三个强制字段：

| 强制字段 | 含义 | 填不出时 |
|---|---|---|
| 置信分层 | `事实` / `推断` / `未知` 三档，无第四档 | 判不了档 → 一律 `未知`；不得留空、不得默认成确定值 |
| Γ\* 敏感系数 | 该结论能被多强的未测量混淆推翻（口径与算法见 [[Skill-Sensitivity-Analysis-Rosenbaum]]，界的计算见 [[Skill-Sensitivity-Analysis-Causal]]） | 缺 Γ\* → `未知` |
| 替代解释 | ≥1 条与本因子竞争的解释（断货、季节切换、平台搜索改版、汇率与关税） | 空清单 → `未知` |

四条降级规则，**只降不升**（③ `bias_exposure_dossier()` 是唯一出口，代码里不存在把贡献升到 `事实` 的路径）：

1. **输入读数非账目原值即 `未知`**：补齐、沿用上期、估算值都不行——缺失的正确去向是回补重发，不是补一个看起来合理的数（同 22-数据采集工程 的禁静默补齐口径）。
2. **反例字段缺失即 `未知`**：没有对立假设的「推断」不是推断，是断言。
3. **Γ\* < 业务可辩护偏倚上界即 `未知`**：存在一个可辩护强度的隐藏偏倚就能推翻这条贡献，说明它不该出现在结论里。
4. **拓扑序翻转后符号改变即 `未知`**：③ 穷举全部 5! = 120 个替代序，只有符号在 120 序下保持一致的贡献才允许进正文（且最高只到 `推断`）。

第 4 条不是理论担忧。③ 的第二组样例把售价压到单件毛利转负（`price_index=0.50`，aov 21.0 < unit_cost 22.0）：此时 `cvr_noise` 的贡献在声明序下是 **−1,674.38**（先把降价落进状态再提转化 → 多卖多亏），在逆序下是 **+28,500.00**（先提转化再降价 → 转化仍被记为增益），120 序里正负号各占一半。同一份账、同一个真实发生的转化率上升，**方向取决于分析师先改哪个因子**——这种情况唯一诚实的结论是「方向未定」，而不是挑一个数字写进复盘。

`未知` 行的唯一去向是待查清单（附缺哪个字段、责任人、补数口径），不得进复盘结论正文，也不得进任何自动动作——与下面的 L4 红线叠加：底稿齐全也只授权「进会议材料」，绩效与预算裁定仍须人工。反面判断：底稿会让月度复盘能下的结论变少（③ 第一组样例 5 个因子里只有 1 个进得了正文）。代价是会议材料少几行；不付代价的后果是把模型输出当账目读数据此砍广告或调价，② 场景里那 18 万元偏差正是这么被误读的。

---

## ② 母婴出海应用场景

### 场景：季度经营目标拆解与月度利润偏差复盘（`SP-03`）

**业务痛点**：某季度母婴品牌净利润低于预算 18 万元，表面看是“客单价下降”和“广告费率上升”，但实际根因可能是核心 SKU 断货导致高毛利老客流失，进而被动拉低整体客单价。机械归因容易误导团队错砍广告或盲目涨价。

**底稿如何拦住这次误判**：`price_index` 的贡献 −8,467.43 在 ① 的规则 1–4 下能进正文（输入是账目原值、Γ\*=2.4 高于可辩护上界、替代解释含「断货导致被动降价」、120 个替代序下符号恒为 −），但它只能以 `推断` 档进入——会上据此砍广告的前提是「价格决策是自主变量」，而替代解释恰好否认这一点：不是主动降价，是断货后为清库存被动调价。同批的 `traffic`（Γ\*=1.5 低于可辩护上限）、`cvr_noise`（缺 Γ\*）、`return_noise`（替代解释为空）、`unit_cost`（输入是上月沿用值）四行全落 `未知` 进待查清单，合计 −15,221.78，**占当季偏差额 −23,689.21 的 64.3%**（③ 实测）——说不清的部分被明确标成说不清，而不是摊平进一张看起来完整的瀑布图。会上真正能据以动手的只有 35.7%，剩下的先补数、先做 holdout。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 经营目标与资源统筹），直接支撑 `SKILL-AGT-001-01`（经营目标拆解）与 `SKILL-AGT-001-03`（月度经营复盘）。
- **协同边界**：接收 `AGT-040`（清账）实际 P&L 口径与各业务域 KPI 快照，输出因果归因报告给 `MGT-001..003` 经营例会。
- **协同席位**：`AGT-003`（明镜 · 经营分析与决策支持）承接底稿的分层复核与替代解释裁定，直接支撑其 `SKILL-AGT-003-01`（GMV 归因分析）——本卡的可加总归因是它的输入，底稿的 `未知` 行是它的待办。
- **不越权红线（L4 人工门控）**：因果方差归因仅作为经营复盘诊断证据，**禁止直接将归因结果自动挂钩部门/个人绩效惩罚或扣减下月预算**，须经管理层复盘会确认混淆因素后裁定。
- **底稿接闸门（R38 补强）**：复盘材料必须随附偏差解释底稿；`未知` 行**不得冒充确定值**进入结论正文或任何自动动作入参，只能进待查清单。底稿齐全也不改变上一条——它只授权「进会议材料」，不授权「自动执行」。经 `AGT-003`（经营分析）复核分层后，才交 `MGT-001..003`；证伪侧对口 [[Skill-Falsification-Gate-Refutation-Ensemble]] 的 FalsificationPacket（`gate_verdict` / `witnesses` / `followup` 三字段）。

---

## ③ 代码模板

```python
"""
Strategic OKR Causal Decomposition
基于结构因果方程的反事实目标方差归因（保证可加性）
"""
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, List


@dataclass(frozen=True)
class BusinessState:
    traffic: float      # 访客数
    price_index: float  # 价格指数 (1.0=标准价)
    cvr_noise: float    # 转化率基础能力噪声
    return_noise: float # 退货率基础噪声
    unit_cost: float    # 单件采购+履约成本


def simulate_kpi(s: BusinessState) -> Dict[str, float]:
    # 结构方程：价格影响转化，转化与流量决定订单，价格与成本决定毛利
    cvr = max(0.01, min(0.25, s.cvr_noise * (1.0 - 0.35 * (s.price_index - 1.0))))
    aov = 42.0 * s.price_index
    return_rate = max(0.01, min(0.30, s.return_noise + 0.04 * max(0.0, s.price_index - 1.0)))
    orders = s.traffic * cvr
    net_orders = orders * (1.0 - return_rate)
    net_profit = net_orders * (aov - s.unit_cost)
    return {
        "cvr": round(cvr, 4),
        "aov": round(aov, 2),
        "orders": round(orders, 1),
        "net_profit": round(net_profit, 2),
    }


def causal_variance_attribution(plan: BusinessState, actual: BusinessState,
                                order: List[str] | None = None) -> Dict[str, float]:
    """按拓扑序逐项干预并计算边际反事实贡献（可加总等于总偏差）

    order=None 时用默认业务拓扑序；传入自定义序仅用于底稿的序翻转压力测试。
    """
    factors = order or ["traffic", "price_index", "cvr_noise", "return_noise", "unit_cost"]
    cur = BusinessState(**plan.__dict__)
    prev_profit = simulate_kpi(cur)["net_profit"]
    contrib: Dict[str, float] = {}

    for f in factors:
        nxt_dict = dict(cur.__dict__)
        nxt_dict[f] = getattr(actual, f)
        nxt = BusinessState(**nxt_dict)
        nxt_profit = simulate_kpi(nxt)["net_profit"]
        contrib[f] = round(nxt_profit - prev_profit, 2)
        cur = nxt
        prev_profit = nxt_profit
    return contrib


# ─── 偏差解释底稿（R38 补强）：逐因子置信分层 + 反例字段，只降不升 ────────────────
# Γ* 的算法口径见 [[Skill-Sensitivity-Analysis-Rosenbaum]] / [[Skill-Sensitivity-Analysis-Causal]]，
# 本卡只消费其数值；底稿产出形态接 [[Skill-Falsification-Gate-Refutation-Ensemble]] 的 FalsificationPacket。


@dataclass(frozen=True)
class FactorEvidence:
    """单因子的底稿输入。缺失字段一律留 None／空，由分层函数降级，不做默认值兜底。"""
    name: str
    input_source: str                  # "账目原值" / "上月沿用" / "估算" / ""
    gamma_star: float | None           # 临界偏倚：多大未测量混淆即可推翻该贡献的符号
    defensible_gamma: float | None     # 业务可辩护上限，由 AGT-003 复核给定
    alternatives: tuple[str, ...] = ()  # 替代解释，至少 1 条


def order_sign_set(plan: BusinessState, actual: BusinessState, name: str) -> tuple[str, ...]:
    """120 个替代拓扑序下该因子贡献的符号集合：('−',) 或 ('+',) 稳定，('+', '−') 即方向未定"""
    signs = set()
    for order in permutations(["traffic", "price_index", "cvr_noise", "return_noise", "unit_cost"]):
        v = causal_variance_attribution(plan, actual, list(order))[name]
        if v > 0:
            signs.add("+")
        elif v < 0:
            signs.add("−")
    return tuple(sorted(signs))


def stratify(ev: FactorEvidence, order_signs: tuple[str, ...]) -> tuple[str, list[str]]:
    """返回 (档位, 降级原因)。任何一条规则命中即 UNKNOWN——没有「勉强算 INFER」的分支。"""
    reasons: List[str] = []
    if ev.input_source != "账目原值":
        reasons.append(f"输入非账目原值({ev.input_source or '未填'})")
    if ev.gamma_star is None or ev.defensible_gamma is None:
        reasons.append("缺Γ*或缺可辩护上限")
    elif ev.gamma_star < ev.defensible_gamma:
        reasons.append(f"Γ*={ev.gamma_star}<可辩护上限{ev.defensible_gamma}")
    if not ev.alternatives:
        reasons.append("替代解释为空")
    if len(order_signs) != 1:
        reasons.append(f"拓扑序翻转后符号不唯一({'/'.join(order_signs) or '0'})")
    return ("UNKNOWN" if reasons else "INFER"), reasons


def build_dossier(plan: BusinessState, actual: BusinessState,
                  evidence: List[FactorEvidence]) -> Dict[str, Dict[str, object]]:
    """归因表 → 底稿。贡献数值永远拿不到 FACT：能进贡献表的分层只有 INFER／UNKNOWN。"""
    attrib = causal_variance_attribution(plan, actual)
    dossier: Dict[str, Dict[str, object]] = {}
    for ev in evidence:
        signs = order_sign_set(plan, actual, ev.name)
        tier, reasons = stratify(ev, signs)
        dossier[ev.name] = {
            "contribution": attrib[ev.name],
            "tier": tier,
            "reasons": reasons,
            "signs": list(signs),
            "gamma_star": ev.gamma_star,
            "alternatives": list(ev.alternatives),
        }
    return dossier


def review_packets(dossier: Dict[str, Dict[str, object]]) -> tuple[Dict, Dict]:
    """底稿 → (可进会议材料的行, 待查清单)。UNKNOWN 不进正文，也不得作为任何自动动作入参。"""
    body = {k: v for k, v in dossier.items() if v["tier"] != "UNKNOWN"}
    todo = {k: v for k, v in dossier.items() if v["tier"] == "UNKNOWN"}
    return body, todo


def ledger_facts(plan: BusinessState, actual: BusinessState) -> Dict[str, object]:
    """底稿里唯一有资格标 FACT 的两类行：总偏差（恒等式）与输入读数原值——都不经过结构方程。"""
    p, a = simulate_kpi(plan), simulate_kpi(actual)
    return {"tier": "FACT",
            "total_delta": round(a["net_profit"] - p["net_profit"], 2),
            "readings": {f: (getattr(plan, f), getattr(actual, f)) for f in
                         ("traffic", "price_index", "cvr_noise", "return_noise", "unit_cost")}}


def test_order_flip_exposes_undetermined_direction():
    """fixture（最小样例，输入 → 期望输出）：

    输入  plan(price=1.00, unit_cost=22.0, cvr=0.045) vs actual(price=0.50 → aov 21.0 < 单件成本,
          cvr=0.060)，即「降到单件毛利转负 + 转化率上升」这一真实经营动作；
          对 cvr_noise 给出完整反例字段（Γ*=3.0 ≥ 可辩护上限 2.0、替代解释非空、账目原值）。
    期望  cvr_noise 的贡献在 120 个替代序下同时出现正负号 → 尽管字段齐全仍判 UNKNOWN；
          声明序 −1,674.38、逆序 +28,500.00，证明「方向取决于分析师先改哪个因子」；
          price_index 在 120 序下符号恒为 −，字段齐全时进 INFER。
    """
    plan = BusinessState(traffic=100000.0, price_index=1.00, cvr_noise=0.045, return_noise=0.05, unit_cost=22.0)
    actual = BusinessState(traffic=100000.0, price_index=0.50, cvr_noise=0.060, return_noise=0.05, unit_cost=22.0)
    fwd = causal_variance_attribution(plan, actual)["cvr_noise"]
    rev = causal_variance_attribution(plan, actual,
                                      ["unit_cost", "return_noise", "cvr_noise", "price_index", "traffic"])["cvr_noise"]
    assert (fwd, rev) == (-1674.38, 28500.0), (fwd, rev)
    full = FactorEvidence("cvr_noise", "账目原值", 3.0, 2.0, ("季节性换购", "详情页改版"))
    signs = order_sign_set(plan, actual, "cvr_noise")
    assert signs == ("+", "−"), signs
    per_order = [causal_variance_attribution(plan, actual, list(o))["cvr_noise"] for o in
                 permutations(["traffic", "price_index", "cvr_noise", "return_noise", "unit_cost"])]
    assert (sum(1 for v in per_order if v > 0), sum(1 for v in per_order if v < 0)) == (60, 60), "120 序应正负各半"
    tier, reasons = stratify(full, signs)
    assert tier == "UNKNOWN" and reasons == ["拓扑序翻转后符号不唯一(+/−)"], reasons
    p_signs = order_sign_set(plan, actual, "price_index")
    assert p_signs == ("−",), p_signs
    p_tier, p_reasons = stratify(FactorEvidence("price_index", "账目原值", 3.0, 2.0, ("清库存被动降价",)), p_signs)
    assert (p_tier, p_reasons) == ("INFER", [])
    print(f"[✓] fixture 序翻转: cvr_noise 声明序{fwd:+,.2f} / 逆序{rev:+,.2f} → 符号集 {signs} → UNKNOWN")


def test_no_relabel_can_rescue_an_unknown():
    """fixture（只降不升）：

    输入  两条底稿行——行一 Γ*=1.2 < 可辩护上限 2.0 但其余字段齐全；行二 Γ* 齐全、符号稳定但
          input_source 写成「上月沿用」；再对同一批行**只改标签**（把 tier 手改成 FACT、把原因清空）。
    期望  两条都判 UNKNOWN 且各自命中自己的降级原因；分层结果由 (输入, 序符号集) 决定，
          外部传入的 tier 字段无处生效——stratify 的入参里就没有 tier，伪造在签名层面写不出来。
    """
    plan = BusinessState(traffic=100000.0, price_index=1.00, cvr_noise=0.045, return_noise=0.05, unit_cost=22.0)
    actual = BusinessState(traffic=92000.0, price_index=0.94, cvr_noise=0.043, return_noise=0.06, unit_cost=23.2)
    weak = stratify(FactorEvidence("price_index", "账目原值", 1.2, 2.0, ("断货被动降价",)), ("−",))
    stale = stratify(FactorEvidence("unit_cost", "上月沿用", 4.0, 2.0, ("汇率与关税",)), ("−",))
    assert weak == ("UNKNOWN", ["Γ*=1.2<可辩护上限2.0"]), weak
    assert stale == ("UNKNOWN", ["输入非账目原值(上月沿用)"]), stale
    import inspect
    assert "tier" not in inspect.signature(stratify).parameters, "分层不得接受外部预设档位"
    dossier = build_dossier(plan, actual, [
        FactorEvidence("traffic", "账目原值", 1.5, 2.0, ("竞品大促分流",)),
        FactorEvidence("price_index", "账目原值", 2.4, 2.0, ("断货导致被动降价",)),
        FactorEvidence("cvr_noise", "账目原值", None, 2.0, ("主图素材变更",)),
        FactorEvidence("return_noise", "账目原值", 5.0, 2.0, ()),
        FactorEvidence("unit_cost", "上月沿用", 4.0, 2.0, ("头程运价上涨",)),
    ])
    body, todo = review_packets(dossier)
    assert list(body) == ["price_index"], body
    assert list(todo) == ["traffic", "cvr_noise", "return_noise", "unit_cost"], todo
    assert all(v["tier"] != "FACT" for v in dossier.values()), "贡献行永远不得标 FACT"
    facts = ledger_facts(plan, actual)
    facts_total = facts["total_delta"]
    assert facts["tier"] == "FACT" and facts_total == -23689.21, facts_total
    assert facts["readings"]["price_index"] == (1.0, 0.94), facts["readings"]["price_index"]
    assert facts_total == round(sum(v["contribution"] for v in dossier.values()), 2), "Σ 归因 = 总偏差"
    share = round(sum(todo[k]["contribution"] for k in todo) / facts_total, 3)  # 待查行占当季偏差额比重
    assert share == 0.643, share   # 说不清的部分占当季偏差额 64.3%，不是 0
    print(f"[✓] fixture 只降不升: 进正文={list(body)} 待查={list(todo)} 待查占偏差额={share:.1%} "
          f"FACT 行仅总偏差与读数={facts_total:+,.2f}")


def run_demo():
    plan = BusinessState(traffic=100000.0, price_index=1.00, cvr_noise=0.045, return_noise=0.05, unit_cost=22.0)
    actual = BusinessState(traffic=92000.0, price_index=0.94, cvr_noise=0.043, return_noise=0.06, unit_cost=23.2)

    p_kpi = simulate_kpi(plan)
    a_kpi = simulate_kpi(actual)
    total_delta = round(a_kpi["net_profit"] - p_kpi["net_profit"], 2)
    attrib = causal_variance_attribution(plan, actual)

    print("Strategic OKR Causal Decomposition — 月度利润方差归因")
    print(f"  计划净毛利: {p_kpi['net_profit']:,.2f} | 实际净毛利: {a_kpi['net_profit']:,.2f} | 总偏差: {total_delta:,.2f}")
    for k, v in attrib.items():
        print(f"    - {k:12s}: {v:+,.2f}")
    assert abs(sum(attrib.values()) - total_delta) < 0.05

    # 底稿：归因表不得裸交，逐因子给分层与反例字段
    dossier = build_dossier(plan, actual, [
        FactorEvidence("traffic", "账目原值", 1.5, 2.0, ("竞品大促分流",)),
        FactorEvidence("price_index", "账目原值", 2.4, 2.0, ("断货导致被动降价",)),
        FactorEvidence("cvr_noise", "账目原值", None, 2.0, ("主图素材变更",)),
        FactorEvidence("return_noise", "账目原值", 5.0, 2.0, ()),
        FactorEvidence("unit_cost", "上月沿用", 4.0, 2.0, ("头程运价上涨",)),
    ])
    body, todo = review_packets(dossier)
    for k, v in dossier.items():
        mark = v["tier"] if v["tier"] != "UNKNOWN" else "UNKNOWN:" + "；".join(v["reasons"])
        print(f"    · {k:12s} {mark:40s} Γ*={v['gamma_star']} 替代解释={len(v['alternatives'])} 条")
    assert list(body) == ["price_index"] and len(todo) == 4

    test_order_flip_exposes_undetermined_direction()
    test_no_relabel_can_rescue_an_unknown()
    print("[✓] Strategic OKR Causal Decomposition 测试通过")


if __name__ == "__main__":
    run_demo()
```

**R38 补强复跑（U-11 · 席位 AGT-003）**：卡内 ③ 代码原文抽出存 `tmp/scratch/r38-u11/card-code-Strategic-OKR-Causal-Decomposition-U11.py`，`python3 -I -W error` 三跑退出码均 0、stderr 0 字节、stdout 逐字节一致（md5 `3b20d26b096a124e066a0b92fe69b0e2`，随机盐续跑到 8 次仍是同一 md5），补做真定盐组 `PYTHONHASHSEED=1/7/42 python3 -S -W error` 各跑一次，stdout 同为该 md5。哈希口径如实写：原先记的 `-X hashseed=1/7/42` **钉不住哈希盐**——本机 CPython 3.12.13 对 `-X hashseed` 与 `-X hash_seed` 均不识别（未知 `-X` 键只静默落进 `sys._xoptions`），`-I` 又隐含 `-E` 屏蔽 `PYTHONHASHSEED`，那三跑实际是三个随机盐独立进程；钉盐必须走环境变量写法 `PYTHONHASHSEED=N python3 -S -W error script.py`（`-S` 替 `-I`，跳 site 但保留 env）。本 ③ 全程不调 `hash()`、不读墙钟，`order_sign_set` 的符号集合先 `sorted` 再成 tuple，`permutations` 与 dict 的输出顺序均来自固定因子序，故六次同 md5 的结论是**输出与哈希盐无关**，不是「三颗种子一致」。分支咬住实测见 `tmp/scratch/r38-u11/mutants-U11.py`（与 [[Skill-Sensitivity-Analysis-Rosenbaum]] 共用同一 runner）：**本卡 10 个变异体全部杀死、0 存活**（两卡合计 26 杀 / 0 活）——覆盖 `input_source != 账目原值` 的读数门禁、`gamma_star is None or defensible_gamma is None` 的 `or`→`and`、Γ\* 比较方向、`if not ev.alternatives` 摘除、`len(order_signs) != 1` 放宽到 `> 2`、120 序穷举退化为单序、`review_packets` 分堆方向、`order or [...]` 让自定义序失效、`"UNKNOWN" if reasons else "INFER"` 判定反转、Σ 归因恒等式改从 body 取数。原有 `run_demo` 的输出与断言逐字未改（三跑 md5 与补强前的 `aa417cdf6d921327f874eb5e9754dd5d` 相比只在末尾新增底稿与 fixture 行，前五行归因数值完全一致），`causal_variance_attribution` 的新形参 `order` 默认为 `None` 走原拓扑序，既有调用点行为不变。

fixture 的 `price_index=0.50 / cvr_noise=0.060` 第二组样例是**教学夹具**（不是真实经营读数）：它构造的是「售价压到单件毛利转负后，提升转化率的贡献符号随替代序翻转」这一必然后果，声明序 −1,674.38 与逆序 +28,500.00 由本卡结构方程现算得到；Γ\*=1.5／2.4／4.0 与可辩护上限 2.0 同为示例裁定值，须由 `AGT-003` 逐场景替换。

---

## ④ 技能关联

- **上游协作**：[[Skill-Portfolio-Channel-Resource-Allocation]]（承接已批复预算方案并拆解为月度目标树）
- **协同岗位**：`AGT-001`（衡远）↔ `AGT-040`（清账，提供真实成本与退货口径）↔ `AGT-003`（经营分析，底稿分层复核）↔ `MGT-001..003`（复盘审定）
- **延伸参考**：[[Skill-PL-Attribution-Analysis]]（财务多维 P&L 账目拆解）
- **底稿互链（R38 补强）**：[[Skill-Sensitivity-Analysis-Rosenbaum]]——同一份偏差解释底稿的另一半：Γ\* 与替代解释字段的填写口径、`未知` 档的渲染门禁在那张卡；本卡负责产出归因行并按该口径分层。
- **口径来源**：[[Skill-Sensitivity-Analysis-Causal]]（`bounds_pvalues` 与临界 Γ\* 的实际计算，本卡不重算界）；[[Skill-Falsification-Gate-Refutation-Ensemble]]（底稿 → `gate_verdict` / `witnesses` / `followup` 三字段放行判定）。

---

## ⑤ 商业价值评估

- **适用优先级**：`SP-03` 零主卡硬缺口首卡，补齐 `AGT-001` 目标拆解与月度复盘双技能。
- **预期价值**：将月度经营复盘从“相关性甩锅”升级为可加总的结构因果归因，减少误判性调价或砍预算动作。
- **交付物（R38 补强后）**：归因表之外多一份**偏差解释底稿**——逐因子 `事实/推断/未知` 分层 + Γ\* + 替代解释 + 拓扑序符号集 + 降级原因，并给出「可进会议材料的行 / 待查清单」两堆。③ 实测：示例季度 5 个因子里只有 `price_index` 一行进得了正文，其余 **64.3% 的偏差额被明确标为说不清**（而不是摊平进一张完整瀑布图）——这 64.3% 就是本卡的实际交付量：它把「不能据此动手」变成会议材料上看得见的一行，而不是会后无人认领的默认结论。
- **口径边界**：Γ\* 与替代解释字段的判定与门禁在 [[Skill-Sensitivity-Analysis-Rosenbaum]]（两卡共用同一套档位名，任一侧改字段另一侧 fixture 即失败）；本卡不重算界，也不得把 `推断` 档的贡献接进任何自动预算/绩效动作（② L4 红线）。
- **实施难度**：⭐⭐⭐☆☆（需先梳理各业务域统一的指标树与因果方向；底稿本身是纯标准库几十行，难在让业务方接受「说不清的行不进正文」）。
