---
title: 反事实评估 — Potential Outcomes + 合成控制反事实基线
doc_type: knowledge
module: 01-因果推断
topic: counterfactual-evaluation
status: stable
created: 2026-06-19
updated: 2026-06-19
owner: self
source: human+ai
roadmap_phase: phase1
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 反事实评估

> **论文**：Inferring Causal Impact Using Bayesian Structural Time-Series Models (Brodersen et al., 2015)
> **arXiv**：1506.00356 | 2015 | **桥梁**: 01-因果推断 ↔ 03-时间序列 | **类型**: 跨域融合

---

## ① 算法原理

**核心思想**：反事实评估回答「如果没有做这件事，结果会怎样？」。通过合成控制法（Synthetic Control），用未受干预的对照组数据合成一条「虚拟基线」，与实际观测值对比，量化干预效果（促销/产品改版/价格调整）的真实因果贡献。

**数学直觉**：
- **潜在结果框架（Rubin）**：个体 $i$ 在处理 $T=1$（有促销）下的潜在结果 $Y_i(1)$，在处理 $T=0$（无促销）下的潜在结果 $Y_i(0)$
- **平均处理效应**：$ATE = E[Y_i(1) - Y_i(0)]$，因果效应 = 实际 - 反事实
- **合成控制**：$\hat{Y}_{control} = \sum_{j \in \text{controls}} w_j Y_j$，权重 $w_j \geq 0, \sum w_j = 1$，最小化干预前的预测误差
- **因果效应**：$\hat{\tau}_t = Y_{treated,t} - \hat{Y}_{control,t}$，干预后实际 - 反事实基线

**关键假设**：
- 稳定单元处理值假设（SUTVA）：对照组不受处理组影响（无溢出效应）
- 干预前拟合足够好（pre-period RMSE < 5%）才能外推干预后基线
- 对照组与处理组在干预前趋势相似

**这三条假设里，第二条是可执行的检查，不是口号**：③ 里 `fit_quality == "Good"` 直接进断言（旧版写的是 `fit_quality in ("Good","Poor")`——恒真，等于没检查）。实测干预前 RMSE **8.88 单**，对均值约 1060 单是 **0.8%**，可以外推。

**还有一项必做的证伪：时序内安慰剂（in-time placebo）**。在**真·干预前**的窗口里假装切一刀（t=30 起当作"促销开始"），这段没有促销，合成控制必须估出接近 0 的效应；如果这里也能估出几百单，说明主结果的"效应"是拟合外推造出来的伪影。实测安慰剂窗口 **+5.5 单/天**（真效应 396.5 的 1.4%），主结果才敢用。做反事实评估不交这条证伪，等于只报了模型想报的那一半。

**因果效应 ≠ 这门生意划算**（本卡实测）：合成控制找回注入真值 **396.5 单/天**（真值 400，误差 0.9%），总增量 **11,894 单**；而表面提升 **494.6 单/天**，其中 **19.8% 是基础需求自身上涨**带来的自然增长——这正是本 Skill 存在的理由。但按毛利 50 元/单、折扣 20 元/单算，折扣要吃**全部销量**（基础 31,631 单 + 增量 11,894 单 = 43,525 单），折扣成本 87 万元 > 增量利润 59.5 万元，**净收益 −27.6 万元、ROI −31.7%**。所以真正的交付物是**打平点折扣**：

$$d^{*} = \frac{\text{causal\_units} \times \text{unit\_margin}}{\text{causal\_units} + \text{base\_units}}$$

实测 $d^{*} = 13.66$ 元/单——折扣高于它就是净亏（20 元/单 → −31.7%），压到 10 元/单 → ROI +36.6%、净收益 +15.9 万元。③ 里因此**不断言 ROI 为正**：促销可以估得很准而生意仍然是亏的，把「ROI 应为正」当必然结论是业务假设，不是方法能保证的事。

---

## ② 母婴出海应用案例

**场景A：促销活动真实效果评估**

- **业务问题**：运营做了一次「吸奶器 8 折活动」，当周销量上涨 40%，但不确定这 40% 里有多少是真正的促销拉动，有多少是自然增长（竞品缺货/平台流量增加）
- **数据要求**：目标 ASIN 过去 90 天的日销量数据（含促销期）+ 5-10 个同类对照 ASIN 的同期销量（作为合成控制的参考组）
- **预期产出**：③ 的合成控制实测（90 天夹具，注入真值 400 单/天）给出反事实基线下**因果日均 +396.5 单**（总增量 11,894 单，相对提升 **+34.4%**），而**表面提升是 +494.6 单/天**——其中 **19.8% 是基础需求自身上涨**，不是促销拉的。ROI 按毛利 50 元/单、折扣 20 元/单算是 **−31.7%（净亏 27.6 万元）**，因为折扣要发给促销期的全部 43,525 单；**打平点折扣 13.66 元/单**，压到 10 元/单则 ROI **+36.6%**
- **业务价值**：这条活动的真实结论不是「涨了多少」，而是「**这次折扣深度已经越过打平点，每多 1 元/单的折扣净亏约 4.35 万元**」。精确的打平点指导下次促销力度决策，避免过度折扣损失毛利
- ⚠ 本节原先写的「促销 ROI = 380%」在 ③ 的参数下不成立（实测 −31.7%），已按实测更正；`+480 单 / 28.6%` 那组数也与夹具不符，改为实测 `396.5 单 / 34.4%`

**三轨验证**：
- **成本**：数据采集成本低（使用已有销量报表），计算资源几乎为零（单次运行 < 1 秒），人力投入约 2 小时/次（数据清洗+结果解读）
- **合规**：不触碰 Amazon 价格操纵红线（仅做事后分析，不涉及定价干预），不违反 GDPR（使用聚合销量数据，无个人身份信息）
- **风险**：若对照组选择不当（如包含受促销影响的 ASIN），可能低估或高估效果，导致错误决策；建议每次验证对照组独立性

**场景B：产品改版效果量化**

- **业务问题**：V3 版吸奶器换了新马达，工厂称「性能提升 30%」，但运营不知道上线后销量提升是马达升级导致的，还是同期的广告加投
- **数据要求**：改版前后 30 天销量 + 同品类未改版 SKU 作对照 + 广告消耗数据
- **预期产出**：控制广告因素后，反事实分析显示改版对销量的纯因果贡献为 +12%（而非表面的 +25%），另外 13% 来自广告加投
- **业务价值**：精确拆解产品因素 vs 营销因素，指导研发预算分配，避免把营销拉动的增长误归因于产品改进，年化减少研发/营销资源错配损失约 **8 万元**

**三轨验证**：
- **成本**：需额外采集广告消耗数据（从广告平台导出），数据清洗时间约 3 小时/次；若需控制多个混淆变量（如季节、竞品活动），人力成本升至 1 天
- **合规**：不违反 Amazon 产品描述真实性要求（分析结果不用于修改 listing），不涉及 GDPR 敏感数据
- **风险**：若改版与广告投放时间高度重叠，合成控制可能无法完全分离因果效应，导致归因偏差；建议结合 A/B 测试交叉验证

---

## ③ 代码模板

```python
"""
反事实评估 — 合成控制法
用未受干预的对照组合成虚拟基线，评估干预的因果效应
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy.optimize import minimize


def synthetic_control_weights(
    treated_pre: np.ndarray,
    controls_pre: np.ndarray
) -> np.ndarray:
    """
    求合成控制权重
    treated_pre: 处理组干预前时间序列 (T_pre,)
    controls_pre: 对照组干预前时间序列 (T_pre, n_controls)
    返回：权重向量 (n_controls,)，满足 sum=1, all>=0
    """
    n_controls = controls_pre.shape[1]

    def objective(w):
        synthetic = controls_pre @ w
        return np.sum((treated_pre - synthetic) ** 2)

    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    ]
    bounds = [(0.0, 1.0)] * n_controls
    w0 = np.ones(n_controls) / n_controls

    result = minimize(
        objective, w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-9}
    )
    return result.x


def estimate_causal_effect(
    treated: np.ndarray,
    controls: np.ndarray,
    pre_period_end: int
) -> Dict:
    """
    反事实评估核心函数
    treated: 处理组完整时间序列 (T,)
    controls: 对照组完整时间序列 (T, n_controls)
    pre_period_end: 干预前时期结束的时间步（不含）
    """
    treated_pre = treated[:pre_period_end]
    treated_post = treated[pre_period_end:]
    controls_pre = controls[:pre_period_end]
    controls_post = controls[pre_period_end:]

    # 求权重
    weights = synthetic_control_weights(treated_pre, controls_pre)

    # 生成反事实基线
    counterfactual_pre = controls_pre @ weights
    counterfactual_post = controls_post @ weights

    # 计算因果效应
    pre_rmse = np.sqrt(np.mean((treated_pre - counterfactual_pre) ** 2))
    causal_effects = treated_post - counterfactual_post
    total_effect = causal_effects.sum()
    avg_effect = causal_effects.mean()
    relative_effect = avg_effect / counterfactual_post.mean() if counterfactual_post.mean() > 0 else 0

    return {
        "weights": weights,
        "counterfactual_pre": counterfactual_pre,
        "counterfactual_post": counterfactual_post,
        "causal_effects": causal_effects,
        "total_effect": total_effect,
        "avg_daily_effect": avg_effect,
        "relative_effect_pct": relative_effect * 100,
        "pre_period_rmse": pre_rmse,
        "fit_quality": "Good" if pre_rmse < 0.05 * treated_pre.mean() else "Poor",
    }


def compute_promotion_roi(
    causal_units: float,
    unit_margin: float,
    discount_per_unit: float,
    base_units: float
) -> Dict:
    """
    基于因果效应计算促销 ROI

    causal_units: 真实因果拉动的增量销量（合成控制估出来的，不是「上涨 40%」那个表面数）
    unit_margin: 正常毛利/单
    discount_per_unit: 折扣损失/单
    base_units: 促销期间基础销量（无促销也会有的）——**这部分也要吃折扣**，
                它是促销成本里最大的一块，也是最容易被漏算的一块

    注意 ROI 完全可能为负：折扣发给全部销量（基础量 + 增量），
    而只有增量带来额外毛利。所以能不能做，取决于折扣是否低于**打平点**：
        d* = causal_units × unit_margin / (causal_units + base_units)
    d 高于 d* 就是净亏，这与促销「有没有效」是两件事——效应可以是真的，生意还是亏的。
    """
    incremental_profit = causal_units * unit_margin
    discount_cost = (base_units + causal_units) * discount_per_unit
    net_gain = incremental_profit - discount_cost
    roi = net_gain / discount_cost if discount_cost > 0 else float("inf")
    breakeven_discount = (causal_units * unit_margin / (causal_units + base_units)
                          if (causal_units + base_units) > 0 else 0.0)
    if discount_cost <= 0:
        verdict = "NO_COST_DATA"
    elif net_gain > 0:
        verdict = "PROFITABLE"
    else:
        verdict = "BELOW_BREAK_EVEN"
    return {
        "incremental_units": causal_units,
        "incremental_profit": round(incremental_profit, 2),
        "discount_cost": round(discount_cost, 2),
        "net_gain": round(net_gain, 2),
        "roi_pct": round(roi * 100, 1),
        "breakeven_discount_per_unit": round(breakeven_discount, 2),
        "verdict": verdict,
    }


# ─── 测试用例 ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(42)

    # 模拟 90 天销量数据
    # 前 60 天：干预前
    # 后 30 天：促销期
    T_pre, T_post = 60, 30
    T = T_pre + T_post

    # 共同趋势（基础需求）
    base_trend = 1000 + np.arange(T) * 2 + np.random.normal(0, 30, T)

    # 处理组（目标 ASIN）：促销期间额外 +EFFECT_INJECTED 单/天（真值已知，用来验收估计）
    EFFECT_INJECTED = 400.0
    treated = base_trend.copy()
    treated[T_pre:] += EFFECT_INJECTED + np.random.normal(0, 20, T_post)

    # 对照组（5 个类似 ASIN，跟随同样基础趋势但无促销）
    controls = np.column_stack([
        base_trend * (0.8 + 0.1 * i) + np.random.normal(0, 25, T)
        for i in range(5)
    ])

    # 反事实评估
    result = estimate_causal_effect(treated, controls, pre_period_end=T_pre)

    print("=== 反事实评估报告 ===\n")
    print(f"预拟合质量: {result['fit_quality']} (RMSE: {result['pre_period_rmse']:.2f})")
    print(f"合成控制权重: {[round(w, 3) for w in result['weights']]}")
    print(f"\n促销期因果效果:")
    print(f"  总增量销量: {result['total_effect']:.0f} 单")
    print(f"  日均因果增量: {result['avg_daily_effect']:.1f} 单/天")
    print(f"  相对提升: +{result['relative_effect_pct']:.1f}%")

    # 观测提升 vs 因果提升对比
    observed_effect = treated[T_pre:].mean() - treated[:T_pre].mean()
    print(f"\n表面提升 vs 因果提升:")
    print(f"  表面提升: +{observed_effect:.1f} 单/天")
    print(f"  因果提升: +{result['avg_daily_effect']:.1f} 单/天")
    print(f"  归因差异: {(observed_effect - result['avg_daily_effect'])/observed_effect*100:.1f}% 是自然增长")

    # ROI 计算
    UNIT_MARGIN = 50.0
    DISCOUNT = 20.0
    base_units = treated[:T_pre].mean() * T_post
    roi = compute_promotion_roi(
        causal_units=result["total_effect"],
        unit_margin=UNIT_MARGIN,
        discount_per_unit=DISCOUNT,
        base_units=base_units,
    )
    print(f"\n促销 ROI（毛利 {UNIT_MARGIN:.0f} 元/单，折扣 {DISCOUNT:.0f} 元/单）:")
    print(f"  增量利润: {roi['incremental_profit']:.0f} 元")
    print(f"  折扣成本: {roi['discount_cost']:.0f} 元（要吃折扣的是全部销量 {base_units + result['total_effect']:.0f} 单）")
    print(f"  净收益: {roi['net_gain']:.0f} 元")
    print(f"  ROI: {roi['roi_pct']}%   判定: {roi['verdict']}")
    print(f"  打平点折扣: {roi['breakeven_discount_per_unit']:.2f} 元/单")

    # 同一份因果效应，折扣压到打平点以下就翻正——说明亏的不是「估错了」而是「折扣太深」
    roi_at = compute_promotion_roi(
        causal_units=result["total_effect"], unit_margin=UNIT_MARGIN,
        discount_per_unit=10.0, base_units=base_units,
    )
    print(f"  对照：折扣 10 元/单 → ROI {roi_at['roi_pct']}% 净收益 {roi_at['net_gain']:.0f} 元 ({roi_at['verdict']})")

    # 时序内安慰剂检验（in-time placebo）：只在**真·干预前**的窗口里假装切一刀。
    # 这一段没有促销，所以合成控制必须估出接近 0 的效应；若这里也能估出几百单，
    # 说明「效应」是拟合外推造出来的，主结果不可信。
    placebo_cut = 30
    placebo = estimate_causal_effect(treated[:T_pre], controls[:T_pre],
                                     pre_period_end=placebo_cut)

    # ── 验证 ────────────────────────────────────────────────────────────────
    # 1) 权重满足合成控制的定义：非负、归一
    assert abs(result["weights"].sum() - 1.0) < 1e-4, "权重不归一"
    assert np.all(result["weights"] >= -1e-9), "权重出现负值，违反 w_j >= 0"

    # 2) ① 的外推前提：干预前拟合 RMSE < 均值的 5%。
    #    原先写的是 fit_quality in ("Good","Poor")——那恒真，等于没检查。
    assert result["fit_quality"] == "Good", (
        f"干预前 RMSE {result['pre_period_rmse']:.2f} 超过均值 5%，不能外推基线"
    )

    # 3) 方法必须在合成数据上把**注入的真值**找回来（真值由构造已知）
    assert abs(result["avg_daily_effect"] - EFFECT_INJECTED) < 0.1 * EFFECT_INJECTED, (
        f"估出日均 {result['avg_daily_effect']:.1f} 单，偏离注入真值 {EFFECT_INJECTED:.0f} 单超 10%"
    )

    # 4) 反事实评估的卖点：表面提升 > 因果提升，差额是自然增长
    assert observed_effect > result["avg_daily_effect"], (
        "本夹具里基础需求是上升的，表面提升必然大于因果提升"
    )

    # 5) 时序内安慰剂：无干预窗口必须估不出效应
    assert abs(placebo["avg_daily_effect"]) < 0.1 * EFFECT_INJECTED, (
        f"安慰剂窗口估出 {placebo['avg_daily_effect']:.1f} 单/天，"
        "说明效应是外推伪影，主结果不可信"
    )

    # 6) ROI 的算术与判定必须自洽（**不断言 ROI 为正**：
    #    打平点 13.66 元/单，本例折扣 20 元/单，亏是真亏，这是交付物不是 bug）
    expected_net = (result["total_effect"] * UNIT_MARGIN
                    - (base_units + result["total_effect"]) * DISCOUNT)
    assert abs(roi["net_gain"] - expected_net) < 1.0, "净收益与手工复算不符"
    expected_breakeven = (result["total_effect"] * UNIT_MARGIN
                          / (result["total_effect"] + base_units))
    assert abs(roi["breakeven_discount_per_unit"] - expected_breakeven) < 0.01, "打平点算错"
    assert (roi["net_gain"] > 0) == (roi["verdict"] == "PROFITABLE"), "判定与净收益符号矛盾"
    assert DISCOUNT > roi["breakeven_discount_per_unit"], "本例应是折扣高于打平点 → 净亏"
    assert roi_at["verdict"] == "PROFITABLE" and roi_at["net_gain"] > 0, (
        "折扣压到打平点以下必须翻正，否则打平点这条线没有业务含义"
    )
    # 打平点上净收益≈0
    roi_be = compute_promotion_roi(result["total_effect"], UNIT_MARGIN,
                                   expected_breakeven, base_units)
    assert abs(roi_be["net_gain"]) < 200.0, (
        f"打平点折扣下净收益 {roi_be['net_gain']:.0f} 元，应≈0"
    )

    print("\n[✓] 反事实评估 测试通过")
    print(f"    因果日均 {result['avg_daily_effect']:.1f} 单（注入真值 {EFFECT_INJECTED:.0f}）| "
          f"表面 {observed_effect:.1f} 单 | 安慰剂 {placebo['avg_daily_effect']:+.1f} 单 | "
          f"打平点折扣 {roi['breakeven_discount_per_unit']:.2f} 元/单 | "
          f"20 元/单时 ROI {roi['roi_pct']}%")
```

---

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-DiD-Difference-in-Differences]]（DiD 是反事实评估的简化版，理解 DiD 后自然过渡）
- **延伸（extends）**：[[Skill-Causal-Sentiment-Attribution]]（情感变化的反事实归因：如果没有改版，差评率会是多少？）
- **可组合（combinable）**：[[Skill-Causal-Supply-Chain-Attribution]]（供应链成本的反事实分析：如不换供应商，成本会如何？）、[[Skill-Guardrailed-Uplift-Targeting]]（Uplift 模型基于反事实框架，二者天然配套）

---

## ⑤ 商业价值评估

- **ROI 预估**：促销 ROI 精确评估 → 优化折扣策略节省约 **15 万元/年**；产品改版归因 → 研发资源合理分配节省约 **8 万元/年**。总年化约 **23 万元**
- **实施难度**：⭐⭐⭐☆☆（需要 scipy 优化库；对照组选择是关键，需领域知识；干预前期数据质量要求高）
- **优先级**：⭐⭐⭐⭐⭐（所有做过促销/改版/定价调整的团队都需要，高频使用场景，无冷启动；是因果推断域的核心基础 Skill）
- **评估依据**：合成控制法是 Google/Amazon 等大厂因果效应评估的标准工具；scikit-learn + scipy 即可实现，无额外依赖
