---
title: Conformal Risk Assessment — 共形预测业务风险量化：覆盖率保证的区间估计
doc_type: knowledge
module: 01-因果推断
topic: conformal-risk-assessment-business-decision
status: stable
created: 2026-06-01
updated: 2026-10-28
owner: self
source: human+ai
roadmap_phase: phase1
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Conformal Risk Assessment — 共形预测业务风险量化：覆盖率保证的区间估计

**来源**：Conformal Prediction for Decision Making 2024-2025（基于 Skill-EPICSCORE-Uncertainty-Quantification 的扩展）
**核心**：将共形预测（Conformal Prediction）应用于业务风险量化：任何模型预测都附带有覆盖保证的不确定性区间，直接用于风险决策

## ① 算法原理

**共形预测的核心保证**：共形预测（Conformal Prediction, CP）在**无需分布假设**的条件下，为任意黑盒预测模型提供覆盖率理论保证。对于置信水平 1-α（如 90%），输出的预测区间 `[lower, upper]` 在有限样本下满足：`P(y ∈ [lower, upper]) ≥ 1-α`。这一保证来自数据可交换性（exchangeability），而非 Gaussian 分布假设。

**非一致性分数（Nonconformity Score）的构造**：
1. 将历史数据拆分为训练集与**校准集**（calibration set）
2. 用训练集训练模型，在校准集上计算每条记录的非一致性分数：`s_i = |y_i - ŷ_i|`（回归场景）
3. 将校准集分数从小到大排序，取第 `⌈(1-α)(n+1)⌉` 小的分数作为阈值 `q_α`（序号超过 n 时取最大值）
4. 预测区间：`[ŷ - q_α, ŷ + q_α]`

**预测区间 vs 置信区间**：
- 置信区间描述**参数**的不确定性（总体均值的范围），依赖分布假设
- 预测区间描述**单次预测**的不确定性，覆盖率保证针对单条新样本
- CP 的预测区间在小样本、非正态分布场景下更可靠

**业务决策中的应用**：将预测区间的**下限**（P10/P20）作为悲观保守估计，驱动补货量、市场投入等关键决策，以结构化方式将不确定性纳入决策流程，而非依赖点估计盲目执行。

## ② 母婴出海应用案例

### 场景一：WF-A 电动双边吸奶器补货量评估

**业务问题**：电动双边吸奶器（SKU `BP-S12`，售价 ¥399/台，月均销量约 1,000 台）按点预测直接下采购单，缺货率长期停在 8%；大促月预测高估时又压 45 天库存。点估计没有误差带，采购单无从判断该保守还是该激进。

**所需数据**：该 SKU 近 90 天日销量与模型预测残差；大促/平销日历标记；供应商 30 天交期与最小起订量。

**预期输出**：90% 覆盖率的需求区间与共形阈值 q_0.1，直接换算成首单数量。

**共形预测方案**：

```
校准阶段（BP-S12 历史 90 天日销量）：
  - 训练集：前 60 天，训练需求预测模型
  - 校准集：后 30 天，计算非一致性分数 s_i = |actual_i - pred_i|
  - 取 90% 共形阈值 q_0.1 ≈ 260 台

预测阶段（11 月大促月）：
  - 点预测: ŷ = 1,000 台
  - 预测区间: [1,000-260, 1,000+260] = [740, 1,260]（90% 覆盖率）
```

**业务动作**：首批采购单按区间下限 740 台下单；大促前两周若预售转化正常，用预留的 260 台额度追单一次，不做全额 1,000 台的裸押。安全库存已覆盖 30 天交期时，可改用 P50 1,000 台。

**效果**（内部估算）：缺货率 8% → 3%；库存周转天数 45 → 38 天。金额口径见 ⑤。

### 场景二：WF-D 轻便折叠婴儿车市场规模风险

**业务问题**：轻便折叠婴儿车（目标售价 ¥699，新类目）的 TAM 只有单点估算 $1,600 万，不同数据源相差近一倍；选品会只能拍板 GO/NO-GO，事后复盘误判率 22%（进入过小市场，首批备货砸手里）。

**所需数据**：历史 50 个已完成选品的品类（吸奶器、奶瓶、纸尿裤、辅食等）的 TAM 预估 vs 实际首年 GMV，构成校准集；新类目的目标市场关键词月搜索量、Top 10 竞品 GMV 估算、类目佣金率。

**预期输出**：80% 覆盖率的 TAM 区间与 P20 下限，映射成 GO / 有条件 GO / NO-GO 三档。

**共形预测方案**：

```
校准阶段（历史 50 个品类 TAM 预估 vs 实际首年 GMV）：
  - 校准集非一致性分数 → q_0.2 ≈ $900 万（覆盖率 80%）

预测阶段（轻便折叠婴儿车）：
  - 模型点预测 TAM: $1,600 万
  - 预测区间（80% 覆盖）: [$700 万, $2,500 万]
```

**决策规则**（P20 = 区间下限，单一阈值体系，三档不重叠）：
- P20 ≥ $800 万 → GO：直接打样 + 首批备货
- $500 万 ≤ P20 < $800 万 → 有条件 GO：200 台小批量测款，跑 6 周真实转化再决定是否放大
- P20 < $500 万 → NO-GO：退回选品池

本例 P20 = $700 万，落在有条件 GO 档：先下 200 台测款，而不是按 $1,600 万的点估计直接备货。

**效果**（内部估算）：选品误判率从 22% 降至 9%；P20 过滤让 WF-D 的每个 GO 决策都带明确的市场下限。

## ③ 代码模板

自包含实现（标准库 + numpy）：校准集残差 → 共形分位数 → 预测区间 → 留出集覆盖率验证，四步全部内联。生产版完整实现（支持自定义非一致性分数）见 `paper2skills-code/causal_inference/conformal_risk_assessment/model.py`。

```python
import math
import numpy as np

def conformal_q(scores: np.ndarray, alpha: float) -> float:
    """分割共形阈值：第 ceil((1-alpha)(n+1)) 小的校准分数。"""
    k = min(math.ceil((1 - alpha) * (len(scores) + 1)), len(scores))
    return float(np.sort(scores)[k - 1])

# WF-A 补货场景：真实需求 = 点预测 + 需求噪声，模型本身也有误差
def make_set(rng, n, base=1000.0):
    pred = base + rng.normal(0, 50, n)
    actual = pred + rng.normal(0, 150, n)
    return actual, pred

rng = np.random.default_rng(42)
cal_actual, cal_pred = make_set(rng, 200)
test_actual, test_pred = make_set(rng, 400)

scores = np.abs(cal_actual - cal_pred)
q90 = conformal_q(scores, 0.10)
q80 = conformal_q(scores, 0.20)

assert q90 > q80 > 0, "alpha 越小，覆盖区间必须越宽"
assert 200 < q90 < 300, "90% 阈值应接近 150*1.645≈247，实际 %.1f" % q90

cov = float(np.mean(np.abs(test_actual - test_pred) <= q90))
assert cov >= 0.85, "留出集覆盖率不足：%.3f" % cov

point = 1000.0
print(f"点预测 {point:.0f} 件 → 90% 区间 [{point - q90:.0f}, {point + q90:.0f}]，阈值 {q90:.0f} 件")
print(f"实测覆盖率 {cov:.1%}（理论保证 90%），保守补货量取区间下限 {point - q90:.0f} 件")
print("[✓] Conformal Risk Assessment 测试通过")
```

## ④ 技能关联

前置技能（需先掌握）：
- [[Skill-EPICSCORE-Uncertainty]]：EPICSCORE 不确定性量化基础
- [[Skill-Conformal-ROI-Prediction]]：共形预测在 ROI 场景的应用
- [[Skill-Conformal-Prediction-Demand-UQ]]：需求预测不确定性量化

延伸技能（进阶方向）：
- [[Skill-Guardrailed-Uplift-Targeting]]：风险约束下的 Uplift 决策
- [[Skill-Supply-Chain-Causal-SCM-Attribution]]：供应链因果归因

可组合技能：
- [[Skill-AIM-RM-LLM-Inventory-MAS-Memory]]：LLM 驱动的库存记忆管理
- [[Skill-ReliabilityBench-Agent-Reliability]]：Agent 可靠性基准评测

## ⑤ 商业价值

| 指标 | 数值 |
|------|------|
| WF-A 缺货率降低 | 8% → 3%（P10 保守补货） |
| WF-A 库存周转天数降低 | 45 → 38 天 |
| WF-D 选品误判率降低 | 22% → 9%（P20 市场下限过滤）|

**ROI 测算（内部估算，非实测财务数据）**：
- 吸奶器 `BP-S12`：月销 1,000 台 × ¥399 = ¥39.9 万 GMV/月。缺货率 8% → 3% 挽回约 5% 需求，≈ 50 台/月 ≈ ¥2.0 万 GMV/月；按 35% 毛利 ≈ ¥0.7 万毛利/月 ≈ **¥8.4 万/年**。库存周转 45 → 38 天，按单台成本 ¥180、日均出货 33 台算，释放占压资金 ≈ 7 × 33 × ¥180 ≈ **¥4.2 万**（一次性）。
- 婴儿车选品：按每年 20 个新类目决策、误判率 22% → 9% 算，每年少 2.6 次错误入场；单次错误入场（首批备货 + 广告试投）沉没成本按 ¥15 万估 → 避免损失 ≈ **¥39 万/年**。
- 合计：首年可量化收益 ≈ ¥8.4 万 + ¥39 万 + ¥4.2 万 ≈ **¥51.6 万**；实施成本按分析师 0.5 人月/月、¥1.5 万/月估，年化 ¥18 万 → 净收益 ≈ **¥33.6 万/年**，投入产出比约 **2.9:1**。

**口径说明**：以上全部为内部估算，不是已测财务数据。GMV、毛利率 35%、单台成本 ¥180、错误入场沉没成本 ¥15 万/次、分析师 ¥3 万/人月均为假设值；缺货率、库存周转天数、选品误判率取自业务方历史统计口径，未做 A/B 验证；只计入可量化项，未计缺货导致的 Listing 排名下滑、断货期广告浪费等长期损失，也未计大促追单带来的额外物流成本。

**实施难度**：⭐⭐☆☆☆（只需历史校准集 + 现有预测模型，无需改变模型架构）
**优先级**：⭐⭐⭐⭐☆（将点估计决策升级为区间决策，性价比极高）
