---
title: MMM Experimental Benchmark Spec Selection — 实验基准对齐的 MMM 规范选型
doc_type: knowledge
module: 15-营销投放分析
topic: mmm-experimental-benchmark-spec-selection
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.06111
roadmap_phase: phase4
expert_seats:
  - AGT-032
  - AGT-035
---

# Skill Card: MMM Experimental Benchmark Spec Selection — 反拟合度陷阱的 MMM 选型

> **论文**：When Predictive Fit Misleads: Selecting Marketing Mix Models Using Experimental RoAS Benchmarks (2026)
> **arXiv**：2611.06111 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-032`, `AGT-035`
> **反直觉来源**：样本外拟合最好的 MMM 规范经常不是 RoAS 恢复最准的——拟合奖励的是解释方差，决策需要的是因果弹性，两者在共线性/噪声/carryover 误设下系统性分歧。以「R² 最高」选型是高危操作。
> **业务桥**：母婴出海花费共线+强季节+carryover 未知三特征全中，必须用实验 benchmark 对齐选型；无实验时报区间不报单点。

---

## ① 算法原理

### 核心思想

MMM 用于估计渠道级 RoAS 并指导营销投资，但竞争规范（specification）之间通常用**预测拟合度**比较——样本外 R²、MAPE、RMSE。论文证明：**预测拟合与因果量恢复会系统性分歧**。在已知真值 RoAS 的仿真中，拟合最好的规范经常不是 RoAS 恢复最准的规范；复现实验显示这种分歧在媒体花费共线性、噪声、carryover 形状误设下持续存在。而用**实验 RoAS benchmark**（即便不精确）做规范选择，能显著改善 RoAS 恢复；真实数据应用呈现同一模式。

### 关键机制

- **分歧的根源**：预测拟合奖励的是「解释结果方差」，而营销决策需要的是「恢复因果弹性」——高拟合可以通过过拟合季节性/趋势/共线渠道获得，与因果无关。
- **实验对齐选型**：当有增量实验读数时，把候选规范（Hill-S/Hill-C/Weibull-S/Weibull-C 等 adstock-saturation 组合）的隐含 RoAS 与实验 benchmark 对齐选优；无实验时应报告跨合理规范的 RoAS 敏感性区间，而非迷信单一最优拟合模型。

### 对从业者的意义

不要问「哪个模型拟合最好」，要问「哪个模型的隐含因果量与实验证据一致」。拟合度是必要条件而非充分条件。

---

## ② 母婴出海应用案例

**增长实验席（AGT-035）校准 MMM 的方法论红线**：母婴出海的 MMM 输入特征是——花费高度共线（大促期间全渠道同涨）、强季节性（黑五/圣诞/母婴换季）、carryover 形状未知（品牌广告的长尾 vs 效果广告的短尾）。这三个特征恰好是论文证明「拟合度误导」全部生效的条件。落地规则：(1) 每季度 geo/holdout 实验读数作为选型 benchmark，候选 Hill/Weibull 规范按「隐含 RoAS 与实验偏差」排序，偏差最小的入选，拟合度只做 sanity check；(2) 实验缺口期，向管理层报告 RoAS 区间（跨 4 个合理规范的 min-max），**禁止报告单点 RoAS**——单点数字的精确感是虚假置信。席位红线：任何以「样本外 R² 最高」为理由的 MMM 选型结论一律打回。

---

## ③ 代码模板

```python
"""MMM 规范选择：实验 benchmark 对齐 vs 拟合度陷阱的对照演示"""

def spec_implied_roas(spec: str, spend: float) -> float:
    """候选规范的隐含 RoAS（模拟参数估计结果）"""
    table = {"Hill-S": 2.1, "Hill-C": 2.9, "Weibull-S": 1.8, "Weibull-C": 3.4}
    return table[spec] * (spend / 1000.0) ** 0  # 简化：与花费无关

# 仿真场景：四个候选规范的拟合度与真实因果恢复能力
# 拟合度排名 ≠ 因果恢复排名（论文核心发现）
specs = {
    "Hill-S":    {"fit_r2": 0.94, "true_recovery_err": 0.42},  # 拟合最好，恢复最差!
    "Hill-C":    {"fit_r2": 0.91, "true_recovery_err": 0.18},
    "Weibull-S": {"fit_r2": 0.89, "true_recovery_err": 0.11},
    "Weibull-C": {"fit_r2": 0.93, "true_recovery_err": 0.25},
}
fit_pick = max(specs, key=lambda s: specs[s]["fit_r2"])
truth_pick = min(specs, key=lambda s: specs[s]["true_recovery_err"])
assert fit_pick == "Hill-S" and truth_pick == "Weibull-S" and fit_pick != truth_pick, \
    "拟合选型与因果选型必须分歧（论文核心现象复现）"

# 实验 benchmark 对齐选型：选隐含 RoAS 离实验读数最近的规范
experiment_roas = 1.9  # geo 实验读数（即便不精确）
implied = {s: spec_implied_roas(s, 1000) for s in specs}
exp_pick = min(specs, key=lambda s: abs(implied[s] - experiment_roas))
assert exp_pick == "Weibull-S", "实验对齐选型应命中真值最近的规范"

# 无实验时的合规输出：跨规范敏感性区间，禁止单点
roas_range = (min(implied.values()), max(implied.values()))
assert roas_range[1] - roas_range[0] > 1.0, "区间宽度本身就传达不确定性"
print(f"[✓] 拟合陷阱复现：fit 选型 {fit_pick}(恢复误差0.42) vs 实验选型 "
      f"{exp_pick}(误差0.11)；无实验时须报告 RoAS 区间 [{roas_range[0]:.1f}, {roas_range[1]:.1f}]")
```

---

## ④ 技能关联

- 上游输入：[Skill-Cannibalization-Corrected-Attribution-Calibration](../13-广告分析/Skill-Cannibalization-Corrected-Attribution-Calibration.md)——修正后增量序列是选型校准的数据基础
- 被治理对象：[Skill-Marketing-Mix-Modeling](Skill-Marketing-Mix-Modeling.md)、[Skill-Identified-Bayesian-MMM](Skill-Identified-Bayesian-MMM.md)——存量 MMM 方法卡的选型环节须过本卡红线
- 下游执行：[Skill-MMM-Budget-Reallocation-Executor](Skill-MMM-Budget-Reallocation-Executor.md)——预算再分配只接受实验对齐后的 RoAS 输入

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——纯方法论门禁，改的是选型流程不是模型本身 |
| 效果杠杆 | 高——选错规范的 MMM 给出的预算建议是系统性错误，量级可达总预算 10%+ |
| 风险点 | 实验供给不足时区间过宽、管理层难以接受不确定性表达 |
| 母婴适配 | 共线+强季节+未知 carryover 三特征全中，是论文警示条件的高危行业 |

