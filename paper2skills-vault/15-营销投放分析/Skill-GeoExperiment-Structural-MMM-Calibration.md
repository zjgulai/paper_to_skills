---
title: Geo-Experiment Structural MMM Calibration — geo 实验结构估计的 MMM 全参数校准
doc_type: knowledge
module: 15-营销投放分析
topic: geo-experiment-structural-mmm
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2608.21128
roadmap_phase: phase4
expert_seats:
  - AGT-035
  - AGT-032
---

# Skill Card: Geo-Experiment Structural MMM Calibration — geo 实验结构估计 MMM 校准

> **论文**：Structural Estimation of Marketing Mix Model Parameters from Geo-Experiments (2026)
> **arXiv**：2608.21128 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-035`, `AGT-032`
> **反直觉来源**：geo 实验的传统用法只读出一个 incrementality 数字，但差分时间序列里藏着一个三倍信息量的宝藏——衰减、饱和、效果三参数各自被不同的时间形态识别，多实验 pooling 还能联合锚定。
> **业务桥**：母婴出海每年 4-6 次 geo 实验的信息利用率翻倍；外推红线与异质渠道禁混池是落地必备护栏。

---

## ① 算法原理

### 核心思想

MMM 的根本识别困境：营销花费决策是内生的，观测时间序列无法恢复真实因果效应；geo-experiment 虽有随机化因果识别，但如何把实验信息高效用于校准 MMM 一直不明。论文提出**结构估计**方法：直接从 geo-experiment 时间序列恢复 MMM 全参数集——adstock 衰减（α）、饱和（λ）、效果（β）。通过对处理与对照区域结果做差分，消除观测与未观测混淆因子，同时保留识别各参数的时间变异。

### 关键机制

- **差分识别**：处理-对照差分序列消掉共同冲击与区域固定差异，留下的时间形态分别由三个参数决定——衰减参数由处理后衰减速率识别、饱和参数由不同花费水平实验联合识别、效果参数由响应幅度识别。
- **多实验 pooling**：框架支持跨多个实验的高效信息聚合——稀疏小实验不再各自孤立，联合锚定同一套参数。

### 关键数字

合成数据验证显示，该方法在实验覆盖的花费范围内**恢复真实 ROAS 与完整响应曲线**，并给出底层参数的可信估计——为 MMM 校准提供了把实验信息完全利用的原则性基础。

---

## ② 母婴出海应用案例

**增长实验席（AGT-035）与效果广告席（AGT-032）的校准流水线升级**：母婴出海每年在 Meta/TikTok 做 4-6 次 geo holdout 实验，但传统用法只读出「该渠道 incrementality 系数」一个数字，实验里的时间序列信息（效果几天达峰、衰减几周、饱和点在哪）全部浪费。本卡框架把每次实验榨出三倍信息：adstock 衰减决定「停投后效应还能吃多久」、饱和曲线决定「加预算的边际拐点」、效果参数校准 MMM 的 β。席位红线：**参数恢复必须在实验覆盖的花费范围内使用，外推到未见过的花费水平时必须标注为外推**——饱和曲线在覆盖范围外的形状是不可识别的；多实验 pooling 时不同渠道的实验不可混池（渠道间响应形状异质）。

---

## ③ 代码模板

```python
"""geo 实验结构估计：差分序列→三参数识别→覆盖范围红线"""
import math

def difference_series(treated: list, control: list) -> list:
    """处理-对照差分，消除观测/未观测混淆"""
    return [t - c for t, c in zip(treated, control)]

def estimate_adstock(diff: list, spend_end_week: int) -> float:
    """从停投后衰减速率识别 adstock α：效应按 α^t 几何衰减"""
    post = diff[spend_end_week:spend_end_week + 4]
    if len(post) < 3 or post[0] <= 0:
        return 0.0
    ratios = [post[i + 1] / post[i] for i in range(len(post) - 1) if post[i] > 0]
    return round(sum(ratios) / len(ratios), 3) if ratios else 0.0

def coverage_guard(spend_level: float, covered_range: tuple) -> dict:
    """覆盖范围红线：外推必须标注"""
    lo, hi = covered_range
    if lo <= spend_level <= hi:
        return {"usable": True, "extrapolated": False}
    return {"usable": True, "extrapolated": True,
            "warning": "饱和形状在覆盖范围外不可识别，结论须标注外推"}

# 模拟：8 周投放+4 周衰减，真值 α=0.5
treated = [100]*4 + [130,132,131,133,135,134,136,135] + [112,106,103,101]
control = [100]*16
diff = difference_series(treated, control)
alpha_hat = estimate_adstock(diff, 12)
assert 0.4 < alpha_hat < 0.6, f"衰减识别应接近真值 0.5，实测 {alpha_hat}"

g1 = coverage_guard(5000, (2000, 8000))
g2 = coverage_guard(15000, (2000, 8000))
assert not g1["extrapolated"] and g2["extrapolated"], "范围外使用必须标注外推"
# 多实验不混池红线
def pool_check(exp_channels: list) -> bool:
    return len(set(exp_channels)) == 1
assert pool_check(["meta"]) and not pool_check(["meta", "tiktok"]), "异质渠道实验禁止混池"
print(f"[✓] 结构估计验证：adstock α̂={alpha_hat}（真值 0.5），"
      f"覆盖红线与外推标注生效，异质渠道混池拦截")



```

---

## ④ 技能关联

- 数据上游：[Skill-Geo-Incrementality-DML](../13-广告分析/Skill-Geo-Incrementality-DML.md)——geo 实验设计与执行产生结构估计输入
- 方法论门禁：[Skill-MMM-Experimental-Benchmark-Spec-Selection](Skill-MMM-Experimental-Benchmark-Spec-Selection.md)——实验对齐选型与本卡参数恢复互补
- 下游应用：[Skill-DARA-Agentic-MMM](Skill-DARA-Agentic-MMM.md)——校准后的参数集是 agentic MMM 的先验输入

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低-中——差分+参数识别是纯统计工程，无训练依赖 |
| 效果杠杆 | 高——实验信息利用率翻倍，衰减/饱和参数直接指导预算节奏 |
| 风险点 | 覆盖范围外推（红线已编码）；异质渠道混池产生伪精确 |
| 母婴适配 | 大促脉冲式投放的衰减参数是预算排期核心输入，适配度高 |
