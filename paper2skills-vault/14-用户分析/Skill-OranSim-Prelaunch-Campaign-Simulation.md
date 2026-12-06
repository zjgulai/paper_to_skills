---
title: OranSim Prelaunch Campaign Simulation — 社媒 Campaign 发布前消费者响应仿真
doc_type: knowledge
module: 14-用户分析
topic: oransim-prelaunch-campaign-simulation
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2609.28388
roadmap_phase: phase4
expert_seats:
  - AGT-007
---

# Skill Card: OranSim — 社媒 Campaign 发布前的消费者响应仿真

> **论文**：OranSim: Simulating Consumer Response to Social Media Campaigns Before Launch (2026)
> **arXiv**：2609.28388 | **画布机制**: `C-027 上市经营策划` | **席位**: `AGT-007`
> **反直觉来源**：预算翻倍触达确实接近翻倍，但被触达人群的内容匹配度与互动概率反而下降——14 天累计响应量只升到 1.96 倍而非 2 倍，且边际人群质量稀释是结构性而非噪声；发布前仿真要回答的不是「花多少触多少」而是「多花的钱买来了什么质量的人群」。
> **业务桥**：市场竞争与机会研究席（AGT-007 望野）评估新品上市 campaign 创意×达人×定向×预算组合的发布前沙盘；小红书（RedNote）类平台是母婴出海回流国内或华语市场验证的重要场域。

---

## ① 算法原理

### 核心思想

社媒营销的消费者响应是「个体决策+社交传播」的涌现过程：campaign 动作（创意、达人、定向、预算）决定谁看到内容，看到的人如何响应，响应再在人群中扩散。OranSim 把这个过程建成可计算的社会仿真：异质消费者 agent 接入平台级 engagement 预测器（LightGBM 在 39,000 条历史小红书笔记上训练，log 尺度 R² 0.56-0.62 五折交叉验证），再用 12,154 条留出语料做时间外、未见达人、未见垂类三重泛化测试。仿真与历史观测并置，承接 marketing 领域 pretest-market 预测传统（Silk & Urban 1978）。

### 关键机制

- **四要素联动**：创意内容×达人选择×定向策略×预算规模共同决定触达结构，不是独立杠杆。
- **预算-质量权衡涌现**：对照实验中预算翻倍约触达翻倍，但边际触达人群匹配度与互动概率下降，14 天累计响应量 1.96 倍而非线性 2 倍。
- **目标驱动的 campaign 选择**：仿真输出接入预设目标函数（如单位响应成本、目标人群覆盖率）做组合排序，而非单指标最大。

### 关键数字

39,000 条历史小红书笔记训练 engagement 预测器，log-R² 0.56-0.62；12,154 条三重留出测试语料；预算翻倍 → 响应量 1.96 倍。

---

## ② 母婴出海应用案例

**市场竞争与机会研究席（AGT-007 望野）的上市沙盘**：母婴新品在中文社媒场（小红书/抖音）验证概念时，典型问题是「10 万预算投头部母婴达人 1 个 vs 腰部达人 8 个 vs 素人铺量 100 个」。OranSim 的方法论把这个问题从经验争论变成可计算对比：三类组合的触达结构、人群匹配度、扩散路径、单位响应成本在发布前一跑便知。席位操作规约：第一，发布前仿真结果只用于**组合排序与风险排除**（哪个组合明显劣、哪个人群明显错配），不用于预测绝对 GMV——仿真器 R² 0.56-0.62 意味着近半方差不在模型内；第二，预算决策必须看边际人群质量曲线而非总触达，论文对照实验证明加钱买来越来越不匹配的人群；第三，仿真正向结论仍需小规模实测验证（先投 5% 预算看真实 CTR 与仿真偏差），**仿真永不替代实测，只替代瞎猜**。

---

## ③ 代码模板

```python
"""OranSim 发布前沙盘：预算-边际质量权衡、组合排序、仿真结论限用"""

def marginal_quality_curve(budget_levels: list) -> list:
    """预算翻倍触达近翻倍但边际人群质量递减（论文对照实验结构）"""
    curve = []
    for i, b in enumerate(budget_levels):
        reach_mult = b / budget_levels[0]
        quality_decay = 1.0 / (1.0 + 0.15 * i)  # 边际稀释
        response_mult = reach_mult * quality_decay
        curve.append({"budget": b, "reach_mult": round(reach_mult, 2),
                      "mean_quality": round(quality_decay, 3), "response_mult": round(response_mult, 2)})
    return curve

def combo_rank(combos: list, objective: str = "cost_per_response") -> list:
    """按预设目标排序组合，而非单指标最大"""
    key = {"cost_per_response": lambda c: c["cost"] / max(c["sim_response"], 1e-9),
           "target_coverage": lambda c: -c.get("target_coverage", 0)}[objective]
    return sorted(combos, key=key)

def sim_conclusion_scope(sim_r2: float, proposes: str) -> dict:
    """仿真结论适用范围：排序排除可用、绝对预测禁用、正向需实测"""
    if sim_r2 < 0.5:
        return {"ranking_use": False, "reason": f"R² {sim_r2} 过低，排序亦不可信"}
    scope = {"ranking_use": True, "absolute_forecast": False,
             "positive_needs_pilot": proposes == "adopt"}
    return scope

# 场景 1：预算翻倍的非线性响应（对照 1.96x 结构）
curve = marginal_quality_curve([100, 200])
assert curve[1]["reach_mult"] == 2.0
assert curve[1]["response_mult"] < 2.0, "响应量必须亚线性"
assert abs(curve[1]["response_mult"] - 2.0 / 1.15) < 0.01

# 场景 2：组合排序而非单指标
combos = [
    {"name": "头部达人x1", "cost": 100000, "sim_response": 8000, "target_coverage": 0.62},
    {"name": "腰部达人x8", "cost": 100000, "sim_response": 11500, "target_coverage": 0.78},
    {"name": "素人铺量x100", "cost": 100000, "sim_response": 5200, "target_coverage": 0.41},
]
ranked = combo_rank(combos)
assert ranked[0]["name"] == "腰部达人x8", "单位响应成本最优应排首"

# 场景 3：仿真正向结论仍需实测
sc = sim_conclusion_scope(0.58, "adopt")
assert sc["positive_needs_pilot"] is True and sc["absolute_forecast"] is False
sc2 = sim_conclusion_scope(0.42, "adopt")
assert sc2["ranking_use"] is False
print(f"[✓] OranSim 沙盘：预算亚线性响应 {curve[1]['response_mult']}x、腰部组合最优、正向结论强制实测")
```


---

## ④ 技能关联

- 同席测量配对：[Skill-MarketingSynth-Synthetic-Audience-Calibration](Skill-MarketingSynth-Synthetic-Audience-Calibration.md)——受众保真度门禁是本卡仿真可信度的前置条件，AGT-007 双卡闭环
- 离线 A/B 同族：[Skill-SimGym-Traffic-Grounded-Offline-AB](../02-A_B实验/Skill-SimGym-Traffic-Grounded-Offline-AB.md)——仿真筛选非判决、正向须真人验证的同一红线
- 平台政策仿真参照：[Skill-Platform-Policy-DigitalTwin-Simulation](../15-营销投放分析/Skill-Platform-Policy-DigitalTwin-Simulation.md)——仿真永不替代灰度的治理先例

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中-高——需平台历史语料训练 engagement 预测器，冷启动依赖数据积累 |
| 效果杠杆 | 中-高——发布前排除劣组合省下的预算直接可测；边际质量曲线防过度投放 |
| 风险点 | R² 上限决定只能排序不能预测绝对值（已编码限用）；达人生态漂移使历史语料失效 |
| 母婴适配 | 小红书母婴垂类语料丰富，华语市场验证场域直接适用 |
