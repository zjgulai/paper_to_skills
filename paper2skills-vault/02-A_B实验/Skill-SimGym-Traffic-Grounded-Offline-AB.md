---
title: SimGym Traffic-Grounded Offline A/B — 流量接地买家仿真离线实验
doc_type: knowledge
module: 02-A_B实验
topic: simgym-traffic-grounded-offline-ab
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2602.01443
roadmap_phase: phase4
expert_seats:
  - AGT-023
---

# Skill Card: SimGym — 流量接地的离线 A/B 测试系统

> **论文**：SimGym: Traffic-Grounded Browser Agents for Offline A/B Testing in E-Commerce (2026)
> **arXiv**：2602.01443 | **画布机制**: `C-021 持续经营` | **席位**: `AGT-023`
> **反直觉来源**：离线仿真不需要先做多轮对齐训练就能预测真实 UI 变更的效果方向——流量接地的买家画像+cohort 加权会话让实验周期从数周压到一小时内；「先上线分流两周」不再是唯一答案。
> **业务桥**：独立站经营席（AGT-023）的转化实验中枢；母婴独立站主题改版、结账流程变更的低成本前置筛。

---

## ① 算法原理

### 核心思想

A/B 测试是电商 UI 变更评估的金标准，但要分流真实流量、数周才能显著、且有伤害用户体验的风险。SimGym 用 LLM agent 在**真实浏览器**里扮演合成买家跑离线 A/B：从生产交互数据提取**店铺级买家画像与意图分布**，识别行为原型（archetype），按 cohort 加权在控制组与处理组 storefront 上模拟完整会话。验证方法学是亮点——ground truth 来自真实 UI 变更（商家切换主题前后），用**双重机器学习（DML）**剔除季节、促销、新店爬坡等混淆，确认处理效应估计一致后才作为对齐基准。

### 关键机制

- **流量接地而非凭空生成**：买家画像从店铺自身生产数据提取，人口分布与会话意图保持店铺特异性——不是「平均买家」而是「这家店的买家」。
- **cohort 加权会话**：行为原型按真实占比加权采样，避免仿真人口结构失真。
- **无对齐训练即 SOTA**：未做对齐后训练的情况下，agent 已能复现观察到的效果方向变化。

### 关键数字

真实电商平台真实 UI 变更验证：实验周期从数周压缩到**一小时以内**，且对齐率达到 SOTA——无需让真实买家暴露于未验证设计。

---

## ② 母婴出海应用案例

**独立站经营与转化席（AGT-023 自航）的实验前置筛**：母婴独立站的改版决策链——主题改版、结账流程简化、订阅入口前置——每个都涉及转化风险。SimGym 范式落地：从店铺生产数据提取买家画像（新手父母/二胎补货/送礼人群意图分布显著不同），按 cohort 加权跑离线 A/B，只有仿真中方向为正且幅度可观的变更才进入真实流量 A/B。席位红线：**仿真结果是筛选器不是判决书**——离线方向为负可直接否决上线，方向为正仍须小流量真人验证；买家画像必须按店铺自身数据刷新，跨店套用画像会把人口结构失真引入决策；涉及安全信息展示（召回通知/年龄警示）的页面元素禁止纳入「可优化变量」。

---

## ③ 代码模板

```python
"""SimGym 离线实验门禁：cohort 加权、画像新鲜度、仿真筛选非判决红线"""

def cohort_weighted_sample(archetypes: dict, n: int) -> list:
    """按真实占比加权采样买家原型"""
    total = sum(a["share"] for a in archetypes.values())
    counts = {k: round(v["share"] / total * n) for k, v in archetypes.items()}
    return [k for k, c in counts.items() for _ in range(c)]

def freshness_guard(profile_age_days: int, max_age: int = 30) -> dict:
    if profile_age_days > max_age:
        return {"valid": False, "reason": f"买家画像 {profile_age_days} 天未刷新，人口结构或已漂移"}
    return {"valid": True}

def sim_verdict_gate(sim_uplift: float, ci_width: float) -> dict:
    """仿真裁决：负向直接否决；正向仍需真人验证"""
    if sim_uplift < 0:
        return {"decision": "reject", "reason": "仿真负向，直接否决上线"}
    if ci_width > 0.5 * abs(sim_uplift):
        return {"decision": "inconclusive", "reason": "置信区间过宽，补充仿真样本"}
    return {"decision": "human_ab_required", "reason": "仿真正向，进入小流量真人 A/B"}

def safety_element_guard(page_elements: list) -> dict:
    forbidden = {"recall-notice", "age-warning", "safety-certification"}
    hit = forbidden & set(page_elements)
    if hit:
        return {"allowed": False, "reason": f"安全信息元素 {hit} 禁止纳入可优化变量"}
    return {"allowed": True}

arch = {"new-parent": {"share": 0.45}, "restock": {"share": 0.35}, "gift": {"share": 0.20}}
s = cohort_weighted_sample(arch, 100)
assert s.count("new-parent") == 45 and len(s) == 100

assert not freshness_guard(45)["valid"]
assert freshness_guard(7)["valid"]

v1 = sim_verdict_gate(-0.03, 0.01)
assert v1["decision"] == "reject"
v2 = sim_verdict_gate(0.08, 0.02)
assert v2["decision"] == "human_ab_required", "正向仿真必须仍走真人 A/B"

assert not safety_element_guard(["recall-notice", "cta-button"])["allowed"]
assert safety_element_guard(["hero-banner", "cta-button"])["allowed"]
print(f"[✓] SimGym 门禁：cohort 加权 45/35/20、画像 45 天告警、"
      f"负向否决+正向真人验、安全元素冻结")
```

---

## ④ 技能关联

- 同席经营配对：[Skill-MerchantBench-Longterm-Coherence-Eval](../16-智能体工程/Skill-MerchantBench-Longterm-Coherence-Eval.md)——本卡管转化实验、MerchantBench 管长程经营，AGT-023 双卡闭环
- 买家仿真上游：[Skill-Clickstream-Persona-Pipeline](../22-数据采集工程/Skill-Clickstream-Persona-Pipeline.md)——SimPersona 离散买家类型是本卡 archetype 的技术上游
- 实验方法呼应：[Skill-GeoExperiment-Structural-MMM-Calibration](../15-营销投放分析/Skill-GeoExperiment-Structural-MMM-Calibration.md)——DML 混淆剔除与结构估计的因果传统一致

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——需店铺行为数据管道与浏览器 agent 基础设施 |
| 效果杠杆 | 高——实验周期周→小时，迭代速度数量级提升 |
| 风险点 | 仿真-真人分布差距（已编码「筛选非判决」红线）；画像漂移 |
| 母婴适配 | 新手父母/补货/送礼意图分化明显，cohort 加权价值直接 |
