---
title: PFN Off-Policy Evaluation — 离线策略评估：上线前用日志数据预估策略效果，A/B 流量的减压阀
doc_type: knowledge
module: 02-A_B实验
topic: pfn-offpolicy-evaluation-incontext
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2610.34035
roadmap_phase: phase4
expert_seats:
  - AGT-021
---

# Skill Card: 上下文内离线策略评估——部署前评估昂贵或不安全时，PFN 用日志数据给策略打预审分

> **论文**：Prior-Data Fitted Networks for In-Context Off-Policy Evaluation (2026)
> **arXiv**：2610.34035 | **画布机制**: `C-004 实验评估` | **席位**: `AGT-021`
> **反直觉来源**：在线实验昂贵或不安全（医疗/辅导/广告/出行）时，部署前评估（OPE）是必需品。OPE 文献发展了重要性采样、双稳健、边缘比率估计等一系列方法——论文用 Prior-Data Fitted Networks 做**上下文内 OPE**：不训练新模型，把历史日志作为上下文直接推断候选策略的效果。**OPE 的工程意义：它是 A/B 流量的减压阀**——弱策略在离线就被淘汰，实验流量只留给有希望的候选。
> **业务桥**：测量席（AGT-021 北辰）测量纵深第二腿——与实验激励治理（R26 卡 7）配对：治理解决「谁该得到流量」，OPE 解决「流量不够怎么办」。

---

## ① 算法原理

### 核心思想

OPE 估计「如果当时用策略 B 而不是实际执行的策略 A，结果会怎样」——用日志数据（上下文-动作-奖励三元组）评估候选策略，无需上线。PFN 把估计变成上下文学习：给模型日志作为 prompt 式上下文，直接输出评估。

### 关键机制

- **反事实评估**：从观测日志推断未执行策略的效果。
- **免训练上下文推理**：候选策略评估即插即用。
- **与激励治理互补**：治理防止虚报抢流量，OPE 减少流量需求本身。

### 业务含义

母婴推荐/定价/搜索策略迭代快但实验流量有限——OPE 预审把「明显不行」的策略挡在流量门外。

---

## ② 母婴出海应用案例

**AGT-021 北辰的 OPE 预审三闸**：母婴实验流量稀缺（大促期尤甚），且某些实验有安全风险（定价实验伤价格心智、推荐实验伤信任）。第一闸，**日志资产化**——OPE 的前提是高质量日志：上下文（用户/场景特征）、执行动作、结果三元组完整记录——日志缺动作或缺上下文的业务线无法做任何离线评估，日志规范是测量基建的第一块砖；第二闸，**预审分层制**——候选策略分三级：OPE 强烈负向=直接淘汰、OPE 中性=小规模验证、OPE 正向=优先排队——预审不是替代实验而是排序器，把最贵的流量留给胜率最高的候选；第三闸，**OPE 置信度诚实报告**——OPE 估计有置信区间，覆盖不足时（新策略与历史数据分布差异大）估计不可信：分布外策略必须标注「OPE 不适用」而非硬给一个数字——假装精确的 OPE 比没有 OPE 更危险。

---

## ③ 代码模板

```python
"""OPE 预审：日志资产、分层、置信诚实"""

def logging_asset_gate(log_sample: dict) -> dict:
    """三元组完整性"""
    required = ["context", "action", "reward"]
    missing = [k for k in required if k not in log_sample]
    if missing:
        return {"asset": False, "missing": missing,
                "rule": "日志缺动作或缺上下文的业务线无法做任何离线评估"}
    return {"asset": True}

def triage(ope_score: float) -> str:
    """预审三级分层"""
    if ope_score < -0.1:
        return "直接淘汰"
    if ope_score < 0.1:
        return "小规模验证"
    return "优先排队"

def honest_report(policy_divergence: float) -> dict:
    """分布外策略标注不适用"""
    if policy_divergence > 0.5:
        return {"applicable": False,
                "rule": "假装精确的 OPE 比没有 OPE 更危险——分布外必须标注"}
    return {"applicable": True, "confidence": "区间报告"}

# 场景 1：日志资产
assert not logging_asset_gate({"context": {}, "reward": 1})["asset"]
assert logging_asset_gate({"context": {}, "action": "a", "reward": 1})["asset"]

# 场景 2：预审分层
assert triage(-0.2) == "直接淘汰"
assert triage(0.0) == "小规模验证"
assert triage(0.3) == "优先排队"

# 场景 3：置信诚实
assert not honest_report(0.8)["applicable"]
assert honest_report(0.2)["applicable"]
print(f"[✓] OPE 三闸：日志资产门禁、{triage(-0.2)}/{triage(0.3)} 分层、分布外诚实标注")
```


---

## ④ 技能关联

- 实验治理配对：[Skill-ExperimentIncentive-Alignment-AB](Skill-ExperimentIncentive-Alignment-AB.md)——治理决分配、OPE 减需求，流量问题双轨解法
- 离线审计联动：[Skill-OfflineRL-Feasibility-Audit-SupplyOps](../04-供应链/Skill-OfflineRL-Feasibility-Audit-SupplyOps.md)——离线数据可行性审计是 OPE 前置
- 留存测量联动：[Skill-RetentionFocused-Recommendation-FieldExp](../06-增长模型/Skill-RetentionFocused-Recommendation-FieldExp.md)——留存实验周期长，OPE 预审价值放大

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中高——需要日志规范+估计方法工程化 |
| 效果杠杆 | 高——实验流量利用率的结构性提升 |
| 风险点 | 分布外误用是最大陷阱，需强制置信报告 |
| 母婴适配 | 大促流量稀缺+信任敏感品类，预审价值双倍 |
