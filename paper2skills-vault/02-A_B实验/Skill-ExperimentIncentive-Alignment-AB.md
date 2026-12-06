---
title: Experiment Incentive Alignment — 在线实验激励对齐：实验流量稀缺时组合优化忽略人
doc_type: knowledge
module: 02-A_B实验
topic: experiment-incentive-alignment-ab
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2610.05922
roadmap_phase: phase4
expert_seats:
  - AGT-021
---

# Skill Card: 在线实验激励对齐——A/B 流量分配的最大盲点：掌握信息的实验者与追求全局的平台目标错位

> **论文**：Incentive Alignment in Online Experimentation (2026)
> **arXiv**：2610.05922 | **画布机制**: `C-004 实验评估` | **席位**: `AGT-021`
> **反直觉来源**：A/B 测试是平台决策基石，测试流量稀缺下主流文献把瓶颈建模为组合优化——但论文指出被忽略的维度：**掌握本地信息优势的个体实验者通常决定着测试预算怎么花**。实验者对自己的 feature 有最知情的先验，但他们的激励（自己的实验上线/出结果）与平台全局最优（组合价值最大化）错位——纯组合优化假设中央 planner 知道一切，实际上信息分散在实验者手中。**实验流量分配是机制设计问题不只是优化问题**——无视激励的中央调度会被实验者的策略性申报架空。
> **业务桥**：测量席（AGT-021 北辰）实验治理层——与 OPE（部署前评估）组成测量纵深。

---

## ① 算法原理

### 核心思想

实验流量分配的委托-代理结构：平台（委托人）想最大化组合学习价值，实验者（代理人）握有私有先验但追求个人 KPI。机制设计让诚实申报成为最优策略，组合优化才能拿到真实输入。

### 关键机制

- **信息分散**：实验者的本地先验是组合优化的关键输入，但无法被中央直接观察。
- **激励错位**：个人实验出成果的奖励≠平台组合价值——虚报先验抢流量的动机存在。
- **机制对齐**：让诚实申报成为实验者最优策略——先审计激励结构再谈优化算法。

### 业务含义

母婴电商大促季实验流量争夺白热化：搜索/推荐/定价/CRM 各团队抢同一批用户流量——虚报预期收益抢流量的行为让流量分配失真。

---

## ② 母婴出海应用案例

**AGT-021 北辰的实验流量治理三闸**：母婴业务实验密集（搜索/推荐/定价/CRM/物流），大促期间流量是稀缺资源。第一闸，**申报审计与事后问责**——实验申报的预期收益必须留档，实验结束后对照实际效果回溯：连续高估预期的团队下次申报自动降权——没有事后问责的申报制度就是虚报竞赛；第二闸，**流量分配双轨**——探索性流量（全局面包屑，给新人新方向）与验证性流量（给成熟假设）分池管理：全部流量按申报竞争=新手永远没有第一次——双轨制保护探索多样性；第三闸，**交叉实验冲突登记**——实验间的干扰（搜索实验与推荐实验同时改用户体验）必须事前登记冲突矩阵：母婴大促期多团队并行实验，互不登记的实验结果互相污染——归因不清的实验还不如不做。

---

## ③ 代码模板

```python
"""实验流量治理：申报问责、双轨分配、冲突登记"""

def accountability_track(team: str, history: list) -> dict:
    """连续高估自动降权"""
    overestimates = sum(1 for h in history if h.get("predicted", 0) > h.get("actual", 0) * 2)
    weight = max(1.0 - overestimates * 0.2, 0.3)
    return {"team": team, "weight": round(weight, 2),
            "rule": "没有事后问责的申报制度就是虚报竞赛"}

def dual_track(total_traffic: int, explore_ratio: float = 0.2) -> dict:
    """探索/验证双轨"""
    return {"explore": int(total_traffic * explore_ratio), "validate": int(total_traffic * (1 - explore_ratio)),
            "rule": "全部流量按申报竞争=新手永远没有第一次"}

def conflict_registry(exp_a: dict, exp_b: dict) -> dict:
    """干扰实验事前登记"""
    overlap = set(exp_a.get("touches", [])) & set(exp_b.get("touches", []))
    if overlap:
        return {"conflict": True, "overlap": list(overlap),
                "rule": "归因不清的实验还不如不做——大促期必须登记冲突矩阵"}
    return {"conflict": False}

# 场景 1：问责降权
a = accountability_track("搜索组", [{"predicted": 10, "actual": 3}, {"predicted": 8, "actual": 5}])
assert a["weight"] < 1.0

# 场景 2：双轨
d = dual_track(10000)
assert d["explore"] == 2000 and d["validate"] == 8000

# 场景 3：冲突登记
c = conflict_registry({"touches": ["首页", "搜索"]}, {"touches": ["搜索", "详情页"]})
assert c["conflict"] and c["overlap"] == ["搜索"]
print(f"[✓] 实验治理三闸：降权 {a['weight']}、探索池 {d['explore']}、冲突拦截 {c['overlap']}")
```


---

## ④ 技能关联

- 测量纵深联动：[Skill-PFN-OffPolicy-Evaluation-InContext](Skill-PFN-OffPolicy-Evaluation-InContext.md)——流量不够时 OPE 离线补位，激励治理与替代测量双轨
- 增量测量联动：[Skill-GeoExperiment-Structural-MMM-Calibration](../15-营销投放分析/Skill-GeoExperiment-Structural-MMM-Calibration.md)——大实验做不了时的替代测量族
- 搜索测量联动：[Skill-QPP-DistributionShape-RetrievalQuality](../25-搜索流量工程/Skill-QPP-DistributionShape-RetrievalQuality.md)——裸奔修复的优先级需要实验验证闭环

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——申报留档+冲突登记是流程资产 |
| 效果杠杆 | 高——流量错配的机会成本是全部实验投入的折扣 |
| 风险点 | 问责过严抑制探索，需要双轨保护 |
| 母婴适配 | 大促期实验拥堵场景高发，冲突登记价值最大 |
