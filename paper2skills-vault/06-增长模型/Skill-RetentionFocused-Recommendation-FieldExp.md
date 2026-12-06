---
title: Retention-Focused Recommendation — 留存导向推荐：即时参与信号优化错配长期留存，Wantedly 在线实验
doc_type: knowledge
module: 06-增长模型
topic: retentionfocused-recommendation-fieldexp
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2609.01652
roadmap_phase: phase4
expert_seats:
  - AGT-034
---

# Skill Card: 并非所有匹配都等值——双边平台推荐优化即时参与信号是在透支留存，Wantedly 实地实验证据

> **论文**：Not All Matches Are Equally Valuable: An Online Experiment of Retention-Focused Recommendation in a Job-Matching Platform (2025)
> **arXiv**：2609.01652 | **画布机制**: `C-018 用户留存` | **席位**: `AGT-034`
> **反直觉来源**：双边匹配平台的推荐系统通常优化即时参与信号——点击率、回复率、成功匹配总数。Wantedly（求职平台）在线实验证明这种优化与长期留存错配：**并非所有匹配都等值**——有些匹配即时信号漂亮但用户很快流失，有些匹配即时信号平平但带来长期留存。把推荐目标从即时参与改为留存导向后实验验证可行。**优化 CTR 的推荐系统在系统性透支用户生命周期**——留存才是双边平台的复利资产。
> **业务桥**：CRM 席（AGT-034 续缘）留存测量层——与 R24 RepurchaseRationale（复购理由）组成留存纵深。

---

## ① 算法原理

### 核心思想

推荐目标函数错位：即时参与信号（点击/回复）易测但短视，留存难测但才是价值——把留存预测作为排序目标而非参与信号，双边平台实验验证。

### 关键机制

- **匹配价值分层**：同是「成功匹配」，留存价值分布差异巨大。
- **即时指标陷阱**：CTR/回复率优化挤压长期价值匹配的空间。
- **留存导向重排**：目标函数换留存预测，在线实验验证。

### 业务含义

母婴电商同理：推「便宜大包装纸尿裤」即时转化好，推「适合月龄的细分产品」留存价值高——推荐目标错位在母婴这种信任驱动复购的品类代价更高。

---

## ② 母婴出海应用案例

**AGT-034 续缘的留存导向推荐三闸**：母婴复购是生意基本盘——奶粉纸尿裤按周期补货，留存价值远超单次转化。第一闸，**推荐目标函数审计**——拉取推荐系统的实际优化目标：是 CTR/转化率还是复购/留存——母婴品类按即时转化优化的推荐会推高「低价引流款」挤压「高留存口碑款」——目标函数错位在报表上 invisible，只有分层复盘才可见；第二闸，**匹配价值分层标签**——建立 SKU 级的「留存价值分」：历史购买该 SKU 用户的 90 天留存率/复购率——推荐排序时留存价值分作为加权项而非转化率唯一目标：低价引流款可以有，但不能让它挤占全部流量位；第三闸，**实验周期覆盖复购周期**——母婴复购周期 30-90 天，推荐实验只跑 2 周根本看不到留存差异：留存导向实验的周期必须覆盖至少一个复购周期——短周期实验天然偏向即时信号，这是实验设计的系统性偏差。

---

## ③ 代码模板

```python
"""留存导向推荐：目标审计、价值分层、周期对齐"""

def objective_audit(ranking_features: list) -> dict:
    """即时目标独大=错位"""
    retention_signals = [f for f in ranking_features if f in ["复购率", "90天留存", "留存价值分"]]
    if not retention_signals:
        return {"aligned": False,
                "rule": "母婴品类按即时转化优化的推荐推高引流款挤压口碑款——目标错位在报表上 invisible"}
    return {"aligned": True}

def retention_value_tag(sku: str, cohort_retention_90d: float, weight_in_ranking: float) -> dict:
    """SKU 留存价值分入排序"""
    return {"sku": sku, "retention_value": cohort_retention_90d,
            "ranking_weight": weight_in_ranking,
            "rule": "低价引流款可以有，但不能挤占全部流量位"}

def experiment_duration_gate(category_repurchase_days: int, planned_days: int) -> dict:
    """实验周期≥一个复购周期"""
    if planned_days < category_repurchase_days:
        return {"valid": False, "min_days": category_repurchase_days,
                "rule": "短周期实验天然偏向即时信号——实验设计的系统性偏差"}
    return {"valid": True}

# 场景 1：目标审计
assert not objective_audit(["CTR", "转化率", "UV价值"])["aligned"]
assert objective_audit(["CTR", "留存价值分"])["aligned"]

# 场景 2：价值分层
t = retention_value_tag("SKU-奶粉A", 0.68, 0.3)
assert t["retention_value"] == 0.68

# 场景 3：周期门禁
assert not experiment_duration_gate(60, 14)["valid"]
assert experiment_duration_gate(60, 90)["valid"]
print(f"[✓] 留存推荐三闸：目标对齐审计、留存分 {t['retention_value']}、14 天实验拦截")
```


---

## ④ 技能关联

- 复购理由联动：[Skill-RepurchaseRationale-Evidence-NextBasket](Skill-RepurchaseRationale-Evidence-NextBasket.md)——留存目标与理由证据是复购链两端
- CRM 消息联动：[Skill-Agentic-Messaging-Retention-Effect-Measure](Skill-Agentic-Messaging-Retention-Effect-Measure.md)——消息留存测量与推荐留存测量同族
- 实验治理联动：[Skill-ExperimentIncentive-Alignment-AB](../02-A_B实验/Skill-ExperimentIncentive-Alignment-AB.md)——长周期实验更需要流量治理配合

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——留存价值分需要队列数据积累 |
| 效果杠杆 | 极高——母婴复购盘是生意基本盘 |
| 风险点 | 短期转化数字可能承压，需要管理层预期对齐 |
| 母婴适配 | 周期补货品类（奶粉/纸尿裤）是留存导向收益最大类目 |
