---
title: Last-Mile Customer Preference — 末端配送客户偏好：时间窗与集收点选择是双层决策不是约束条件
doc_type: knowledge
module: 18-物流履约
topic: lastmile-customerpreference-bilevel-routing
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.05230
roadmap_phase: phase4
expert_seats:
  - AGT-019
---

# Skill Card: 末端路由客户偏好——消费者不再被动接受配送：偏好驱动的双层优化把「二次配送」变可消除成本

> **论文**：Handling Customer Preferences in Last-Mile Location-Routing: A Bilevel Optimization Approach (2026)
> **arXiv**：2611.05230 | **画布机制**: `C-029 订单履约编排` | **席位**: `AGT-019`
> **反直觉来源**：客户现在明确表达对配送时间窗与取货地点的偏好——企业渐进引入集收点等替代配送选项以增强灵活性、**减少昂贵的二次配送尝试**。论文把问题建模为双层优化：上层是企业路由/选址决策，下层是客户在选项中的偏好选择——**客户偏好不是约束条件而是博弈下层**：你给的选项结构改变了客户的选择，进而改变路由成本。传统把偏好象固定约束处理的方法系统性高估或低估成本。
> **业务桥**：物流席（AGT-019 通途）末端服务层——与司机行为（执行）/选址（网络）/箱型（成本）组成履约纵深闭环第四角。

---

## ① 算法原理

### 核心思想

双层优化：leader（企业）决定集收点网络与时间窗供给，follower（客户）在供给下按自身偏好选——企业的选项设计同时影响满意度与成本，缺失的选项不是「少一种便利」而是「把客户推回高成本的家配」。

### 关键机制

- **偏好显性化**：时间窗/取货点偏好成为输入而非假设。
- **选项结构设计**：集收点布局与密度改变客户选择分布。
- **二次配送消除**：偏好匹配失败的代价是 costly redelivery——匹配是成本中心治理。

### 业务含义

母婴重物（纸尿裤箱装/奶粉整箱）正是集收点 vs 家配偏好分化最明显的品类——重物的家配偏好强但时间窗错配率高。

---

## ② 母婴出海应用案例

**AGT-019 通途的末端服务设计三闸**：母婴家庭配送特征——白天家中常有老人/保姆可收货 vs 白领家庭无人收货的分化。第一闸，**配送偏好显性采集**—— checkout 或会员中心采集时间窗/集收点偏好，重物品类（纸尿裤/奶粉整箱）尤其需要：错误的家配默认造成二次配送+客户抱怨双输——偏好数据是末端路由的资产不是增值；第二闸，**集收点网络选项设计**——集收点密度决定分流率：选项结构=成本结构，低密度集收点网络等于没有这个选项——评估集收点 ROI 时必须计入「减少的二次配送成本+客户留存」而非只算单票价差；第三闸，**失败配送归因复盘**——失败配送按「偏好未采集/选项缺失/执行失败」三类归因：执行失败找司机（联动 DriverMisconduct 卡），偏好未采集找产品，选项缺失找网络规划——混为一谈的失败治理永远无法对症下药。

---

## ③ 代码模板

```python
"""末端服务：偏好采集、选项设计、失败归因"""

def preference_capture(category: str, captured: bool) -> dict:
    """重物品类偏好强制采集"""
    heavy = category in ["纸尿裤", "奶粉整箱", "棉柔巾箱装"]
    if heavy and not captured:
        return {"required": True,
                "rule": "错误的家配默认造成二次配送+客户抱怨双输"}
    return {"required": False}

def locker_roi_eval(locker_cost: float, redelivery_saved: float, retention_value: float) -> dict:
    """集收点 ROI 全口径"""
    total_benefit = redelivery_saved + retention_value
    return {"roi": round(total_benefit / max(locker_cost, 1), 2),
            "rule": "只算单票价差的集收点评估系统性低估价值",
            "note": "低密度集收点网络等于没有这个选项"}

ATTRIBUTION = ["偏好未采集", "选项缺失", "执行失败"]

def failure_attribution(case: dict) -> dict:
    """三类归因对症下药"""
    cause = case.get("cause")
    if cause not in ATTRIBUTION:
        return {"complete": False, "rule": "混为一谈的失败治理永远无法对症下药"}
    owner = {"偏好未采集": "产品", "选项缺失": "网络规划", "执行失败": "司机治理"}[cause]
    return {"complete": True, "owner": owner}

# 场景 1：偏好采集
assert preference_capture("纸尿裤", False)["required"]
assert not preference_capture("湿巾", False)["required"]

# 场景 2：集收点 ROI
r = locker_roi_eval(1000, 600, 800)
assert r["roi"] == 1.4

# 场景 3：失败归因
f = failure_attribution({"cause": "选项缺失"})
assert f["owner"] == "网络规划"
assert not failure_attribution({"cause": "不知道"})["complete"]
print(f"[✓] 末端服务三闸：重物偏好强制、集收点 ROI {r['roi']}、归因到 {f['owner']}")
```


---

## ④ 技能关联

- 同席末端联动：[Skill-DriverMisconduct-LastMile-Productivity](Skill-DriverMisconduct-LastMile-Productivity.md)——执行失败归因此卡的司机治理
- 时效承诺联动：[Skill-DeliveryPromise-Patience-Value-Tradeoff](Skill-DeliveryPromise-Patience-Value-Tradeoff.md)——时间窗偏好是时效承诺的细化
- 定价联动：[Skill-AssortmentControl-MixedLastMile-Pricing](../17-价格优化/Skill-AssortmentControl-MixedLastMile-Pricing.md)——配送选项组合与定价互为杠杆

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——偏好采集需产品配合，集收点依赖市场基础设施 |
| 效果杠杆 | 中高——二次配送率每降 1pp 都是纯利润 |
| 风险点 | 海外市场集收点生态成熟度差异大 |
| 母婴适配 | 重物+规律补货品类的偏好可预测性强，采集 ROI 最高 |
