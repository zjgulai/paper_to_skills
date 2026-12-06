---
title: Return Cost Sharing Policy — 谁为退货买单：成本分担政策如何改变广告位价值
doc_type: knowledge
module: 17-价格优化
topic: returncostsharing-policy-advertising
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.22370
roadmap_phase: phase4
expert_seats:
  - AGT-026
---

# Skill Card: Who Pays for Returns — 前排曝光吸引试用，但留住的更少：退货成本分担逆转广告位逻辑

> **论文**：Who Pays for Product Returns? Advertising and Return Policies (2026)
> **arXiv**：2611.22370 | **画布机制**: `C-035 定价与促销` | **席位**: `AGT-026`
> **反直觉来源**：平台决定消费者、商家、平台三方如何分担退货成本——这不是售后政策细节而是**改变广告位价值结构的变量**。核心机制：更早的曝光位吸引更多试用（trial），但**留住的比例反而更小**——前排引来的是低匹配度的冲动试穿者，退货率结构性更高。当退货成本主要由商家承担时，抢前排等于高价购买高退货流量；当消费者承担更多时，前排价值反而上升。**广告位估值必须先问退货谁买单**。
> **业务桥**：定价促销席（AGT-026 衡价）的政策敏感定价——退货成本分担规则是广告 ROI 计算的隐藏参数，规则一变全盘重算。

---

## ① 算法原理

### 核心思想

消费者先检查再试用再退货的决策链下，曝光位置影响的不只是转化量还有客流结构：前排吸引 marginal 试用者（匹配度低、退货率高）。退货成本在消费者/商家/平台间的分配比例改变各方的位置竞价激励——商家承担退货成本时，高退货率类目的前排价值被退货成本侵蚀。

### 关键机制

- **试用-留存悖论**：更早曝光吸引更多试用但留住比例更小。
- **客流结构效应**：位置改变的是买家构成而非仅买家数量。
- **分担-竞价联动**：退货成本分担比例改变位置的真实净价值。

### 关键数字

中国服装零售商活动记录实证的行为文档化（2025）；平台佣金+显眼展位售卖的均衡分析。

---

## ② 母婴出海应用案例

**AGT-026 衡价的政策敏感三算**：母婴品类退货率分层极端——尺码型（童装/童鞋）退货率 20-30%、标品（奶粉/纸尿裤）<5%。第一算，**类目退货率修正位置价值**——童装抢类目大词前排前必须把退货成本打进 ROI：假设转化 100 单退货 25 单，退货成本（运费+折旧+二次销售损失）每单 8 美元，则真实获客成本虚低 20%——**按名义 ROI 竞价高退货流量等于主动亏损**；第二算，**平台政策变更追踪**——Amazon/平台退货政策（谁付退货运费/免费退货门槛）每次调整都是重算信号：消费者承担增加→冲动试用减少→前排流量质量提升→可加价抢位；商家承担增加→反向操作；第三算，**试用型产品设计**——尺码型商品主动设计「降低试错成本」的结构（详细尺码表/试穿视频/尺码推荐工具），把 marginal 试用者转化为 informed 买家，比退出前排竞争更优——**客流结构可以被内容设计改变**。

---

## ③ 代码模板

```python
"""政策敏感定价：退货修正 ROI、政策变更重算、试用结构优化"""

def return_adjusted_roi(conversions: int, return_rate: float, margin: float,
                        return_cost: float, ad_spend: float) -> dict:
    """名义 ROI 必须按退货成本修正"""
    kept = conversions * (1 - return_rate)
    real_profit = kept * margin - conversions * return_rate * return_cost
    nominal_profit = conversions * margin
    return {"real_roi": round(real_profit / ad_spend, 2), "nominal_roi": round(nominal_profit / ad_spend, 2),
            "rule": "按名义 ROI 竞价高退货流量=主动亏损"}

def policy_shift_signal(old_payer: str, new_payer: str) -> dict:
    """退货成本分担变更=位置价值重算信号"""
    if old_payer == "consumer" and new_payer == "seller":
        return {"action": "下调高退货类目前排出价", "rule": "商家承担增加→前排净价值下降"}
    if old_payer == "seller" and new_payer == "consumer":
        return {"action": "可加价抢位", "rule": "消费者承担增加→冲动试用减少→流量质量提升"}
    return {"action": "monitor"}

def trial_structure_score(features: dict) -> dict:
    """降低试错成本的内容结构"""
    score = sum(1 for k in ["size_chart", "tryon_video", "size_recommender"] if features.get(k))
    return {"score": score, "verdict": "达标" if score >= 2 else "尺码型商品前排竞价前置条件不足",
            "rule": "客流结构可以被内容设计改变——比退出竞争更优"}

# 场景 1：童装真实 ROI 腰斩
r = return_adjusted_roi(conversions=100, return_rate=0.25, margin=20, return_cost=8, ad_spend=500)
assert r["real_roi"] == round((75*20 - 100*0.25*8) / 500, 2) == 2.6
assert r["nominal_roi"] == 4.0 and r["real_roi"] < r["nominal_roi"]

# 场景 2：政策信号
assert "下调" in policy_shift_signal("consumer", "seller")["action"]

# 场景 3：试用结构
t = trial_structure_score({"size_chart": 1, "tryon_video": 1})
assert t["verdict"] == "达标"
print(f"[✓] 政策敏感三算：真实 ROI {r['real_roi']} vs 名义 {r['nominal_roi']}、政策重算、试用结构")
```


---

## ④ 技能关联

- 退货耦合上游：[Skill-Robust-Inventory-Advertising-Under-Returns](../04-供应链/Skill-Robust-Inventory-Advertising-Under-Returns.md)——净需求补货与退货成本分担的供需双侧
- 凭证打假下游：[Skill-FraudBench-Refund-Evidence-Fake-Detection](../18-物流履约/Skill-FraudBench-Refund-Evidence-Fake-Detection.md)——退货成本的欺诈放大器
- 同席竞价联动：[Skill-SellerCompetition-Commission-Ranking-Pricing](Skill-SellerCompetition-Commission-Ranking-Pricing.md)——位置价值的成本侧修正

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——ROI 修正系数与政策追踪是分析纪律 |
| 效果杠杆 | 高——尺码型类目名义/真实 ROI 差可达 35%+ |
| 风险点 | 退货成本分项计量精度（运费/折旧/再售损失） |
| 母婴适配 | 童装童鞋高退货+标品低退货的极端分层，修正价值最大 |
