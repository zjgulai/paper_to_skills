---
title: Seller Competition Commission Ranking — 卖家佣金竞价下的定价与排名联合博弈
doc_type: knowledge
module: 17-价格优化
topic: sellercompetition-commission-ranking-pricing
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2509.13462
roadmap_phase: phase4
expert_seats:
  - AGT-026
---

# Skill Card: Seller Competition — 排名位不是免费午餐：佣金、定价、cascade 点击的三角博弈

> **论文**：Strategic Pricing and Ranking in Recommendation Systems with Seller Competition (2025)
> **arXiv**：2509.13462 | **画布机制**: `C-035 定价与促销` | **席位**: `AGT-026`
> **反直觉来源**：卖家为曝光向平台战略性让佣，平台为每个顾客策划排名菜单与价格——直觉上「让佣换排名」是线性交易，但论文的 Stackelberg 博弈分析揭示：**cascade 点击模型下位置与价格互相作用**——前排位置的转化优势可以被高定价抵消，而均衡动态呈现振荡（oscillatory）特征：卖家佣金出价循环往复不收敛，µ-connected 均衡环才是稳定解。探索概率高达 0.4 时极限博弈仍可近似原博弈（差异仅约 2.54%）。
> **业务桥**：定价促销与商品组合席（AGT-026 衡价）的竞争位定价——排名位价值不能脱离定价孤立评估，曝光竞价的 ROI 必须把位置×价格的相互作用算进去。

---

## ① 算法原理

### 核心思想

平台-卖家 Stackelberg 博弈：卖家先出佣金（抢排名），平台后定菜单排序与价格。cascade 点击模型下顾客顺序浏览，位置靠前提升点击概率但高价抑制转化——两者的乘积才决定收益。均衡不是静态点而是振荡环：卖家竞价互相超越，佣金出价周期性循环。

### 关键机制

- **位置×价格乘积**：前排点击优势可被高价抵消——孤立看任一个都错。
- **振荡均衡**：佣金竞价不收敛于静态点而是循环——竞争者互相反超。
- **探索鲁棒性**：探索概率 0.4 时近似差异仅 2.54%——随机扰动不破坏结构。

### 关键数字

cascade 点击+Stackelberg 博弈；探索概率 0.4 下近似误差约 2.54%。

---

## ② 母婴出海应用案例

**AGT-026 衡价的竞争位三律**：母婴标品（奶粉/纸尿裤）是佣金与广告竞价最激烈的类目。第一律，**位置-价格联算**——评估广告位/秒杀位价值时必须联算：前排曝光放大流量但你的定价相对竞品高 5% 时，cascade 模型下前排反而放大了「比价流失」——**位置是放大器，放大的是价格竞争力而非绝对销量**；第二律，**竞价振荡预算**——头部词的广告竞价呈现周期性（对手白天超你、你夜里反超），不要用静态出价打振荡市场：预算按周期节奏分配，在对手预算耗尽时段（月末/周日）加码收割而非全天硬顶；第三律，**让佣-定价转移矩阵**——参与平台活动（让佣/让利换资源位）前算清转移矩阵：让出的佣金点数是否被排名提升带来的转化增益覆盖，且增益测算必须按 cascade 位置效应递减（第 1 位与第 3 位的点击差异是非线性的）——线性外排名价值是最常见错误。

---

## ③ 代码模板

```python
"""竞争位定价：位置×价格联算、振荡期预算节奏、让佣转移矩阵"""

def position_price_matrix(position: int, price_index: float) -> dict:
    """位置是放大器——放大的是价格竞争力"""
    click_weight = {1: 1.0, 2: 0.6, 3: 0.4}.get(position, 0.25)
    competitive = price_index <= 1.05  # 相对竞品溢价 ≤5%
    effective = click_weight if competitive else click_weight * 0.5
    return {"effective_exposure": round(effective, 3),
            "rule": "前排+高价=放大比价流失" if not competitive and position == 1 else "联算通过"}

def oscillation_budget(hourly_competitor_spend: list) -> dict:
    """振荡市场按节奏分配而非全天硬顶"""
    low_hours = [h for h, s in enumerate(hourly_competitor_spend) if s < 0.5 * max(hourly_competitor_spend)]
    return {"attack_hours": low_hours,
            "rule": "对手预算低谷加码收割——静态出价打不赢振荡市场"}

def commission_transfer(commission_cost: float, position_gain: int, price_index: float) -> dict:
    """让佣换位的转移矩阵"""
    pos_effect = {1: 2.5, 2: 1.5, 3: 1.0}.get(position_gain, 0.8)
    if price_index > 1.05:
        pos_effect *= 0.5  # 高价折损
    gain = pos_effect - 1.0
    return {"net_positive": gain * 100 > commission_cost, "gain_pct": round(gain * 100, 1),
            "rule": "cascade 位置效应非线性——线性外推排名价值是最常见错误"}

# 场景 1：前排+高价被折损
m = position_price_matrix(1, 1.08)
assert m["effective_exposure"] == 0.5
assert position_price_matrix(1, 1.0)["effective_exposure"] == 1.0

# 场景 2：振荡预算
o = oscillation_budget([100, 100, 30, 30, 100])
assert o["attack_hours"] == [2, 3]

# 场景 3：转移矩阵
t = commission_transfer(commission_cost=8, position_gain=1, price_index=1.0)
assert t["net_positive"] and t["gain_pct"] == 150.0
print(f"[✓] 竞争位三律：联算（前排高价折半）、振荡收割 {o['attack_hours']}、转移矩阵 +{t['gain_pct']:.0f}%")
```


---

## ④ 技能关联

- 同席联合决策：[Skill-Joint-Pricing-Advertising-Sequential-LLM](Skill-Joint-Pricing-Advertising-Sequential-LLM.md)——定价×话术×竞价的决策单一体化
- 同席比价基础：[Skill-EPMRL-Product-Mapping-Price-Monitoring](Skill-EPMRL-Product-Mapping-Price-Monitoring.md)——价格指数计算依赖正确的同款映射
- 退货政策联动：[Skill-ReturnCostSharing-Policy-Advertising](Skill-ReturnCostSharing-Policy-Advertising.md)——成本分担与广告位竞价的政策经济学双联

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——联算与节奏分配是分析框架 |
| 效果杠杆 | 中高——标品类目广告竞价浪费率普遍 20%+ |
| 风险点 | cascade 参数需按类目实测校准 |
| 母婴适配 | 奶粉纸尿裤标品竞价白热化，适配度最高级 |
