---
title: Joint Pricing Advertising Sequential LLM — 定价与广告文案的序贯联合决策
doc_type: knowledge
module: 17-价格优化
topic: joint-pricing-advertising-sequential-llm
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2610.09985
roadmap_phase: phase4
expert_seats:
  - AGT-026
---

# Skill Card: Marrying Pricing and Advertising — 价格和文案从来不是两个独立决策

> **论文**：Marrying Pricing and Advertising with LLMs (2026)
> **arXiv**：2610.09985 | **画布机制**: `C-035 定价与促销` | **席位**: `AGT-026`
> **反直觉来源**：定价与广告在传统组织里分属不同决策，但买家看到的是价格+信息的组合包——低价配奢侈品话术或高价配折扣话术都是自残。论文在序贯 posted pricing 框架下让 LLM 联合生成价格与广告文案，仅观察购买反馈学习未知需求；佐证规模：相关 RL 广告文案工作在 10 周、近 35,000 广告主实验中 CTR 提升 6.7%（相对监督模仿模型）。
> **业务桥**：定价促销与商品组合席（AGT-026 衡价）的运营重构——调价决策与广告文案决策在同一张桌子上做，而不是定价组调价、广告组改稿的接力赛。

---

## ① 算法原理

### 核心思想

序贯 posted pricing：卖家重复向到达的买家报价，用购买反馈学习未知需求曲线。经典框架只学价格；本文让 LLM 同时选择价格与广告文案——因为需求本身就是价格的函数乘以信息环境的函数。探索-利用在「价格×文案」联合空间上进行。

### 关键机制

- **联合决策空间**：价格档位 × 文案策略组合探索，而非价格单独探索。
- **购买反馈闭环**：只有转化/未转化二元信号，无需标注需求函数。
- **LLM 先验利用**：LLM 对「什么价格配什么话术」有常识先验，冷启动探索效率高于随机。

### 关键数字

文献佐证：10 周 ~35,000 广告主 RL 文案实验 CTR +6.7%；贷款利率+信件内容联合随机化实验（50,000+ 客户）是联合决策经典先例。

---

## ② 母婴出海应用案例

**AGT-026 衡价的联合运营规约**：母婴品类价格-信息耦合极强——安全座椅降价 15% 配「清仓特惠」话术会摧毁安全信任，同样降幅配「会员回馈」话术则维持高端感。操作规约：第一，**促销决策单一体化**——任何价格调整单必须附带「本次价格对应的沟通话术框架」，审批人同时审价格与叙事；第二，**价格带×话术矩阵探索**——新品上市前 4 周用探索期跑 2-3 个价格点 × 2-3 类话术（功能理性/情感安心/性价比）的轻量组合测试，转化反馈定主攻组合；第三，**禁止半联合**——只改价格不改详情页首屏/广告素材的调价视为半成品决策，效果数据不可归因；第四，反馈闭环——每次联合调整的转化数据回流，沉淀品类级「价格-话术需求弹性」认知。

---

## ③ 代码模板

```python
"""联合定价广告运营：决策单一体化校验、探索矩阵、半联合拦截"""

def promotion_order_gate(price_change: float, messaging_frame: str | None) -> dict:
    """价格调整单必须附话术框架——半联合决策拦截"""
    if price_change != 0 and not messaging_frame:
        return {"approved": False, "reason": "只调价格不配话术=半成品决策，效果不可归因"}
    return {"approved": True}

def exploration_matrix(price_points: list, frames: list, weeks: int = 4) -> dict:
    """探索期矩阵：价格×话术组合格子"""
    cells = [(p, f) for p in price_points for f in frames]
    budget_per_cell = weeks * 7 // len(cells)
    return {"cells": cells, "n_cells": len(cells), "days_per_cell": budget_per_cell,
            "rule": "单格至少 2-3 天数据才可读"}

def combo_attribution(results: dict) -> dict:
    """组合效果归因：找出联合最优而非单维最优"""
    best = max(results.items(), key=lambda kv: kv[1]["cvr"])
    return {"best_combo": best[0], "cvr": best[1]["cvr"],
            "verdict": "价格与话术的最优是联合的——单独最优价配错话术仍输"}

# 场景 1：半联合拦截
g = promotion_order_gate(-0.15, None)
assert not g["approved"]
assert promotion_order_gate(-0.15, "会员回馈叙事")["approved"]

# 场景 2：探索矩阵
m = exploration_matrix([24.99, 27.99, 29.99], ["功能理性", "情感安心"], weeks=4)
assert m["n_cells"] == 6 and m["days_per_cell"] >= 2

# 场景 3：联合最优 ≠ 单维最优
res = {(27.99, "情感安心"): {"cvr": 0.082}, (24.99, "清仓特惠"): {"cvr": 0.061}, (24.99, "情感安心"): {"cvr": 0.075}}
a = combo_attribution(res)
assert a["best_combo"] == (27.99, "情感安心")  # 高价+对话术击败低价
print(f"[✓] 联合定价广告：半成品拦截、{m['n_cells']} 格探索矩阵、联合最优归因")
```


---

## ④ 技能关联

- 同席输入配对：[Skill-EPMRL-Product-Mapping-Price-Monitoring](Skill-EPMRL-Product-Mapping-Price-Monitoring.md)——竞品价格监控是本卡定价决策的输入层
- 定价纵深：[Skill-AIGP-LongTerm-Value-Pricing-Alignment](../06-增长模型/Skill-AIGP-LongTerm-Value-Pricing-Alignment.md)、[Skill-Auction-Pricing-Competence-Benchmark](../06-增长模型/Skill-Auction-Pricing-Competence-Benchmark.md)——长期价值对齐与利润能力基准的定价三卡链
- 文案生成同族：[Skill-EndtoEnd-Agentic-Ad-Production-Consistency](../13-广告分析/Skill-EndtoEnd-Agentic-Ad-Production-Consistency.md)——广告生产一致性在联合决策中的执行侧

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——决策流程重构即可起步，无需系统开发 |
| 效果杠杆 | 高——消除价格-叙事自残是零成本收益 |
| 风险点 | 探索期销量波动（矩阵格子天数控制）；组织惯性（定价/广告两部门） |
| 母婴适配 | 安全信任品类价格叙事敏感度极高，适配度最高级 |
