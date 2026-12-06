---
title: Dynamic Markdown Perishable Exit Strategy — 易逝品清仓降价：浪费减少与盈利性的节拍器
doc_type: knowledge
module: 17-价格优化
topic: markdown-perishable-exit-strategy
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2608.23046
roadmap_phase: phase4
expert_seats:
  - AGT-017
---

# Skill Card: Dynamic Markdown — 清仓降价的本质不是降多少，而是什么时候开始降

> **论文**：Dynamic Markdown Strategies for Perishable Products: Waste Reduction versus Profitability (2026)
> **arXiv**：2608.23046 | **画布机制**: `C-029 供给与交付准备` | **席位**: `AGT-017`
> **反直觉来源**：全球约三分之一的食物产量（约 13 亿吨、价值约 1 万亿美元）每年被浪费，其中下游供应链占相当比例；易逝品类的增长持续跑赢多数零售细分——浪费与增长并存不是悖论而是定价节奏失败的证据。动态降价的核心张力：降价越早越狠，浪费越少但毛利越薄；降价越晚越保守，毛利保住了但报废吞掉一切。**退出策略的最优解是节拍而非幅度**。
> **业务桥**：库存与商品生命周期席（AGT-017 衡仓）的退出策略方法论——SKU 生命周期末端的降价节奏设计，把「报废」从默认结局变成被管理的少数派。

---

## ① 算法原理

### 核心思想

易逝品的库存价值随时间衰减且存在硬期限（保质期/季节性/款式周期）。动态 markdown 在有限时域内选择降价时点与深度，权衡即时变现与报废风险。论文对比不同 markdown 策略在浪费减少与盈利性两个目标上的表现——两目标结构性冲突，策略选择即价值观选择。

### 关键机制

- **时间衰减价值**：库存不是静态资产而是融化中的冰。
- **节拍重于幅度**：首次降价时点的影响大于降价深度。
- **浪费-盈利张力**：两目标不可同时最优，需要显式权重决策。

### 关键数字

全球 1/3 食物产量浪费（13 亿吨/年、约 1 万亿美元）；下游供应链占显著比例；易逝品类增长跑赢大盘。

---

## ② 母婴出海应用案例

**AGT-017 衡仓的退出策略规约**：母婴品类虽非生鲜，但「准易逝」属性普遍——纸尿裤尺码生命周期（宝宝长大即报废）、季节性款式（圣诞/夏款）、配方/包装迭代（旧版清仓）、保质期敏感品（奶粉/辅食）。操作规约：第一，**退出时钟显性化**——每个 SKU 上架即登记「退出时钟」（季节终点/尺码段终点/迭代排期），库存评估必须对照剩余时钟而非无限期假设；第二，**节拍先于幅度**——首次降价触发线设为时钟剩余 1/3 处而非滞销后，降价深度保守（10-15%）但节拍紧凑（2-3 周一档），优于一次性砍到 40%；第三，**浪费-盈利权重显式决策**——清仓策略评审单必须写明本次权重（保毛利优先/清库优先），大促前备货失误的清仓与正常生命周期末的清仓用不同权重；第四，**报废记账**——报废损失按月计入 SKU 损益表，让「不决策的默认报废」显性出血。

---

## ③ 代码模板

```python
"""清仓退出运营：退出时钟、节拍触发线、权重显式、报废记账"""

def exit_clock_register(sku: str, lifecycle_end_weeks: int) -> dict:
    """上架即登记退出时钟"""
    return {"sku": sku, "clock_weeks": lifecycle_end_weeks,
            "rule": "库存评估对照剩余时钟而非无限期假设"}

def markdown_trigger(clock_total: int, clock_remaining: int, inventory: int) -> dict:
    """首次降价触发：时钟剩 1/3 而非滞销后"""
    threshold = clock_total / 3
    triggered = clock_remaining <= threshold and inventory > 0
    return {"triggered": triggered, "threshold_weeks": round(threshold, 1),
            "rule": "节拍先于幅度：早降浅降优于晚降深砍"}

def markdown_cadence_eval(first_markdown_week: int, depth: float, interval_weeks: int) -> dict:
    """节拍紧凑浅降 vs 一次深砍"""
    style = "节拍型" if depth <= 0.15 and interval_weeks <= 3 else "深砍型"
    return {"style": style,
            "verdict": "推荐" if style == "节拍型" else "报废风险高——时钟末端无再降空间"}

def scrap_accounting(sku: str, scrap_value: float) -> dict:
    """报废计入 SKU 损益——默认报废显性出血"""
    return {"sku": sku, "scrap_loss": scrap_value, "charged": True,
            "rule": "不决策的报废=隐性亏损，记账使其显性"}

# 场景 1：时钟触发
t = markdown_trigger(30, 9, 500)
assert t["triggered"] and t["threshold_weeks"] == 10.0
assert not markdown_trigger(30, 15, 500)["triggered"]

# 场景 2：节拍优于深砍
c = markdown_cadence_eval(20, 0.12, 2)
assert c["style"] == "节拍型"
assert markdown_cadence_eval(27, 0.40, 1)["verdict"].startswith("报废风险")

# 场景 3：报废记账
s = scrap_accounting("纸尿裤M码旧版", 12000)
assert s["charged"]
print(f"[✓] 清仓退出：时钟触发线 {t['threshold_weeks']}w、节拍型推荐、报废显性记账")
```


---

## ④ 技能关联

- 同席配置配对：[Skill-ORLA-MultiWarehouse-Allocation-SolverVerified](../04-供应链/Skill-ORLA-MultiWarehouse-Allocation-SolverVerified.md)——配置管「进」、清仓管「出」，生命周期两端闭环
- 定价机制同族：[Skill-Joint-Pricing-Advertising-Sequential-LLM](Skill-Joint-Pricing-Advertising-Sequential-LLM.md)——降价话术同样不可半联合
- 预测上游：[Skill-JointSalesInventory-Forecasting-MultiTask](../04-供应链/Skill-JointSalesInventory-Forecasting-MultiTask.md)——积压主导信号触发退出时钟提前

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——时钟登记与触发线纯运营规则 |
| 效果杠杆 | 高——报废显性化+节拍优化直接改善毛利结构 |
| 风险点 | 过早降价蚕食正价销售（触发线需品类校准） |
| 母婴适配 | 尺码/季节/迭代三重准易逝属性，适配度最高级 |
