---
title: Delivery Promise Patience Value — 配送时效承诺的隐性成本：5 分钟耐心换 30% 里程
doc_type: knowledge
module: 18-物流履约
topic: delivery-promise-patience-value-tradeoff
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2510.19066
roadmap_phase: phase4
expert_seats:
  - AGT-019
---

# Skill Card: Value of Patience — 8 百万订单实证：配送慢 5 分钟，里程降 30%、碳排放降 20%

> **论文**：The Value of Patience in Online Grocery Shopping (MIT Senseable City Lab, 2025)
> **arXiv**：2510.19066 | **画布机制**: `C-029 订单履约编排` | **席位**: `AGT-019`
> **反直觉来源**：电商竞逐「越来越快」的配送承诺被视为纯收益，但论文用迪拜 800 万+ 杂货订单的网络科学分析揭示：**仅允许配送时间多 5 分钟，日配送里程减少约 30%、生命周期 CO2 排放减少 20%**。时效承诺每压缩一分钟都在以非线性成本购买——而消费者对该 marginal 分钟的感知价值远低于其履约成本。
> **业务桥**：物流与关务席（AGT-019 通途）的时效承诺定价——承诺不是越快越好，而是要算清「每分钟时效的边际成本曲线」。

---

## ① 算法原理

### 核心思想

配送时效与履约成本的关系是高度非线性的：承诺越紧，车辆路径规划的调度自由度越低，无法攒单顺路，里程成本指数上升。论文用网络科学方法建模「时间弹性」的系统价值——微小的时间让步换来巨大的网络效率。

### 关键机制

- **时间弹性边际价值**：+5 分钟 → 里程 -30%、CO2 -20%——边际成本曲线陡峭段。
- **攒单效应**：调度自由度是里程效率的核心变量，时效承诺直接约束自由度。
- **便利-成本权衡**：消费者感知的边际便利 vs 履约网络的边际成本，存在错配。

### 关键数字

800 万+ 杂货订单（迪拜）；+5 分钟 → 里程 -30%、CO2 -20%。

---

## ② 母婴出海应用案例

**AGT-019 通途的时效承诺三算**：母婴品类时效敏感分层——奶粉纸尿裤是「断粮型」急需、玩具服饰是「期待型」可等。第一算，**分层时效承诺**——按品类甚至按 SKU 设置差异化承诺：断粮型（奶粉/纸尿裤/药品）保快、期待型（玩具/服饰/大件）主动给「慢选项」，慢选项必须配激励（运费减免/积分），把患者用价格筛出来；第二算，**承诺成本透明化**——每档时效承诺（次日/两日/三日）背后算清履约边际成本：海外仓截单时间、尾程 carrier 的攒单自由度，**承诺写进 listing 前先过成本关，不是转化部门单方面能拍的**；第三算，**大促时效反向操作**——大促期间主动放宽承诺时效并显性告知（「黑五订单预计+2 天」），用确定性预期换履约网络喘息——隐性超时（承诺快但做不到）的差评代价远高于显性放宽。

---

## ③ 代码模板

```python
"""时效承诺分层：品类分层、成本门槛、大促显性放宽"""

TIER_MAP = {"奶粉": "critical", "纸尿裤": "critical", "药品": "critical",
            "玩具": "flexible", "服饰": "flexible", "大件家具": "flexible"}

def promise_tier(category: str) -> dict:
    """断粮型保快、期待型给慢选项+激励"""
    tier = TIER_MAP.get(category, "flexible")
    return {"tier": tier,
            "promise": "fast" if tier == "critical" else "fast-or-slow-choice",
            "rule": "慢选项必须配激励——用价格把患者筛出来" if tier == "flexible" else "保快无妥协"}

def promise_cost_gate(promise_days: int, marginal_cost_per_day: dict) -> dict:
    """承诺进 listing 前过成本关"""
    cost = marginal_cost_per_day.get(promise_days)
    baseline = marginal_cost_per_day.get(3, 1.0)
    ratio = cost / baseline if cost else None
    return {"approved": ratio is not None and ratio < 2.0, "cost_ratio": ratio,
            "rule": "时效每压一天的边际成本非线性上升——不是转化部门单方面能拍的"}

def peak_season_promise(is_peak: bool) -> dict:
    """大促显性放宽优于隐性超时"""
    if is_peak:
        return {"action": "explicit-relax", "notice": "大促订单预计+2天",
                "rule": "隐性超时的差评代价远高于显性放宽"}
    return {"action": "standard"}

# 场景 1：分层
p = promise_tier("奶粉")
assert p["promise"] == "fast"
assert promise_tier("玩具")["promise"] == "fast-or-slow-choice"

# 场景 2：成本门禁
c = promise_cost_gate(1, {1: 3.0, 2: 1.5, 3: 1.0})
assert c["cost_ratio"] == 3.0 and not c["approved"]
assert promise_cost_gate(2, {1: 3.0, 2: 1.5, 3: 1.0})["approved"]

# 场景 3：大促放宽
assert peak_season_promise(True)["action"] == "explicit-relax"
print(f"[✓] 时效分层：断粮保快、成本门禁（次日成本 {c['cost_ratio']:.1f}x 被拒）、大促显性放宽")
```


---

## ④ 技能关联

- 履约编排同席：[Skill-RMFS-OrderRack-Joint-Optimization](Skill-RMFS-OrderRack-Joint-Optimization.md)——仓内效率与时效承诺是履约成本方程的两端
- 预警机制：[Skill-SupChain-Disruption-EarlyWarning-MinimalShare](../04-供应链/Skill-SupChain-Disruption-EarlyWarning-MinimalShare.md)——中断期时效承诺调整的预案联动
- 清仓节奏：[Skill-Markdown-Perishable-Exit-Strategy](../17-价格优化/Skill-Markdown-Perishable-Exit-Strategy.md)——履约节拍思维在库存生命周期的同构

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——分层承诺是配置变更非系统改造 |
| 效果杠杆 | 高——尾程成本是跨境履约最大单一块，5 分钟弹性 30% 里程的杠杆量级 |
| 风险点 | 平台模板限制（Amazon 承诺可调空间小，独立站适用性更高） |
| 母婴适配 | 品类时效敏感分层天然存在，分层承诺适配度最高 |
