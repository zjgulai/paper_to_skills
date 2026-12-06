---
title: SabreAgent Design-Time Inventory Control — 设计期 LLM 蒸馏的库存控制
doc_type: knowledge
module: 04-供应链
topic: sabreagent-designtime-inventory
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2609.19760
roadmap_phase: phase4
expert_seats:
  - AGT-017
---

# Skill Card: SabreAgent — 设计期 LLM 库存控制

> **论文**：SabreAgent: Language Models at Design Time for Lost-Sales Inventory Control (2026)
> **arXiv**：2609.19760 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-017`
> **反直觉来源**：主流直觉把 LLM 放运行时做决策，SabreAgent 反其道——LLM 只在设计时蒸馏季节先验与策略族，运行时零调用：不稳定性和成本被隔离在关键环路之外，反而六个 benchmark 单元格全部第一。
> **业务桥**：母婴季节节律强，世界知识蒸馏价值直接；季度刷新频率与 cap 财务联审是红线。

---

## ① 算法原理

### 核心思想

主流直觉是把 LLM 放在运行时做库存决策——每次补货都调模型。SabreAgent 反其道而行：**LLM 只在设计时使用**，构造两个冻结工件（商品专属季节先验+验证选出的封顶基准库存策略族），运行时统计预测与库存优化全程**零 LLM 调用**。设计期智能注入、运行期纯统计执行——LLM 的不稳定性（延迟/幻觉/成本）被完全隔离在关键决策环路之外。

### 关键机制

- **季节先验蒸馏**：LLM 的世界知识（节假日/天气/消费节奏）凝结为商品专属季节先验，与原有预测器变体并列。
- **策略族搜索**：封顶基准库存（capped base-stock）策略族由验证集选择，处理随机提前期的订单销毁。
- **增益分解**：消融显示大部分增益来自 OR 核心，季节组件在三个真实数据单元格加 **1.79%**、搜索组件在两个随机提前期单元格加 **2.3%**。

### 关键数字

InventoryBench **1320 实例**上得分 **0.6311**（最强公开基线 0.5380），**六个 benchmark 单元格全部第一**。

---

## ② 母婴出海应用案例

**库存席（AGT-017）的架构选型反直觉**：母婴补货决策的正确姿势不是「让 agent 每周决定订多少」，而是「让 agent 设计规则、让规则每周自动执行」——LLM 读出「12 月第一周是黑五后返场+圣诞备货叠加」「3 月换季湿疹膏需求抬头」这些世界知识，蒸进季节先验；封顶策略族限制单笔订单上限防灾难性超订。运行时零 LLM 意味着补货环路的延迟/成本/幻觉风险归零。席位红线：**季节先验的更新频率必须限于季度**——月度更新会让 LLM 追逐噪声而非季节信号；封顶值（cap）的设定必须经财务席联审，LLM 建议的 cap 不直接生效；设计期工件每次刷新必须版本化留档，运行时回溯任何一笔订单能定位到具体先验版本。

---

## ③ 代码模板

```python
"""SabreAgent design-time 架构：运行时零 LLM、季节先验季度刷新、cap 联审"""

def design_time_artifact(sku: str, llm_world_knowledge: dict, version: str) -> dict:
    """设计期：LLM 世界知识蒸馏为冻结工件"""
    return {"sku": sku, "seasonal_prior": llm_world_knowledge["seasonality"],
            "cap": llm_world_knowledge["suggested_cap"], "version": version,
            "frozen": True}

def runtime_order(current_stock: int, forecast: float, artifact: dict) -> dict:
    """运行时：纯统计执行，零 LLM 调用"""
    base_stock = forecast * 1.2  # 季节先验加权后的目标库存（简化）
    order = max(0.0, base_stock - current_stock)
    capped = min(order, artifact["cap"])
    return {"order_qty": capped, "llm_calls": 0, "capped": capped < order}

def refresh_gate(last_refresh_quarter: int, current_quarter: int) -> dict:
    """季度刷新频率红线"""
    if current_quarter - last_refresh_quarter < 1:
        return {"allowed": False, "reason": "先验月度刷新会追逐噪声，季度频率为限"}
    return {"allowed": True}

def cap_review_gate(suggested_cap: float, finance_approved: bool) -> dict:
    if not finance_approved:
        return {"effective_cap": None, "reason": "cap 必须财务联审，LLM 建议不直接生效"}
    return {"effective_cap": suggested_cap}

art = design_time_artifact("SKU-eczema-cream",
                           {"seasonality": {"mar": 1.4, "dec": 1.2}, "suggested_cap": 5000},
                           version="2026Q4")
r = runtime_order(current_stock=800, forecast=3000, artifact=art)
# 精确验证：base=3000*1.2=3600, order=2800, cap 5000 不触发
assert r["order_qty"] == 2800 and not r["capped"]

art2 = design_time_artifact("SKU-x", {"seasonality": {}, "suggested_cap": 2000}, "v1")
r2 = runtime_order(0, 3000, art2)
assert r2["order_qty"] == 2000 and r2["capped"], "超限必须 capped"

g = refresh_gate(last_refresh_quarter=4, current_quarter=4)
assert not g["allowed"]
c = cap_review_gate(5000, finance_approved=False)
assert c["effective_cap"] is None
print(f"[✓] SabreAgent 架构门禁：运行时 0 次 LLM 调用，cap 2000 截断生效，"
      f"季度刷新频率限制、财务联审未过 cap 不生效")
```

---

## ④ 技能关联

- 测量配对：[Skill-Stocktake-Knowing-Doing-Inventory-Audit](Skill-Stocktake-Knowing-Doing-Inventory-Audit.md)——knowing-doing 审计验证冻结架构的执行保真度
- 参照：[Skill-DMAIC-Plan-Judge-Industrial-Anomaly-Detection](Skill-DMAIC-Plan-Judge-Industrial-Anomaly-Detection.md)——「先规划后裁判」的设计期前移思想同源
- 上游：[Skill-Manufacturing-Causal-Diagnostic-Copilot](Skill-Manufacturing-Causal-Diagnostic-Copilot.md)——需求异常因果诊断输入季节先验修正

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——先验蒸馏与策略族搜索需 OR 工程能力，但运行时零依赖 |
| 效果杠杆 | 高——0.6311 vs 0.5380 基线的提升直接对应缺货/滞销成本 |
| 风险点 | 先验过时（季度刷新红线已编码）；cap 过小压制旺季上限 |
| 母婴适配 | 季节节律强（流感季/返校/节庆），世界知识蒸馏价值直接 |

