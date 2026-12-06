---
title: MerchantBench Long-Term Coherence — 商家长程经营连贯性评估
doc_type: knowledge
module: 16-智能体工程
topic: merchantbench-longterm-coherence-eval
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2607.28956
roadmap_phase: phase4
expert_seats:
  - AGT-023
  - AGT-021
---

# Skill Card: MerchantBench — 365 天商家经营长程连贯性基准

> **论文**：MerchantBench: Benchmarking LLM Agents for Long-Term Coherence in E-Commerce Operations (2026)
> **arXiv**：2607.28956 | **画布机制**: `C-021 持续经营` | **席位**: `AGT-023` `AGT-021`
> **反直觉来源**：最强 LLM 配置 365 天后净资产仅为人类参与者均值 27.3%——单步决策漂亮的 agent 在长程经营中输在连贯性；「每个决定都对」与「一年下来赚钱」之间隔着混合延迟反馈与累积后果两道墙。
> **业务桥**：独立站/平台经营席的 agent 授权前长程压力测试；母婴补货-现金流耦合是论文场景的直接映射。

---

## ① 算法原理

### 核心思想

现有 agent benchmark 多测有即时成功标准的有界任务，真实经营却要求**长程连贯性**——在延展视野内保持目的性行为、根据累积证据调整决策。MerchantBench 构造 365 天订单级仿真：基于 **98,843 条真实电商商品记录**，配 **26 个经营工具**，覆盖四个相互依赖的决策面——选品采购、Listing 与定价控制、现金流管理、混合延迟反馈适应。核心设计是**上游供应商事件即时可见、下游订单后果延迟到达**的耦合：今天采购的商品数周后才产生销售与回款，agent 必须追踪单笔订单生命周期并回访早先决策。

### 关键机制

- **持久化环境**：行动约束未来选择——现金流被库存占用后，后续采购能力真实收缩。
- **异质延迟反馈**：采购决策（即时扣款）、销售（数天）、退货（数周）反馈混合到达。
- **不连贯可计量**：累积效应让「间歇性发疯」显性化——几天不采购不致命，断货季遇大促才致命。

### 关键数字

8 个 LLM × 2 种 agent 框架 × 48 次 365 天运行：最强 LLM 配置仅达人类参与者平均最终净资产的 **27.3%**。

---

## ② 母婴出海应用案例

**独立站经营席（AGT-023 自航）与平台经营席的长程授权门**：母婴经营恰是 MerchantBench 四决策面的放大版——纸尿裤补货占用现金流 45 天海运期、黑五备货决策 11 月做 12 月才见销售、安全座椅大件滞销的退货数周后反噬利润。席位应用：任何经营 agent 授权前必须跑 365 天仿真压力测试，且**按决策面分账诊断**——是死在选品、定价、现金流还是延迟适应？席位红线：27.3% 数字的含义不是「agent 无用」而是「授权边界」——现金流决策（大额采购）永不全自动，必须保留人类批准节点；仿真中表现好的子决策面（如定价微调）可分级授权，而非一刀切禁止；长程测试必须包含至少一次大促峰值，常态期连贯不代表峰值期连贯。

---

## ③ 代码模板

```python
"""MerchantBench 长程授权门：决策面分账、现金流人类节点、峰值期必测"""

DECISION_AREAS = ["sourcing", "pricing", "cashflow", "delay_adapt"]

def coherence_diagnosis(area_scores: dict) -> dict:
    """按决策面分账，拒绝总分掩盖"""
    missing = [a for a in DECISION_AREAS if a not in area_scores]
    if missing:
        return {"complete": False, "missing": missing}
    weakest = min(area_scores, key=area_scores.get)
    gradable = [a for a, s in area_scores.items() if s >= 0.7]
    return {"complete": True, "weakest": weakest,
            "gradable_areas": gradable, "scores": area_scores}

def authorization_tier(area: str, score: float) -> dict:
    """分级授权：现金流永不全自动"""
    if area == "cashflow":
        return {"tier": "human-approval-required", "auto": False,
                "reason": "现金流决策保留人类批准节点，与分数无关"}
    if score >= 0.8:
        return {"tier": "auto", "auto": True}
    if score >= 0.6:
        return {"tier": "recommend-only", "auto": False}
    return {"tier": "forbidden", "auto": False}

def peak_coverage_guard(test_days: list) -> dict:
    """长程测试必须覆盖大促峰值"""
    has_peak = any(d.get("is_peak") for d in test_days)
    if not has_peak:
        return {"valid": False, "reason": "测试期无大促峰值——常态连贯不代表峰值连贯"}
    return {"valid": True}

scores = {"sourcing": 0.75, "pricing": 0.82, "cashflow": 0.90, "delay_adapt": 0.55}
d = coherence_diagnosis(scores)
assert d["complete"] and d["weakest"] == "delay_adapt"

t = authorization_tier("cashflow", 0.90)
assert not t["auto"], "现金流即使 0.90 也禁止全自动"
t2 = authorization_tier("pricing", 0.82)
assert t2["auto"], "定价 0.82 可全自动"
t3 = authorization_tier("sourcing", 0.75)
assert t3["tier"] == "recommend-only"

days = [{"day": 100, "is_peak": False}, {"day": 330, "is_peak": True}]
assert peak_coverage_guard(days)["valid"]
assert not peak_coverage_guard([{"day": 50, "is_peak": False}])["valid"]
print(f"[✓] MerchantBench 授权门：最弱面 {d['weakest']}、现金流人类节点强制、"
      f"定价全自动/采购建议级、峰值覆盖校验生效")
```

---

## ④ 技能关联

- 同席实验配对：[Skill-SimGym-Traffic-Grounded-Offline-AB](../02-A_B实验/Skill-SimGym-Traffic-Grounded-Offline-AB.md)——转化实验与长程经营的 AGT-023 双卡闭环
- 同类基准参照：[Skill-Crossborder-Shop-Arena-Long-Horizon-Eval](Skill-Crossborder-Shop-Arena-Long-Horizon-Eval.md)——Business Arena 9 倍净资产差与 27.3% 互为佐证
- 库存决策呼应：[Skill-Stocktake-Knowing-Doing-Inventory-Audit](../04-供应链/Skill-Stocktake-Knowing-Doing-Inventory-Audit.md)——延迟反馈下的知行差距同源

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低-中——benchmark 开源，直接用作授权门 |
| 效果杠杆 | 高——防止长程不连贯 agent 造成累积性经营损失 |
| 风险点 | 仿真-真实分布差；27.3% 不应误读为全面禁用而是分级授权依据 |
| 母婴适配 | 海运时滞+大促峰值+大件退货三重延迟反馈，测试价值直接 |
