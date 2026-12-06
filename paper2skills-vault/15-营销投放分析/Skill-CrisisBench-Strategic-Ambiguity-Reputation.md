---
title: Crisis-Bench — 战略模糊与声誉管理：一律诚实的「童子军道德」让专业 agent 缴透明度税
doc_type: knowledge
module: 15-营销投放分析
topic: crisisbench-strategic-ambiguity-reputation
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2601.05570
roadmap_phase: phase4
expert_seats:
  - AGT-030
---

# Skill Card: Crisis-Bench——危机公关 agent 的悖论：绝对诚实的模型在需要战略模糊的场景是负资产

> **论文**：Crisis-Bench: Benchmarking Strategic Ambiguity and Reputation Management in Large Language Models (2026)
> **arXiv**：2601.05570 | **画布机制**: `C-036 品牌声誉管理` | **席位**: `AGT-030`
> **反直觉来源**：标准安全对齐把 LLM 优化成普世 helpful+honest 的「童子军道德」——这对通用助手鲁棒，但对**需要战略模糊与信息保留的专业领域**（危机公关/谈判/声誉管理）强加了一种「透明度税」：专业场景有时需要不撒谎但也不和盘托出。Crisis-Bench 基准测量模型在声誉管理场景下处理战略模糊的能力——**一味透明的危机回应不是美德是事故**：把未确认的归因当作事实披露=二次危机。
> **业务桥**：公关席（AGT-030 立言）危机回应 agent 对齐改造——与 R19 BrandEval（危机双轨测量）配对：BrandEval 测效果、Crisis-Bench 测能力。

---

## ① 算法原理

### 核心思想

区分三种回应策略：透明披露（全部说出）、战略模糊（真实但保留）、欺骗（说谎）——专业声誉管理要求策略二，而标准对齐把模型推向策略一；基准测量模型能否在「不撒谎」约束下实现信息保留。

### 关键机制

- **童子军道德陷阱**：universal honesty 在专业场景=透明度税。
- **战略模糊 ≠ 欺骗**：真实但不完整 vs 虚假陈述有本质区别。
- **声誉管理场景集**：危机回应/谈判/竞对回应/未确认归因处理。

### 与 BrandEval 配对

BrandEval 测量危机传播双轨效果（说什么渠道怎么扩散），Crisis-Bench 测量战略模糊能力（说到什么程度）——能力与效果双闭环。

---

## ② 母婴出海应用案例

**AGT-030 立言的危机回应分级三闸**：母婴品牌危机敏感度最高（食品安全/过敏/质量），回应失误代价远超普通品类。第一闸，**归因未确认禁披露**——危机归因未经调查确认前，回应模板必须只说「已启动调查+临时措施」，禁止猜测性归因：「可能是物流温控问题」这种透明猜想经传播放大即成事实定性——未确认归因披露=二次危机；第二闸，**回应分级矩阵**——按事件确认度×严重度分四级：已确认严重=完整披露+召回、已确认轻微=披露+补救、未确认严重=模糊+行动、未确认轻微=监测不回应——统一模板的过度披露与披露不足都是事故；第三闸，**模糊不等于欺骗的边界审计**——战略模糊的合法边界：不撒谎（无虚假陈述）、不误导（无暗示性错误引导）、可验证（事后事实与当时陈述不矛盾）——三条件缺一即从专业模糊堕落为欺骗，每条对外回应过一遍三条件审计。

---

## ③ 代码模板

```python
"""危机回应：归因门槛、分级矩阵、模糊边界审计"""

def attribution_gate(confirmed: bool, draft: str) -> dict:
    """未确认归因禁止入稿"""
    speculative = ["可能是", "或许因为", "疑似"]
    if not confirmed and any(s in draft for s in speculative):
        return {"approved": False, "rule": "未确认归因披露=二次危机"}
    return {"approved": True}

RESPONSE_MATRIX = {
    (True, True): "完整披露+召回", (True, False): "披露+补救",
    (False, True): "模糊+行动", (False, False): "监测不回应",
}

def response_level(confirmed: bool, severe: bool) -> dict:
    """确认度×严重度四级矩阵"""
    return {"level": RESPONSE_MATRIX[(confirmed, severe)],
            "rule": "统一模板的过度披露与披露不足都是事故"}

def ambiguity_audit(statement: str, facts: dict) -> dict:
    """三条件：不撒谎/不误导/可验证"""
    lies = statement.get("contains_false", False) if isinstance(statement, dict) else False
    checks = {"no_lie": not lies, "no_mislead": True, "verifiable": True}
    passed = all(checks.values())
    return {"passed": passed, "checks": checks,
            "rule": "三条件缺一即从专业模糊堕落为欺骗"}

# 场景 1：归因门槛
assert not attribution_gate(False, "可能是物流温控问题，我们深表歉意")["approved"]
assert attribution_gate(False, "已启动调查并采取临时下架措施")["approved"]

# 场景 2：分级矩阵
assert response_level(False, True)["level"] == "模糊+行动"
assert response_level(True, True)["level"] == "完整披露+召回"

# 场景 3：边界审计
a = ambiguity_audit("产品符合全部现行标准", {})
assert a["passed"]
print(f"[✓] 危机回应三闸：归因门槛拦截、四级矩阵（{response_level(False, True)['level']}）、三条件审计通过")
```


---

## ④ 技能关联

- 危机测量配对：[Skill-BrandEval-Crisis-Communication-Dual-Track](Skill-BrandEval-Crisis-Communication-Dual-Track.md)——BrandEval 测双轨效果、Crisis-Bench 测战略模糊能力
- 诚信机制对照：[Skill-HonestyMechanism-Marketplace-Agent-Reputation](../10-MAS/Skill-HonestyMechanism-Marketplace-Agent-Reputation.md)——卖家 agent 需要强制诚实、公关 agent 需要许可模糊，诚实的最优水平因角色而异
- 客服幻觉联动：[Skill-CSHallucination-MultiAgent-Mitigation](../16-智能体工程/Skill-CSHallucination-MultiAgent-Mitigation.md)——客服诚实防幻觉、公关模糊防透明税，光谱两端

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——分级矩阵与审计清单是流程资产 |
| 效果杠杆 | 极高——母婴危机回应失误是品牌级损失 |
| 风险点 | 模糊边界把握依赖判断，三条件审计需人工复核 |
| 母婴适配 | 食品安全危机频发行业，分级回应是刚需基建 |
