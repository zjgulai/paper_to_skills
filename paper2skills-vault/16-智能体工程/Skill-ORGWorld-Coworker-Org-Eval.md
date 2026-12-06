---
title: ORGWorld Coworker Eval — 组织级 agent 终考：9 小时完整工作日无监督通过率
doc_type: knowledge
module: 16-智能体工程
topic: orgworld-coworker-org-eval
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2612.04464
roadmap_phase: phase4
expert_seats:
  - AGT-001
---

# Skill Card: ORGWorld — 69.6% vs 低于 20%：能做题的 agent 撑不过一个完整工作日

> **论文**：ORGWorld: Benchmarking AI Agents as Collaborative Coworkers in Realistic Company Environments (2026)
> **arXiv**：2612.04464 | **画布机制**: `C-036 经营统筹与资源配置` | **席位**: `AGT-001`
> **反直觉来源**：agent 能否在无监督下正确完成一整天组织工作？这要求推断义务、随条件变化重排优先级、在时间压力下与同事协调——现有 benchmark 几乎没有证据。ORGWorld 用 56 个仿真公司环境（每个=完整 9 小时工作日×9 个业务系统×公司手册×15 个仿真同事）实测 18 个前沿模型：**Claude Fable 5.2 解决 69.6% 工作日、Gemini 4 Carbon 55.4%，其余 13 个模型低于 20%**——单任务能力榜单与组织级可靠性之间的差距是断崖。
> **业务桥**：经营统筹席（AGT-001 衡远）的 agent 上岗评估升级——继 EnterpriseBench 之后，「完整工作日」成为组织级 agent 验收的新标尺。

---

## ① 算法原理

### 核心思想

组织工作的困难不在单任务而在义务结构：任务随时间涌现、优先级随条件变化、协调占用带宽。ORGWorld 把评估单元从「任务」提升到「工作日」——全天无监督通过率才是上岗证据。仿真同事与业务系统的交互制造真实的义务推断负担。

### 关键机制

- **工作日为评估单元**：全天连续运转而非孤立任务——失败模式在交接与重排。
- **义务推断**：从手册与上下文中推断「该做什么」而非等待指令。
- **动态重排优先级**：条件变化时正进行的工作要重排——静态计划失效。

### 关键数字

56 仿真公司×9 小时工作日×9 业务系统×15 仿真同事；18 前沿模型：最佳 69.6%、次佳 55.4%、13 个 <20%。

---

## ② 母婴出海应用案例

**AGT-001 衡远的 agent 上岗三审**：运营 agent 矩阵（客服/listing/广告/补货）扩大时，单任务验收通过的 agent 连续运转就出组织性问题。第一审，**工作日连续验收**——任何 agent 上岗前增加「连续运转验收」：模拟一个完整工作日的任务流（正常+突发混合），观察是否出现义务漏接（该处理的没处理）、优先级错乱（突发来了还在做低优先）、协调失联（该交接的没交接）——**单任务准确率 95% 的 agent 全天无漏接率可能只有 70%（0.95^10≈0.6 的复合衰减）**；第二审，**义务清单显性化**——每个 agent 岗位的「义务手册」必须写成可检验清单：什么信号触发什么动作、什么必须升级人类—— agent 不能推断的义务就是手册没写清的义务；第三审，**交接带宽预留**——多 agent 协作链的交接点（客服→售后→仓储）是失败高发位，交接节点设确认回执机制，未确认交接按未交接重派——静默交接失败与 R22 静默工具错误同族。

---

## ③ 代码模板

```python
"""组织级上岗：工作日连续验收、义务清单、交接回执"""

def workday_acceptance(task_count: int, per_task_acc: float, missed_obligations: int) -> dict:
    """全天无漏接率才是上岗证据"""
    compound = per_task_acc ** task_count
    verdict = "可上岗" if compound > 0.8 and missed_obligations == 0 else "不可上岗"
    return {"compound_rate": round(compound, 3), "verdict": verdict,
            "rule": "0.95^10≈0.6——单任务准确率复合衰减"}

def obligation_checklist(manual: dict, required: list) -> dict:
    """义务必须可检验清单化"""
    missing = [r for r in required if r not in manual]
    return {"complete": not missing, "missing": missing,
            "rule": "agent 不能推断的义务=手册没写清的义务"}

def handoff_receipt(handoffs: list) -> dict:
    """交接未确认=未交接"""
    unconfirmed = [h for h in handoffs if not h.get("receipt_confirmed")]
    return {"unconfirmed": len(unconfirmed), "reassign": unconfirmed,
            "rule": "静默交接失败与静默工具错误同族——未确认即重派"}

# 场景 1：复合衰减
w = workday_acceptance(task_count=10, per_task_acc=0.95, missed_obligations=0)
assert w["compound_rate"] == round(0.95**10, 3) and w["verdict"] == "不可上岗"  # 0.599 < 0.8
w2 = workday_acceptance(10, 0.99, 0)
assert w2["compound_rate"] > 0.9

# 场景 2：义务清单
o = obligation_checklist({"差评触发": 1}, ["差评触发", "断货升级"])
assert not o["complete"] and o["missing"] == ["断货升级"]

# 场景 3：交接回执
h = handoff_receipt([{"receipt_confirmed": True}, {"receipt_confirmed": False, "id": 7}])
assert h["unconfirmed"] == 1
print(f"[✓] 上岗三审：复合率 {w['compound_rate']:.2f}→拒上岗、义务清单、交接回执 {h['unconfirmed']} 例重派")
```


---

## ④ 技能关联

- 同席经营评估：[Skill-EnterpriseBench-Strategic-Decision-Eval](Skill-EnterpriseBench-Strategic-Decision-Eval.md)——战略层与执行层的组织级评估双塔
- 长程工具同族：[Skill-SLATE-LongHorizon-ToolSelection-Benchmark](Skill-SLATE-LongHorizon-ToolSelection-Benchmark.md)——长程失败在组织时间尺度放大
- 契约治理联动：[Skill-GCAST-Governed-Continual-SelfTraining](Skill-GCAST-Governed-Continual-SelfTraining.md)——义务手册即契约的演化治理对象

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——连续验收与回执是机制设计 |
| 效果杠杆 | 高——防 agent 矩阵规模化后的组织性塌方 |
| 风险点 | 工作日仿真场景的构建成本（可用真实班次回放近似） |
| 母婴适配 | 客服/售后/履约多岗协作链密集，交接失败代价高 |
