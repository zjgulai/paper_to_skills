---
title: OIBAR Decision Boundary — 组织规则为何对 AI 失效：决策边界必须外化成机器可读契约
doc_type: knowledge
module: 10-MAS
topic: oibar-decisionboundary-externalization
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2608.29055
roadmap_phase: phase4
expert_seats:
  - AGT-002
---

# Skill Card: O-I-B-A-R——基准准确率合格的 AI 为何组织落地即失败：know-what 与 know-how 的鸿沟

> **论文**：Why Organizational Rules Fail AI: O-I-B-A-R and the Externalization of Decision Boundaries (2026)
> **arXiv**：2608.29055 | **画布机制**: `C-050 人机边界` | **席位**: `AGT-002`
> **反直觉来源**：组织部署 AI 存在一个谜题——一项医院研究中，多个基准准确率很强的 AI 工具达不到组织期望，直到管理者直面一个鸿沟：专家的 know-what（明文规则）与他们更丰富的 know-how（情境化判断）之间的差距。Suchman 指出计划是情境行动的资源而非行动的决定者——**组织规则从来就不是完整指令，人执行规则时自动填充了情境判断，AI 不会**。O-I-B-A-R 框架要求把决策边界外化：明文规则只是冰山一角，水面下的默会判断必须显式编码为机器可读契约——否则 AI 严格按字面执行规则，恰恰产生组织最不想要的结果。
> **业务桥**：交接席（AGT-002）方法论基石——人机交接失败的根因不是 AI 能力不足而是规则外化不完整。

---

## ① 算法原理

### 核心思想

规则执行 = 明文规则（know-what）+ 情境判断（know-how）。人类员工自动补全后者，AI 缺失后者。决策边界外化 = 把什么时候例外、谁来兜底、什么信号升级的默会知识显式化。

### 关键机制

- **规则冰山**：明文规则只是可见一角，执行依赖默会判断。
- **字面执行陷阱**：AI 严格按字面规则执行=系统性偏离组织真实意图。
- **边界外化五要素**（O-I-B-A-R）：目标-输入-边界-动作-升级路径的机器可读契约。

### 业务含义

母婴客服/审核/定价场景的规则外化：客服规则「可以退款」在人心中的完整含义包括「但反复恶意退货要拒绝」——不写出来 AI 就不会。

---

## ② 母婴出海应用案例

**AGT-002 的规则外化三闸**：母婴运营规则密集（客服补偿/内容审核/价格调整/库存处置），每个 AI 接管的规则都是外化考试。第一闸，**规则接管前外化审计**——任何规则交给 AI 执行前，先做人机差异访谈：问执行该规则的人类专家「你什么时候破例/什么时候请示/什么时候装没看见」——访谈产出物必须是成文的例外清单与升级触发器，没有这份清单就没有交接资格；第二闸，**字面执行监控**——AI 上线后监控「规则字面执行率」：100% 严格执行人类规则反而是红灯——人类专家执行任何规则都有自然弹性分布，AI 的零弹性分布说明外化不完整；第三闸，**默会知识沉淀循环**——AI 执行中暴露的边界 case 每周回流入规则契约：人类兜底处理的 case 必须回答「这件事规则里没写但你凭什么这么判」——答案就是下一条外化条款，边界外化是持续过程不是一次性项目。

---

## ③ 代码模板

```python
"""规则外化：外化审计、字面执行监控、默会沉淀循环"""

def externalization_audit(rule: dict) -> dict:
    """交接资格：例外清单+升级触发器必需"""
    if not (rule.get("exception_list") and rule.get("escalation_triggers")):
        return {"qualified": False,
                "rule": "没有例外清单就没有交接资格——明文规则只是冰山一角"}
    return {"qualified": True}

def literal_execution_alarm(strict_rate: float, human_elasticity: float) -> dict:
    """零弹性分布=外化不完整红灯"""
    if strict_rate > 0.98 and human_elasticity < 0.9:
        return {"red_flag": True,
                "rule": "100% 严格执行人类规则反而是红灯——人类执行任何规则都有自然弹性分布"}
    return {"red_flag": False}

def tacit_knowledge_loop(case: dict) -> dict:
    """兜底 case 必须萃取外化条款"""
    if case.get("human_override") and not case.get("rationale_extracted"):
        return {"pending": True,
                "rule": "回答「规则没写但你凭什么这么判」——答案是下一条外化条款"}
    return {"pending": False}

# 场景 1：外化审计
a = externalization_audit({"exception_list": ["恶意退货"], "escalation_triggers": ["金额>500"]})
assert a["qualified"]
assert not externalization_audit({"text": "可以退款"})["qualified"]

# 场景 2：字面执行监控
assert literal_execution_alarm(0.995, 0.85)["red_flag"]
assert not literal_execution_alarm(0.85, 0.85)["red_flag"]

# 场景 3：沉淀循环
assert tacit_knowledge_loop({"human_override": True, "rationale_extracted": False})["pending"]
print(f"[✓] 外化三闸：交接审计、字面执行红灯、默会知识循环")
```


---

## ④ 技能关联

- 交接门禁联动：[Skill-Agent-Human-Handoff-Competency-Eligibility-Gate](Skill-Agent-Human-Handoff-Competency-Eligibility-Gate.md)——外化审计是交接资格的前置件
- 零工监督联动：[Skill-AlgorithmicManager-GigWorker-Oversight](Skill-AlgorithmicManager-GigWorker-Oversight.md)——算法管理是规则外化的极端形态实证
- 组织仿真联动：[Skill-TaskWeave-LongHorizon-Org-Dynamics](../16-智能体工程/Skill-TaskWeave-LongHorizon-Org-Dynamics.md)——长程组织中规则衰减的动态模拟

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——外化访谈与契约维护需方法论投入 |
| 效果杠杆 | 极高——人机交接失败的根因层修复 |
| 风险点 | 默会知识萃取依赖专家配合度 |
| 母婴适配 | 客服/审核规则密集的品类，外化投资回报高 |
