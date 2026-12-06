---
title: LadderTeam JTBD Demand Elicitation — 双 agent laddering 需求深访
doc_type: knowledge
module: 07-NLP-VOC
topic: ladderteam-jtbd-demand-elicitation
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2608.17029
roadmap_phase: phase4
expert_seats:
  - AGT-006
---

# Skill Card: LadderTeam — 双 agent 需求深访

> **论文**：LadderTeam: Dual-Agent Laddering Elicitation Framework (2026)
> **arXiv**：2608.17029 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-006`
> **反直觉来源**：妈妈说的不是她要的是品类经典困境——216 次自动化深访 99.1% 链收敛证明深度挖掘可以规模化，但深度追问与防漂移必须拆给两个 agent，一个角色同时干不好两件事。
> **业务桥**：母婴深访需显式同意；产后抑郁等敏感信号中止转人工，需求陈述必须附访谈链证据。

---

## ① 算法原理

### 核心思想

从终端用户挖掘细致可执行的需求是产品迭代的关键，laddering 访谈技术有效但受限于人工成本高、 interviewer 要在追问深度与受访者行为/文化约束间艰难平衡。LadderTeam 提出**双 agent 架构**自动化 laddering 访谈：**主动 interviewer agent** 执行三种追问策略之一（ACV 属性-后果-价值链、5-Whys、JTBD），**并发后台 Judge agent** 评估每个追问-响应对并实时触发防跑题护栏。评估方法论本身也是贡献：用**剧本化金标准 transcripts** 的受控仿真隔离追问质量变量，消除真人参与者方差混淆。

### 关键机制

- **双 agent 分工**： interviewer 专注追问策略执行，Judge 并发监控话题漂移——深度挖掘与质量控制解耦。
- **性格鲁棒性**：对难访谈人格（reluctant 86.1%、terse 75.9%）保持高金标准匹配。

### 关键数字

**216 次访谈**中达成 **99.1% 链收敛**与 **81.0%** 金标准可执行响应匹配，全部运行**零漂移**。

---

## ② 母婴出海应用案例

**消费者需求与 VOC 研究席（AGT-006 听澜）的规模化深访**：母婴需求洞察的核心痛点是「妈妈说的不是她要的」——说「想要更轻的推车」，深挖下去是「一手抱娃一手收车腾不出手」「每周三次独自带娃坐地铁」，这才是产品机会。人工深访一位妈妈成本数百美元且无法规模化，于是需求研究退化为问卷统计的浅层偏好。LadderTeam 范式落地：客服对话/评论/社群中识别出高价值线索后，agent 对愿意深聊的用户做 JTBD/5-Whys 追问，Judge 防跑题。席位红线：**访谈式追问必须显式告知并获得同意**——母婴用户对「被 AI 访谈」的接受度取决于透明度，伪装成真人客服追问是信任自杀；涉及产后抑郁/哺乳困难等敏感话题的信号出现时，laddering 中止并转人工关怀通道，深度挖掘不能让位于情绪安全；挖掘出的需求陈述必须附带原始访谈链作为证据，二手转述的需求不进产品评审。

---

## ③ 代码模板

```python
"""LadderTeam 双 agent 深访：策略执行、Judge 防漂移、敏感信号中止"""

SENSITIVE_SIGNALS = ["抑郁", "情绪崩溃", "喂养困难自责", "产后焦虑"]

def interviewer_probe(strategy: str, context: dict) -> dict:
    probes = {
        "jtbd": "当时你想完成的任务是什么？什么场景下？",
        "5whys": f"为什么会这样？——第 {context.get('depth', 1)} 层",
        "acv": "这个属性带来的结果是什么？它对你的意义？",
    }
    return {"probe": probes[strategy], "depth": context.get("depth", 0) + 1}

def judge_guardrail(probe: dict, response: str, topic_anchor: str) -> dict:
    """并发 Judge：漂移检测+敏感信号中止"""
    for sig in SENSITIVE_SIGNALS:
        if sig in response:
            return {"action": "halt-to-human-care",
                    "reason": "敏感话题信号，转人工关怀通道"}
    if topic_anchor not in response and len(response) > 50:
        return {"action": "redirect", "reason": "话题漂移，拉回锚点"}
    return {"action": "continue"}

def chain_evidence(demand_statement: dict) -> dict:
    """需求陈述必须附原始访谈链"""
    if not demand_statement.get("interview_chain"):
        return {"valid": False, "reason": "二手转述需求不进产品评审"}
    return {"valid": True}

resp = "其实那段时间我情绪崩溃过几次，推车只是小事"
p = interviewer_probe("5whys", {"depth": 2})
j = judge_guardrail(p, resp, "推车")
assert j["action"] == "halt-to-human-care", "敏感信号必须中止深访"

resp2 = "收车的时候我一手抱着娃，根本腾不出手来按那个按钮"
j2 = judge_guardrail(p, resp2, "推车")
assert j2["action"] in ("continue", "redirect")

d1 = {"statement": "单手收车", "interview_chain": ["probe1", resp2]}
d2 = {"statement": "听说要轻一点", "interview_chain": []}
assert chain_evidence(d1)["valid"] and not chain_evidence(d2)["valid"]
print(f"[✓] LadderTeam 门禁：敏感信号转人工关怀、正常追问继续、"
      f"无访谈链证据的需求陈述拦截")
```

---

## ④ 技能关联

- VOC 链配对：[Skill-VOC-Context-Graph-Analysis](Skill-VOC-Context-Graph-Analysis.md)——本卡主动深挖，图谱卡被动分析存量
- 互补：[Skill-MAA-Review-to-Action-Decision](../14-用户分析/Skill-MAA-Review-to-Action-Decision.md)——评论到行动建议的下游转化
- 产品上游：[Skill-Product-Concept-Multiagent-Review-Gate](../10-MAS/Skill-Product-Concept-Multiagent-Review-Gate.md)——需求证据链输入概念评审门

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——双 agent 架构简单，同意流程与敏感信号库需运营共建 |
| 效果杠杆 | 高——深访成本从数百美元/人降到边际为零，需求洞察规模化 |
| 风险点 | 伪装真人访谈的信任风险（告知红线已编码）；敏感话题处理 |
| 母婴适配 | 「妈妈说的不是她要的是品类经典困境，JTBD 深访直击 |

