---
title: CS Hallucination Multi-Agent — 客服幻觉抑制：多智能体架构与加航 chatbot 判例的警示
doc_type: knowledge
module: 16-智能体工程
topic: cs-hallucination-multiagent-mitigation
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2507.01446
roadmap_phase: phase4
expert_seats:
  - AGT-037
---

# Skill Card: 客服幻觉抑制——加航判例：chatbot 的错误建议公司买单，单模型客服是法律负债

> **论文**：Using multi-agent architecture to mitigate the risk of LLM hallucinations (2025)
> **arXiv**：2507.01446 | **画布机制**: `C-040 客户服务自动化` | **席位**: `AGT-037`
> **反直觉来源**：客服是 LLM 落地最热场景之一，但幻觉——模型把虚构信息当作事实呈现——在客服场景不是体验问题而是**法律问题**：加拿大航空公司因其 chatbot 向客户提供错误建议被法院判定承担责任。论文主张多智能体架构抑制幻觉风险：生成、验证、溯源分角色协作而非单模型一把梭。**客服 agent 的幻觉成本不是答错一次，而是公司在法律上为每句虚构陈述负责**。
> **业务桥**：客服席（AGT-037 解忧）客服 agent 信任基建——与 R21 AlibabaCS（实地效果）配对：AlibabaCS 测效果分层、本篇管风险底线。

---

## ① 算法原理

### 核心思想

单模型客服把生成与事实性绑在一个黑盒里；多智能体分工：生成 agent 起草、验证 agent 对照知识库核查、溯源 agent 标注每句依据——无法溯源的陈述被拦截或改写为「我需要转人工确认」。

### 关键机制

- **生成-验证分离**：验证者与生成者独立（与搜索相关性裁决同构）。
- **溯源强制**：每句事实性陈述必须挂在知识库条目上。
- **拒答合法化**：不确定时转人工是设计目标而非失败。

### 关键事实

加航判例：法院裁定公司对其 chatbot 向客户给出的错误建议负责——「chatbot 是独立实体」的辩护不成立。

---

## ② 母婴出海应用案例

**AGT-037 解忧的客服幻觉三闸**：母婴客服是高风险问答密集区——喂养用量/过敏/月龄适用性，错误答案直接威胁婴儿健康，法律责任与信任损失双高。第一闸，**高风险问题强制溯源**——喂养/健康/安全类问题的回答必须挂知识库条目（产品说明/儿科指南），无溯源即拦截转人工：「这个奶粉一段一天喂几次」必须引用官方喂养表而非模型记忆——模型记忆中的喂养知识可能是训练数据里别家产品的；第二闸，**拒答转人工合法化考核**——客服 agent 的考核不能只看解决率：高解决率+偶发致命错误远比低解决率+零错误危险——考核指标必须含「不确定时正确拒答率」，把转人工计入正面行为；第三闸，**陈述责任审计**——定期审计客服输出中的事实性陈述：每条能否溯源、溯源是否正确——加航判例意味着每句虚构陈述都是公司法律负债，母婴类目的单条错误陈述潜在赔偿远超客服成本节约。

---

## ③ 代码模板

```python
"""客服幻觉抑制：强制溯源、拒答合法化、责任审计"""

HIGH_RISK = ["喂养", "用量", "过敏", "月龄", "安全"]

def source_gate(question: str, answer: dict) -> dict:
    """高风险问题必须挂知识库溯源"""
    is_risky = any(k in question for k in HIGH_RISK)
    if is_risky and not answer.get("source_entry"):
        return {"approved": False, "action": "拦截转人工",
                "rule": "无溯源的高风险回答=公司法律负债"}
    return {"approved": True}

def refusal_credit(session: dict) -> dict:
    """正确拒答计入正面考核"""
    correct_refusals = session.get("correct_refusals", 0)
    solved = session.get("solved", 0)
    return {"score": solved + correct_refusals,
            "rule": "高解决率+偶发致命错误远比低解决率+零错误危险"}

def liability_audit(answers: list) -> dict:
    """事实性陈述溯源审计"""
    unsourced = [a for a in answers if a.get("factual") and not a.get("source_entry")]
    return {"liability_count": len(unsourced),
            "rule": "加航判例：每句虚构陈述都是公司法律负债",
            "action": "溯源补挂或整改" if unsourced else "通过"}

# 场景 1：高风险溯源
g = source_gate("这个奶粉喂养用量多少", {"text": "一般 6-8 次"})
assert not g["approved"] and g["action"] == "拦截转人工"
assert source_gate("这个奶粉喂养用量多少", {"text": "按官方喂养表 6 次", "source_entry": "KB-喂-001"})["approved"]

# 场景 2：拒答计分
s = refusal_credit({"solved": 8, "correct_refusals": 2})
assert s["score"] == 10

# 场景 3：责任审计
a = liability_audit([{"factual": True, "text": "x"}, {"factual": True, "source_entry": "KB-1"}])
assert a["liability_count"] == 1
print(f"[✓] 幻觉三闸：高风险无源拦截、正确拒答计分 {s['score']}、审计负债 {a['liability_count']} 条")
```


---

## ④ 技能关联

- 售后实测配对：[Skill-AlibabaCS-GenAI-FieldExperiment-Aftersales](Skill-AlibabaCS-GenAI-FieldExperiment-Aftersales.md)——AlibabaCS 测效果分层、本篇管风险底线
- 升级策略联动：[Skill-MAS-Customer-Service-Intelligent-Escalation](../10-MAS/Skill-MAS-Customer-Service-Intelligent-Escalation.md)——智能升级与拒答转人工同源
- 公关模糊对照：[Skill-CrisisBench-Strategic-Ambiguity-Reputation](../15-营销投放分析/Skill-CrisisBench-Strategic-Ambiguity-Reputation.md)——客服诚实防幻觉、公关模糊防透明税，诚实光谱两端

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——溯源基建依赖知识库质量 |
| 效果杠杆 | 极高——母婴健康问答错误的法律与信任成本无上限 |
| 风险点 | 过度拦截降低自动化率，需分层校准 |
| 母婴适配 | 喂养/过敏/安全问答密度最高类目，三闸为强制基建 |
