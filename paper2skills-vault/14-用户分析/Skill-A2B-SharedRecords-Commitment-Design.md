---
title: A2B Shared Records — 从对话到承诺：Agent-对企业协作的共享记录与签名承诺协议
doc_type: knowledge
module: 14-用户分析
topic: a2b-sharedrecords-commitment-design
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.33373
roadmap_phase: phase4
expert_seats:
  - AGT-024
---

# Skill Card: 从对话到承诺——Talea 协议：Agent 说的话如何锚定到权威与业务状态

> **论文**：From Conversations to Commitments: Shared Records for Agent-to-Business Coordination (2026)
> **arXiv**：2611.33373 | **画布机制**: `C-030 契约协作` | **席位**: `AGT-024`
> **反直觉来源**：Agent-to-Business（A2B）协作的核心难题：必须把 agent 说的话连接到它赖以决策的权威与业务状态上。Talea 把签名 AT Protocol 记录与 A2A 任务执行结合——因为**修订过的报价可能使先前的评估失效，延迟的确认可能让航空公司不确定自己是否已经承诺**。核心洞察：**对话本身不是承诺**——AI 客服/采购 agent 的每句话如果不锚定到可验证的业务状态记录，就只是谈话而非交易。共享记录让「说过什么」变成「承诺了什么」的可审计链。
> **业务桥**：协作席（AGT-024）协议层——母婴业务的采购 agent/渠道协作/客服承诺的可审计基建。

---

## ① 算法原理

### 核心思想

对话式协作的致命缺口：说了什么≠承诺了什么。承诺需要三要素锚定——签名身份（谁说的）、业务状态快照（基于什么说的）、版本链（先前的承诺是否已被修订失效）。

### 关键机制

- **签名记录**：AT Protocol 签名保证身份与内容不可抵赖。
- **状态锚定**：每个承诺挂业务状态快照——报价/库存/条款版本。
- **修订失效链**：报价修订自动使先前评估失效，延迟确认不产生承诺。

### 业务含义

母婴 B 端协作（采购议价/渠道供货/达人商务）中 AI agent 的话语权责必须可审计——「你们的 agent 答应过这个价」与「我们没承诺过」的纠纷只能由共享记录裁决。

---

## ② 母婴出海应用案例

**AGT-024 的承诺可审计三闸**：母婴业务的 agent 触点越来越多（采购议价 agent/达人商务 agent/客服承诺补偿），每个都是潜在纠纷源。第一闸，**承诺-对话分离登记**——agent 对话中的承诺性表述（价格/时效/补偿/退换条件）必须实时登记为结构化承诺记录，与闲聊分离：对话结束时的承诺清单是 agent 交付物的一部分——没有登记的话语不产生义务，这既是保护企业也是保护客户预期；第二闸，**状态快照绑定**——每条承诺记录必须绑定做出承诺时的业务状态快照：「明天发货」承诺时必须快照当前库存与物流能力——事后纠纷的裁决依据是承诺时刻的状态而非对话文本的解释战；第三闸，**修订链版本管理**——报价/条款的任何修订生成新版本并显式标记先前版本失效：基于旧报价的下游决策（客户的比价/内部审批）自动收到失效通知——延迟确认不产生承诺，静默过期的承诺是纠纷的定时炸弹。

---

## ③ 代码模板

```python
"""承诺可审计：承诺登记、状态快照、修订失效链"""

def commitment_registry(utterance: dict) -> dict:
    """承诺性表述实时登记"""
    if utterance.get("is_commitment") and not utterance.get("registered"):
        return {"valid": False,
                "rule": "没有登记的话语不产生义务——既保护企业也保护客户预期"}
    return {"valid": True}

def state_snapshot(commitment: dict) -> dict:
    """承诺必须绑定状态快照"""
    snap = commitment.get("state_snapshot", {})
    if not (snap.get("inventory") is not None and snap.get("timestamp")):
        return {"binding": False,
                "rule": "裁决依据是承诺时刻的状态而非对话文本的解释战"}
    return {"binding": True}

def revision_chain(quote: dict) -> dict:
    """修订使先前版本失效"""
    if quote.get("revised") and not quote.get("prior_invalidated"):
        return {"valid": False,
                "rule": "延迟确认不产生承诺——静默过期的承诺是纠纷的定时炸弹"}
    return {"valid": True}

# 场景 1：承诺登记
c = commitment_registry({"is_commitment": True, "registered": True})
assert c["valid"]
assert not commitment_registry({"is_commitment": True, "registered": False})["valid"]

# 场景 2：状态快照
s = state_snapshot({"state_snapshot": {"inventory": 50, "timestamp": "2026-12-08T10:00"}})
assert s["binding"]
assert not state_snapshot({"state_snapshot": {}})["binding"]

# 场景 3：修订链
r = revision_chain({"revised": True, "prior_invalidated": True})
assert r["valid"]
assert not revision_chain({"revised": True, "prior_invalidated": False})["valid"]
print(f"[✓] 承诺三闸：登记分离、快照绑定 {s['binding']}、修订失效链")
```


---

## ④ 技能关联

- 幻觉防线联动：[Skill-CSHallucination-MultiAgent-Mitigation](../16-智能体工程/Skill-CSHallucination-MultiAgent-Mitigation.md)——客服错误承诺的法律责任与登记制的互补
- 诚信机制联动：[Skill-HonestyMechanism-Marketplace-Agent-Reputation](../10-MAS/Skill-HonestyMechanism-Marketplace-Agent-Reputation.md)——承诺记录是声誉惩罚的证据基础
- 组织边界联动：[Skill-OIBAR-DecisionBoundary-Externalization](../10-MAS/Skill-OIBAR-DecisionBoundary-Externalization.md)——承诺权限是决策边界外化的核心条款

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中高——承诺登记与状态快照需要系统工程 |
| 效果杠杆 | 高——B 端纠纷裁决与客服责任的基建层 |
| 风险点 | 登记颗粒度的权衡，过细影响对话流畅性 |
| 母婴适配 | 高客单+高情绪品类，承诺纠纷成本双倍 |
