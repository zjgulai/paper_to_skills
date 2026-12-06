---
title: EU Law Agent Compliance Architecture — 欧盟法下 AI Agent 合规架构
doc_type: knowledge
module: 21-合规决策
topic: eu-law-agent-compliance-architecture
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2604.04604
roadmap_phase: phase4
expert_seats:
  - AGT-044
  - AGT-043
---

# Skill Card: AI Agents Under EU Law — 多法叠加的合规架构

> **论文**：AI Agents Under EU Law: A Compliance Architecture for AI Providers (2026)
> **arXiv**：2604.04604 | **画布机制**: `C-044 合规红线` | **席位**: `AGT-044` `AGT-043`
> **反直觉来源**：人类监督者正在变成「责任海绵」——吸收他们实际上无法预防的系统故障责任，形成反向激励；形式化的人类监督如果只是合规姿态，反而制造比无人监督更差的法律责任结构。
> **业务桥**：合规席+法务席的欧盟市场 agent 部署框架；母婴出海欧盟是 GDPR+AI Act+CRA 三法叠加的最高压场景。

---

## ① 算法原理

### 核心思想

AI agent——自主规划、调用外部工具、 reduced human involvement 执行多步动作链的系统——正规模化部署于客服到临床决策支持到关键基础设施。欧盟 AI Act（Regulation 2024/1689）以风险分级框架监管，但**不孤立运作**：provider 同时面对 GDPR、Cyber Resilience Act、Digital Services Act、Data Act、Data Governance Act 及行业立法的叠加义务。论文识别出结构性张力：**人类监督者风险变成「liability sponge」**——吸收其无法现实预防的系统故障责任，形成反向激励。合规架构必须区分 provider 义务与 deployer 义务（二者可合一也可分离），agent provider 与 model provider 也可能是不同主体。

### 关键机制

- **多法叠加映射**：AI Act 风险分级 × GDPR 数据保护 × CRA 网络安全 × DSA 平台义务——同一 agent 系统同时落在多部法律辖域。
- **责任链分离**：provider/deployer/model provider 三方义务各自独立，合同不能消除法定义务。
- **监督实效性**：形式化 HITL（每次机械点确认）不等于有效监督——法律看的是干预的现实可能性。

### 关键证据

论文系统梳理 agent 特有挑战：多步动作链的责任归因、工具调用的法律定性、自主程度与监督义务强度的配比。

---

## ② 母婴出海应用案例

**产品合规与隐私席（AGT-044 安界）与法务席的欧盟部署前置审计**：母婴出海欧盟的 agent 应用——客服 agent（GDPR 儿童数据敏感）、定价 agent（DSA 透明度）、内容生成 agent（AI Act 披露义务）——每一个都多法叠加。落地三件套：第一，**部署前义务映射**——该 agent 在哪些法律辖域、provider/deployer 角色如何分配、儿童数据特殊规则是否触发；第二，**监督实效性设计**——审核人员必须有真实干预窗口与技术能力，形式化确认按钮是 liability sponge 制造机；第三，**责任链文档化**——与模型供应商、部署合作方的责任边界书面化。席位红线：**儿童相关 agent 交互默认触发 GDPR 儿童条款增强审查**；客服 agent 的自主程度越高、监督义务越重——「全自主+事后抽查」在欧盟法系下是高危结构；合规架构评审必须在部署前完成，事后补合规的成本是事前设计的数量级倍数。

---

## ③ 代码模板

```python
"""EU Law 合规门禁：多法映射、监督实效、责任海绵检测、儿童增强审查"""

LAWS = ["AI-Act", "GDPR", "CRA", "DSA", "Data-Act"]

def obligation_mapping(agent: dict) -> dict:
    applicable = []
    if agent.get("autonomy") == "high":
        applicable.append("AI-Act")
    if agent.get("processes_personal_data"):
        applicable.append("GDPR")
    if agent.get("consumer_facing"):
        applicable.append("DSA")
    return {"applicable": applicable or ["AI-Act"], "count": len(applicable)}

def liability_sponge_detect(oversight: dict) -> dict:
    """形式化确认=责任海绵制造机"""
    realistic_window = oversight.get("intervention_window_sec", 0) >= oversight.get("min_needed_sec", 30)
    has_capability = oversight.get("operator_trained", False)
    if oversight.get("auto_confirm_ui") or not (realistic_window and has_capability):
        return {"sponge_risk": True,
                "reason": "监督者无现实干预能力——formalistic oversight 制造 liability sponge"}
    return {"sponge_risk": False}

def child_data_escalation(agent: dict) -> dict:
    if agent.get("child_interaction") or agent.get("child_data"):
        return {"review": "enhanced", "reason": "儿童条款增强审查强制"}
    return {"review": "standard"}

def autonomy_oversight_ratio(agent: dict) -> dict:
    if agent.get("autonomy") == "full" and agent.get("oversight") == "post-hoc-sampling":
        return {"structure": "HIGH-RISK", "reason": "全自主+事后抽查在欧盟法系下高危"}
    return {"structure": "acceptable"}

cs = {"autonomy": "high", "processes_personal_data": True, "consumer_facing": True}
m = obligation_mapping(cs)
assert m["count"] == 3 and "GDPR" in m["applicable"]

bad = {"auto_confirm_ui": True}
assert liability_sponge_detect(bad)["sponge_risk"]
good = {"intervention_window_sec": 120, "min_needed_sec": 30, "operator_trained": True}
assert not liability_sponge_detect(good)["sponge_risk"]

assert child_data_escalation({"child_interaction": True})["review"] == "enhanced"

risky = {"autonomy": "full", "oversight": "post-hoc-sampling"}
assert autonomy_oversight_ratio(risky)["structure"] == "HIGH-RISK"
print(f"[✓] EU Law 门禁：多法映射 {m['count']} 部、责任海绵检出、"
      f"儿童增强审查、全自主+抽查结构高危标记")
```

---

## ④ 技能关联

- 运行时执行配对：[Skill-CTrace-Runtime-GDPR-Conformance](Skill-CTrace-Runtime-GDPR-Conformance.md)——本卡静态义务架构、CTrace 运行时谓词监控，合规双层闭环
- 税务实务参照：[Skill-Tax-Practice-Risk-Planning-Benchmark](Skill-Tax-Practice-Risk-Planning-Benchmark.md)——授权分级与执业终审的责任结构同源
- 专利法务呼应：[Skill-Patent-Agent-Task-Suite-Benchmark](../21-合规决策/Skill-Patent-Agent-Task-Suite-Benchmark.md)——法务席能力评估的姊妹卡

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——义务映射需法务参与，架构评审可流程化 |
| 效果杠杆 | 高——欧盟市场合规是入场券而非可选项 |
| 风险点 | liability sponge 结构（已编码检测）；多法叠加遗漏 |
| 母婴适配 | 儿童数据+消费者直面+跨境三重敏感，增强审查价值最高 |
