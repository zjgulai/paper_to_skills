---
title: Collaboration Contracts — 跨组织工业 agent 协作契约：账本处置权有护栏 74% vs 无护栏 32%
doc_type: knowledge
module: 04-供应链
topic: collabcontracts-crossorg-industrial-agents
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.38111
roadmap_phase: phase4
expert_seats:
  - AGT-015
---

# Skill Card: 协作契约——采购/供应商/物流 agent 在授权边界内询价谈判调系统：无契约护栏的 agent 协作规范正确率腰斩

> **论文**：Collaboration Contracts for Cross-Organizational Industrial Agents (2026)
> **arXiv**：2611.38111 | **画布机制**: `C-043 采购履约` | **席位**: `AGT-015`
> **反直觉来源**：采购、供应商和物流 agent 在授权范围内查询信息、谈判条款、调用企业系统。论文最清晰的对比结果关于**账本派生处置权范围**：有契约护栏时规范结果正确率 **74%**，无护栏仅 **32%**——差出一倍以上。核心洞察：跨组织 agent 协作的失败不是沟通不畅而是**处置权边界没有机器可执行的契约化**——供应商 agent 能查什么、改什么、承诺什么，如果只靠 prompt 描述而没有运行时治理，越界是迟早的事。契约构建+运行时治理+问责+经验复用构成完整抽象。
> **业务桥**：契约席（AGT-015）治理层——母婴采购 agent 化进程中，供应商协作的权限边界契约化是规模化前提。

---

## ① 算法原理

### 核心思想

跨组织 agent 协作需要机器可执行的协作契约：权限范围、谈判边界、系统调用白名单、承诺效力——运行时治理而非事后审计。

### 关键机制

- **处置权契约化**：agent 能处置什么（查询/修改/承诺）按账本派生范围显式编码。
- **运行时治理**：越界动作在执行时被拦截而非事后发现——74% vs 32% 的差距来源。
- **问责与经验复用**：契约执行记录形成可追溯问责链，经验跨契约复用。

### 关键数字

有护栏规范正确率 74% vs 无护栏 32%（挑战案例集）。

---

## ② 母婴出海应用案例

**AGT-015 的采购协作契约三闸**：母婴采购 agent 化场景——自动询价/比价/订单跟进/异常协商，对接供应商与物流商系统。第一闸，**处置权矩阵明示**——采购 agent 的权限按动作类型×金额×对象分级：查询不限、改期需阈值内、价格承诺必须人审——矩阵写进机器可执行配置而非写在 SOP 文档里，运行时强制；第二闸，**承诺效力分级**——agent 对外发出的任何承诺性表述分级：信息性（交期估计）自动、约束性（价格/账期）必须附人选确认或限定额度——32% 的无护栏正确率意味着三分之一的时间 agent 在越权承诺；第三闸，**跨契约经验账本**——供应商履约表现（准时率/质量异常/协商配合度）按契约执行记录沉淀为经验账本：新契约谈判时历史表现自动加载——采购经验不该随人员流动流失，契约执行数据是组织的供应链记忆。

---

## ③ 代码模板

```python
"""协作契约：处置权矩阵、承诺分级、经验账本"""

def disposition_matrix(action: dict) -> dict:
    """动作×金额×对象分级"""
    atype, amount = action.get("type"), action.get("amount", 0)
    if atype == "query":
        return {"permitted": True, "level": "自由"}
    if atype == "price_commitment":
        if amount > 5000 or not action.get("human_confirmed"):
            return {"permitted": False,
                    "rule": "32% 无护栏正确率意味着三分之一时间 agent 在越权承诺——价格承诺必须人审"}
        return {"permitted": True, "level": "额度内"}
    return {"permitted": False, "rule": "未定义动作默认拒绝"}

def commitment_tier(utterance: dict) -> dict:
    """承诺效力分级"""
    if utterance.get("binding") and not utterance.get("human_confirmed"):
        return {"issuable": False,
                "rule": "约束性承诺必须人选确认或限定额度——矩阵进配置不进文档"}
    return {"issuable": True}

def experience_ledger(supplier: dict) -> dict:
    """履约经验跨契约复用"""
    hist = supplier.get("performance_history", {})
    if not hist.get("contract_records"):
        return {"loaded": False, "rule": "新契约谈判必须加载历史表现——经验不该随人员流动流失"}
    return {"loaded": True, "records": len(hist["contract_records"])}

# 场景 1：处置权
assert disposition_matrix({"type": "query"})["permitted"]
assert not disposition_matrix({"type": "price_commitment", "amount": 10000})["permitted"]
assert disposition_matrix({"type": "price_commitment", "amount": 1000, "human_confirmed": True})["permitted"]

# 场景 2：承诺分级
assert not commitment_tier({"binding": True, "human_confirmed": False})["issuable"]
assert commitment_tier({"binding": True, "human_confirmed": True})["issuable"]

# 场景 3：经验账本
e = experience_ledger({"performance_history": {"contract_records": [1, 2, 3]}})
assert e["loaded"] and e["records"] == 3
print(f"[✓] 契约三闸：处置权分级、承诺人审、经验账本 {e['records']} 条")
```


---

## ④ 技能关联

- 谈判均衡联动：[Skill-Supplier-Negotiation-Equilibrium-Guard](Skill-Supplier-Negotiation-Equilibrium-Guardrail.md)——谈判策略层与运行时治理层配对
- 承诺协议联动：[Skill-A2B-SharedRecords-Commitment-Design](../14-用户分析/Skill-A2B-SharedRecords-Commitment-Design.md)——承诺登记是契约执行记录的基础设施
- 供应商救济联动：[Skill-SupplierRelief-ExAnte-Timing-Estimation](Skill-SupplierRelief-ExAnte-Timing-Estimation.md)——救济时机估计依赖契约执行数据

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中高——运行时治理需系统集成 |
| 效果杠杆 | 高——越权承诺的损失是合同级 |
| 风险点 | 矩阵过粗影响 agent 效率，需渐进收紧 |
| 母婴适配 | 多供应商多品类采购，契约化是规模化前提 |
