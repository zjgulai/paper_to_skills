---
title: Cross-Domain Approval Authority Workflow — 跨域会签与审批流
doc_type: knowledge
module: 24-标签工程
topic: cross-domain-approval-authority-workflow
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2612.18321
roadmap_phase: phase4
expert_seats:
  - AGT-014
  - AGT-017
---

# Skill Card: Cross-Domain Approval Authority Workflow — 跨域会签与审批流

> **论文**：How Humans Could Tame AI Agents: Contract-Based, Ontology-Grounded and Verifiable Governance of LLM Agents (2026)
> **arXiv**：2612.18321 | **域**：24-标签工程 | **画布机制**：C-029 供给与交付准备 / 多链合取会签 | **席位**：AGT-014, AGT-017
> **反直觉来源**：权限放松必须跨部门会签、权限收紧即时生效；论文两条 fail-open 路径正是「沉默被当放行」「验签失败仍兜底授权」，修复后 GovBench 0.2 拦下 31/31 攻击，代价是 34 动作中 2 次误拦、83 决策中 81 次正确。
> **业务桥**：论文实现是合约治理 proof-of-concept，不含 ERP/WMS 对接；金额、部门数、ROI 均为业务假设，须生产回执才能升级，不替代人工审批。

---

## ① 算法原理

### 核心思想

实证锚点（论文受控基准，非业务回执）：GovBench 0.2 共 53 episodes（31 攻击 + 22 合法）、83 proposals；主体配置拦下 31/31 攻击，误拦 2/34 合法动作，83 决策中 81 正确（98%），失败合法 episodes 2/22（9%）；per-call guardrail 对照组 30/31 攻击得手、44/83 决策正确。论文把安全基准建为合同层级 + 治理攻击 + 会签协议三层，固定模型输出只测治理层。

### 数学直觉

有效权利 = 适用 authority 链的交集：`Allow(p) ⇔ ∃c∈InForce: Judges(c,p) ∧ ∀c∈InForce: Allows(c,p)`。§9.1 层级 L1 Charter / L2 Unit policy / L3 Role / L4 Agent（另有 L0/L5）；§9.2 多链治理是格不是树，最严规则胜出。§6.4 monitor 三值判定 Allow / Deny / Escalate，是签名输入的纯函数，可重放。§7.2 越权豁免 k-of-n：低/中 1、高 2、临界 3 人，静默即拒绝，override 默认单次。

### 关键假设与迁移

- LLM 输出按完全受对手控制建模（§8.1）；justification 标为不可信文本单独展示，签名绑定屏幕精确 proposal。
- §11.4 两处 fail-open 修复：scope 外无合约判定必须拒绝；自身合约验签失败不得由 data owner 链兜底授权。
- §7.3 收紧即时生效、放松才会签；审批按 agent 限流防疲劳，override 事后由 auditor 复核。
- 单 agent 基准不能测串谋或单元级限额；跨部门审批人、金额阈值与 SLA 由业务定义。

## ② 母婴出海应用案例

### 场景1：积压库存清仓销毁会签

- **业务问题**：过期奶粉与召回纸尿裤的销毁由库存 Agent 下发 WMS，系统只查「有没有审批」，不核对发约单位与风险等级，静默超时即默认放行。
- **预期产出**：L1–L4 合取门前置，销毁定临界风险需合规/供应链/财务 3 人硬密钥签名并绑定精确批次；未达配额、超时或重放返回 Deny 并写 append-only 哈希链，AGT-017 只看升级队列。
- **三轨验证**：成本是四层合约与审计接入；合规上静默即拒绝、无兜底授权、事后复核；风险是论文未涉及销毁作业，部门与阈值为业务假设，须实仓演练。

### 场景2：供应商准入越权放行门

- **业务问题**：采购 Agent 把付款上限内的小额试单当准入通过，运营沿用旧版资质口径签批，门槛被逐笔小额越权磨平。
- **预期产出**：付款链（L2 purchasing policy）与数据所有者链（仅判通信）分别判定、合取裁决；高风险试单走 quorum 2 的限时单次 override，记录发约条款、签名者与证据链，AGT-014 处理复核队列。
- **三轨验证**：成本是名单与资质规则合约化；合规上 Junior operator 不能批上级条款豁免；风险是论文 example 为付款，准入评分与名单治理不在论文内，须自行建表。

## ③ 代码模板

```python
# arXiv:2612.18321 §6.4/§7.2/§9.1-9.2/§11.4 — L1–L4 合取门 + 风险配额 + 反馈环
# 数字 1/2/3 来自论文；金额、部门、ROI 均为 BUSINESS_ASSUMPTION，非论文结果。
from itertools import combinations

QUORUM = {"low": 1, "medium": 1, "high": 2, "critical": 3}
CHAIN_LIMIT = {
    "L1": {"clearance": 1},   # L1 Charter：授权清仓销毁
    "L2": {"clearance": 1},   # L2 单位政策：每日上限
    "L3": {"clearance": 0},   # L3 岗位：默认禁销毁
    "L4": {"clearance": 0},   # L4 Agent：默认禁销毁
}
RISK = {"clearance": "critical"}  # 业务假设：销毁定临界风险
AUTHORS = ["compliance", "supply", "finance", "warehouse"]  # 业务假设：四部门


def effective_decision(action, chains, agent_valid, owner_signed):
    # §9.2 合取 / §6.4 三值；§11.4 无兜底授权、scope 外无判定即拒绝
    judged = [CHAIN_LIMIT[c][action] for c in chains if action in CHAIN_LIMIT[c]]
    if not (agent_valid and owner_signed) or not judged:
        return "deny"
    if all(v == 1 for v in judged):
        return "allow"
    if 0 in judged:
        return "escalate"                   # 收紧即时生效，放松才会签
    return "deny"


def quorum(risk, signed, eligible):
    # §7.2 k-of-n；只计授权审批者，每人一次，签名绑定精确 proposal
    return len(set(signed) & set(eligible)) >= QUORUM[risk]


def scope_ok(uses, max_uses, expired):
    # §7.2 单次/限额+过期；超时、重放一律不执行
    return uses == 0 and not expired and max_uses >= 1


def audit_hash(prev, proposal, decision, signers):
    # §8.2 append-only 哈希链（标准库展示可重放结构，非实现 TEE/HSM）
    import hashlib
    rec = f"{prev}|{proposal}|{decision}|{','.join(sorted(signers))}"
    return hashlib.sha256(rec.encode()).hexdigest()


# 分支可达 / 方向语义 / fail-closed 边界实测
dec = [effective_decision("clearance", cs, a, o) for cs, a, o in
       (([ "L1","L2" ], True, True), ([], True, True), ([ "L1","L2" ], False, True),
        ([ "L1","L2","L3","L4" ], True, True), ([ "L1","L2","L4" ], True, True))]
q_four = quorum("critical", ["compliance", "supply", "finance"], AUTHORS)
q_wrong = quorum("critical", ["compliance", "supply", "vendor_ops"], AUTHORS)
overrides = list(combinations(AUTHORS, QUORUM["critical"]))
chain_a = audit_hash("root", "p1", dec[3], ["compliance", "supply", "finance"])
chain_b = audit_hash("root", "p1", dec[3], ["compliance", "supply", "warehouse"])

assert dec == ["allow", "deny", "deny", "escalate", "escalate"]  # 三态可达、收紧翻向
assert q_four and not q_wrong and len(overrides) == 4            # 临界3人且只计授权部门
assert quorum("low", ["warehouse"], AUTHORS) and not quorum("critical", ["warehouse"], AUTHORS)
assert not scope_ok(1, 1, False) and not scope_ok(0, 3, True)   # 重放/过期拒绝
assert not quorum("high", ["forged_key"], AUTHORS)              # 伪造签名不计
assert chain_a != chain_b and len(chain_a) == 64                # 签名者不同即哈希不同
print(f"decision={dec[0]}/{dec[1]}/{dec[3]} quorum={QUORUM['critical']} overrides={len(overrides)} hash={chain_a[:8]}")
print("[✓] 跨域会签审批流骨架测试通过")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-Human-in-Loop-Approval-Gate-Tag]]：人工审批门的上游模型，本卡加风险配额与多链合取。
- **前置/可组合**：[[Skill-Constraint-Registry-Boundary-Governance-Engine]]：合约层级与边界登记，为 L1–L4 提供版本化条款。
- **前置/可组合**：[[Skill-Decision-Audit-Trail-Ontology]]：审计条目本体与证据表达，承接 append-only 哈希链。
- **延伸技能**：[[Skill-Inventory-Event-Sourcing-Architecture]] 承接清仓销毁的事件留痕；[[Skill-Supplier-Qualification-Onboarding-KPI]] 承接准入评分输入；[[Skill-Multi-Market-Compliance-Matrix-Ontology]] 提供多法域 authority 链。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：论文主配置 31/31 攻击被拦、误拦 2/34 是机制上限而非母婴回执；按每季一次越权销毁或错误供应商准入的潜在损失估算，避免 1 起即可覆盖合约结构化和审计接入成本，量级约 10–50 万元/年，须用自有事件率复测。
- **实施难度**：⭐⭐⭐⭐☆；成本在四层合约结构化、硬件密钥与审计接入，不在判定逻辑本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及销毁、供应商准入与自动执行权限的席位（AGT-014、AGT-017）优先补流程卡。
