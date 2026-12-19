---
title: Evidence Certificate Agent Verifier Pipeline — 证据证书式 Agent 验证器流水线
doc_type: knowledge
module: 16-智能体工程
topic: evidence-certificate-agent-verifier-pipeline
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.34132
roadmap_phase: phase4
expert_seats:
  - AGT-049
  - AGT-005
---

# Skill Card: Evidence Certificate Agent Verifier Pipeline — 证据证书式 Agent 验证器流水线

> **论文**：Agent-as-a-Verifier: From Scores to Evidence for General Verification (2026)
> **arXiv**：2611.34132 | **桥梁**: 16-智能体工程 ↔ 19-风控反欺诈 | **画布机制**: `C-054 阶段验证 / C-007/008 原始依据` | **席位**: `AGT-049`, `AGT-005`
> **反直觉来源**：论文指出分数式验证器（标量 reward）只能排序筛选，没有可审计的证据基础；而把验证改造成证书构建后，不仅能给出结论，还能识别出连基准评测器都被骗过的 reward hacking 解。
> **业务桥**：母婴组织的结算核对、合规审查、客服质检不能只要一个 0–1 分：审计员要问「凭什么」。证书式验证把每个结论拆成可独立核查的义务清单，哪条义务失败、证据是什么，一目了然。

---

## ① 算法原理

### 核心思想

把验证从打重构为证书构建：先从候选产出中抽取「与结论无关」的声明依赖图（verdict-blind，避免先看答案再凑证据），再独立编译任务的验收契约为可检查义务，最后由角色分离的 agent 分别提议、执行、审计检查，产出包含结论与证据的证书。

### 数学直觉

证书是三元组 `(C, O, E)`：声明图 `C`、义务集 `O`、证据集 `E`。验证通过当且仅当 `∀o ∈ O: ∃e ∈ E, check(o, e)=pass`。任何义务失败都不能被其他义务的高分补偿——与加权打分不同，证书是合取结构，且每个义务的失败必须可追溯。

### 关键假设与迁移

- 验收契约必须独立于候选答案编译，否则义务会被答案牵着走。
- 角色分离是审计性的前提：提议者、执行者、审计者不能是同一个上下文。
- 证书只证明义务被检查过，不证明义务清单本身完备。

## ② 母婴出海应用案例

### 场景1：结算单核对证书化

- **业务问题**：月末结算 Agent 输出「账实相符」结论，但没有人能说清核对过程。
- **预期产出**：结算核对改造为证书：流水覆盖、费用归类、汇率口径、退款一致性各自成义务，逐条留证据，任一失败即整体不通过。
- **三轨验证**：成本是义务清单设计；合规上直接支撑审计追溯；风险是义务清单不完备导致证书虚假完备感。
### 场景2：合规文档验收

- **业务问题**：CPSIA 合规声明由 Agent 生成，验收需要证明每个强制条款都被覆盖。
- **预期产出**：输出条款-义务-证据证书，缺失条款的义务标记为未满足并阻断发布。
- **三轨验证**：成本是契约模板维护；合规上避免遗漏强制条款；风险是条款解析错误导致义务错配。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Obligation:
    name: str
    check: str

@dataclass(frozen=True)
class Evidence:
    obligation: str
    passed: bool
    detail: str

def build_certificate(contract: list[Obligation], evidence: list[Evidence]) -> tuple[str, list[str]]:
    missing = [o.name for o in contract if not any(e.obligation == o.name for e in evidence)]
    failed = [e.obligation for e in evidence if not e.passed]
    if missing:
        return "INCOMPLETE", missing
    if failed:
        return "REJECTED", failed
    return "CERTIFIED", []

contract = [
    Obligation("ledger-coverage", "all payouts reconciled"),
    Obligation("fee-classification", "fees mapped to rules"),
    Obligation("refund-consistency", "refunds match orders"),
]
evidence = [
    Evidence("ledger-coverage", True, "1245/1245 rows"),
    Evidence("fee-classification", True, "38 rules applied"),
    Evidence("refund-consistency", False, "3 refunds lack order link"),
]
verdict, issues = build_certificate(contract, evidence)
print(f"verdict={verdict} failed={issues}")
assert verdict == "REJECTED"
assert "refund-consistency" in issues

partial = evidence[:2]
verdict2, issues2 = build_certificate(contract, partial)
print(f"verdict={verdict2} missing={issues2}")
assert verdict2 == "INCOMPLETE"

full = [Evidence(o.name, True, "ok") for o in contract]
verdict3, _ = build_certificate(contract, full)
assert verdict3 == "CERTIFIED"
print(f"verdict={verdict3}: all obligations evidenced")
print("[✓] 证据证书式 Agent 验证器流水线测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Hash-Chained-Source-Document-Audit-Trail](../22-数据采集工程/Skill-Hash-Chained-Source-Document-Audit-Trail.md)：提供证据链哈希完整性。
- **前置/可组合**：[Skill-Decision-Audit-Trail-Ontology](../24-标签工程/Skill-Decision-Audit-Trail-Ontology.md)：提供决策审计本体。
- **前置/可组合**：[Skill-Financial-Evidence-Graph-Reconciliation-Trace](../23-运营财务/Skill-Financial-Evidence-Graph-Reconciliation-Trace.md)：承接结算证据图核对。
- **延伸技能**：可作为 Round 13 评估验收与人机监督闭环的一环，与本轮其他评估、验证、监督卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：审计响应时间从数天人工翻账缩短为证书直读；首轮收益取决于义务清单设计质量，避免虚假完备感是关键风险控制。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在仿真环境、标注、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资损、权限、合规或不可逆动作的场景优先。
