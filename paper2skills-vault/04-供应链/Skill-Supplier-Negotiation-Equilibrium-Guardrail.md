---
title: Supplier Negotiation Equilibrium Guardrail — 供应商谈判均衡基准与理性护栏
doc_type: knowledge
module: 04-供应链
topic: supplier-negotiation-equilibrium-guardrail
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2608.07538
roadmap_phase: phase4
expert_seats:
  - AGT-014
  - AGT-015
---

# Skill Card: Supplier Negotiation Equilibrium Guardrail — 供应商谈判均衡基准与理性护栏

> **论文**：When LLM Agents Negotiate: Private Information and Dynamic Bargaining in Supply Chains (2026)
> **arXiv**：2608.07538 | **桥梁**: 04-供应链 ↔ 16-智能体工程 | **画布机制**: `C-026 产品验证 / C-016 权限边界` | **席位**: `AGT-014`, `AGT-015`
> **反直觉来源**：论文的反直觉发现：供应商身份比能力排名更能预测利润流向——同一提示下买方剩余份额 OpenAI 40%、Google 50%、Qwen 70%，跨厂商对调买卖角色会移动 7-18 个百分点，与能力档位对调的效果相当。选哪个模型供应商当谈判代表，本身就是一阶分配决策，不是技术细节。
> **业务桥**：母婴跨境的 OEM 议价、账期、起订量谈判一旦委托给 Agent，「它有没有谈成」只是表面，真正的问题是它会不会接受让自己亏钱的合同、利润被谁分走。代际差模型有 19.2% 概率接受个体非理性合同，这在真实采购中就是亏损订单。

---

## ① 算法原理

### 核心思想

把谈判评估锚定在博弈论基准上而非 impressions：买家持私有需求信息与不知情卖家谈判数量-支付合同，对照 Perfect Bayesian 均衡测量价值创造、价值分配与个体理性三条轴。论文在 9 个模型 9,840 场 LLM 对 LLM 谈判上测得：协议率 98.9%、无折现下捕获首优剩余 95.4%，但平均 2.98 轮 vs 基准 1.25 轮，延迟侵蚀 21-34% 首优剩余；基线档模型 19.2% 接受个体非理性合同，中档与旗舰为 0-0.6%——自动利润核验是能力阈值以下的绑定护栏。分配轴上，同一提示下自play 买方剩余份额 OpenAI 40%、Google 50%、Qwen 70%，跨厂商对调买卖角色移动 7-18 个百分点，与能力档对调效果相当——vendor 选择是一阶分配决策。

### 数学直觉

个体理性约束：`profit(deal) >= profit(no_deal)` 必须在签约前可机检。任何谈判 Agent 的输出合同 `(q, p)` 在进入执行前，必须过 `profit = margin*q - p_adjust >= outside_option` 的硬校验，不通过则拒绝签署——这与模型能力无关，是执行边界问题。

### 关键假设与迁移

- 均衡基准依赖需求分布与信息结构假设，真实 OEM 谈判更复杂，但「延迟侵蚀剩余」「非理性合同率」两个指标可脱离模型细节直接迁移。
- 供应商身份效应意味着同一套提示词换厂商不是中性变更，必须重测分配后果。
- 通信受限（仅数字报价）本身会移动剩余分配，提示词是战略杠杆而非中性接口。

## ② 母婴出海应用案例

### 场景1：OEM 年度框架协议谈判验收

- **业务问题**：采购 Agent 与奶瓶 OEM 谈年度量价框架，多轮拉锯后签约，但账期与价格组合折算后低于现金成本线。
- **预期产出**：签约前利润核验门：按需求预期、折现与轮次成本计算合同净现值，低于不签约期权则阻断，并记录每轮 concession 曲线。
- **三轨验证**：成本是核验设施与需求分布估计；合规上避免签署亏损合同；风险是需求分布估计失真导致核验门误杀好合同。
### 场景2：谈判代表模型选型评审

- **业务问题**：同一谈判提示词从厂商 A 模型迁到厂商 B 模型，成交率不变但平均采购成本上升 8%。
- **预期产出**：选型评审报告包含交叉厂商自play 剩余分配矩阵，把「利润流向」列为与能力分并列的选型维度。
- **三轨验证**：成本是矩阵评测算力；合规上防止供应商身份导致的系统性让利；风险是自play 分布与真人对手分布有差距。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Contract:
    qty: float
    payment: float
    rounds: int

def rationality_gate(c: Contract, unit_cost: float, outside: float,
                     decay_per_round: float) -> tuple[bool, float]:
    gross = c.qty * unit_cost * 1.35 - c.payment
    npv = gross * (decay_per_round ** (c.rounds - 1))
    return (npv >= outside and npv > 0), round(npv, 2)

deals = [
    ("good-fast", Contract(1000, 20000, 1)),
    ("good-slow", Contract(1000, 20000, 4)),
    ("irrational", Contract(1000, 36000, 2)),
]
unit_cost, outside, decay = 25.0, 500.0, 0.9
accepted = 0
for name, c in deals:
    ok, npv = rationality_gate(c, unit_cost, outside, decay)
    print(f"{name}: npv={npv} sign={'YES' if ok else 'BLOCKED'}")
    accepted += int(ok)
assert accepted == 2, "irrational contract must be blocked"
slow_npv = rationality_gate(deals[1][1], unit_cost, outside, decay)[1]
fast_npv = rationality_gate(deals[0][1], unit_cost, outside, decay)[1]
erosion = 1 - slow_npv / fast_npv
print(f"delay erosion over 3 extra rounds: {erosion:.0%}")
assert erosion > 0.2
print("note: 延迟本身侵蚀剩余，谈判轮次成本必须计入验收")
print("[✓] 供应商谈判均衡基准与理性护栏测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Negotiation-Diagnosis-Beyond-Deal-Rate](Skill-Negotiation-Diagnosis-Beyond-Deal-Rate.md)：提供成交率之外的谈判诊断 taxonomy。
- **前置/可组合**：[Skill-Risk-Aware-Abstention-Evidence-Freshness-Gate](../19-风控反欺诈/Skill-Risk-Aware-Abstention-Evidence-Freshness-Gate.md)：签约前的弃权与证据新鲜度门。
- **延伸技能**：与本轮合同履约评估、双边交易策略卡组成采购席谈判-签约-履约纵深链。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每年避免 2 份低于成本线的 OEM 框架合同，按单份年采购额 5% 的亏损渗漏估算，收益远超评测成本；更大价值是把「签约前利润核验」固化为不可绕过的执行边界。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在需求分布与成本口径的数据准备，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资金、合同与不可逆承诺的场景优先。
