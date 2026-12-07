---
title: Inventory Clarify-Optimize Hybrid Agent — 库存澄清-优化混合智能体
doc_type: knowledge
module: 04-供应链
topic: inventory-clarify-optimize-hybrid-agent
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2601.00121
roadmap_phase: phase4
expert_seats:
  - AGT-016
  - AGT-017
---

# Skill Card: Inventory Clarify-Optimize Hybrid Agent — 库存澄清-优化混合智能体

> **论文**：Ask, Clarify, Optimize: Human-LLM Agent Collaboration for Smarter Inventory Control (2025)
> **arXiv**：2601.00121 | **桥梁**: 04-供应链 ↔ 16-智能体工程 | **画布机制**: `C-044 供需计划 / C-029 库存策略` | **席位**: `AGT-016`, `AGT-017`
> **反直觉来源**：把 LLM 当端到端库存优化器会产生“幻觉税”；让它只做需求语义澄清和参数抽取、把随机优化交给求解器，论文报告库存成本相对交互式 GPT-4o 基线下降 32.1%。
> **业务桥**：母婴中小企业没有专业库存科学家，但不能让 LLM 直接拍补货量；正确分工是先问清需求分布、缺货惩罚、保质期和资金约束，再由可审计优化器给出 (s,S) 或订货策略。

---

## ① 算法原理

### 核心思想

混合架构严格解耦语义推理与数学计算：LLM 负责访谈、澄清服务水平、缺货惩罚、持有成本、需求分布和业务约束；优化器负责随机动态规划或库存策略求解；LLM 再解释权衡。论文在 70 个测试实例上报告 32.1% 成本降低（标准差 17.8%）和 97.1% win rate。

### 数学直觉

库存决策目标是最小化期望总成本 `E[C(pi)] = holding + penalty + ordering`。LLM 不直接输出最优 π，而输出结构化参数 θ；优化器求解 `pi* = argmin_pi E[C(pi|theta,D)]`。若 θ 缺失或服务水平目标冲突，系统必须追问而不是猜。

### 关键假设与迁移

- LLM 只做语义接口，不直接执行随机推理或库存数学。
- 服务水平、缺货成本、提前期和需求分布必须显式确认。
- 论文成本改善是 benchmark 环境结果，不能直接承诺为生产节省。

## ② 母婴出海应用案例

### 场景1：奶粉保质期补货参数访谈

- **业务问题**：采购只说要“别断货也别压太多”，没有缺货成本、保质期损耗和账期约束。
- **预期产出**：先输出澄清问题清单，确认后生成可审计 (s,S) 策略与成本桥。
- **三轨验证**：成本是参数访谈流程接入；合规上避免黑箱自动下单；风险是需求分布误设导致优化器精确地做错。
### 场景2：旺季多 SKU 现金约束补货

- **业务问题**：纸尿裤、湿巾、奶瓶共享现金预算，LLM口头建议无法比较边际缺货损失。
- **预期产出**：把自然语言约束编译为优化输入，输出 SKU 级订货量、放弃项和现金占用解释。
- **三轨验证**：成本是SKU成本主数据；合规上保留采购审批；风险是供应商MOQ/交期未结构化。

## ③ 代码模板

```python
PARAMS = {"holding":0.5,"penalty":2.83,"service_target":0.90,"lead_time":7}
CANDIDATES = [
    {"name":"no_buffer","cost":1288.4},
    {"name":"llm_guess","cost":1120.0},
    {"name":"solver_policy","cost":871.57},
]

def grounded(params):
    required = {"holding","penalty","service_target","lead_time"}
    return required.issubset(params) and 0 < params["service_target"] < 1

def choose(rows, params):
    if not grounded(params):
        return "CLARIFY_FIRST", None
    best = min(rows, key=lambda x: x["cost"])
    return "OPTIMIZE", best

status, best = choose(CANDIDATES, PARAMS)
assert status == "OPTIMIZE" and best["name"] == "solver_policy"
print(f"status={status} policy={best['name']} cost={best['cost']:.2f}")
incomplete = {"holding":0.5}
assert choose(CANDIDATES, incomplete)[0] == "CLARIFY_FIRST"
print("missing_params=clarify_before_optimize")
print("[✓] 库存澄清-优化混合智能体测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-HumanLLMOR-Inventory-Complementarity](Skill-HumanLLMOR-Inventory-Complementarity.md)：已有互补性证据卡，本卡补“先澄清再优化”的执行接口。
- **前置/可组合**：[Skill-Replenishment-Parameter-Calibration](Skill-Replenishment-Parameter-Calibration.md)：提供补货参数校准的下游落点。
- **延伸技能**：可作为 Round 31 缺口席承接资格、执行门禁与效果审计组合的一部分，与同批库存、制造、CRM、财务终局卡联动。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若在备货旺季减少一部分过度安全库存与缺货损失，价值来自现金占用下降和服务水平稳定，不是让LLM替代计划员。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在业务参数结构化、工具接口、状态日志或评测环境接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资金、毛利、质量放行或自动执行权限的场景优先。
