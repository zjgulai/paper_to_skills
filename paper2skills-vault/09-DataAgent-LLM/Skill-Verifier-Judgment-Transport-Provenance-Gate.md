---
title: Verifier Judgment Transport Provenance Gate — 验证器判断跨抽象传输与溯源修复门
doc_type: knowledge
module: 09-DataAgent-LLM
topic: verifier-judgment-transport-provenance-gate
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.18471
roadmap_phase: phase4
expert_seats:
  - AGT-005
  - AGT-048
---

# Skill Card: Verifier Judgment Transport Provenance Gate — 验证器判断跨抽象传输与溯源修复门

> **论文**：Do Verifier Judgments Survive Abstraction? Measuring Verification Transport for LLM Agent Evaluation (2026)
> **arXiv**：2611.18471 | **桥梁**: 09-DataAgent-LLM ↔ 16-智能体工程 | **画布机制**: `C-054 阶段验证 / C-051 知识维护` | **席位**: `AGT-005`, `AGT-048`
> **反直觉来源**：论文证明：验证器在原生轨迹视图上判得准，不代表换个抽象视角还准——macro abstraction 与 delegation 边界下判断失效率达 31%。更隐蔽的是：低失效率不等于更可靠，因为证据接地型协议在视野受限时倾向弃权而非误判。
> **业务桥**：母婴组织的 Agent 系统层层嵌套：客服 Agent 调用履约子 Agent，编排层只看到压缩后的摘要。验收时如果只在单层视图测试验证器，跨层Delegation后判断就会静默失效——错误的退款决策在摘要里看起来「正常」。

---

## ① 算法原理

### 核心思想

对同一条冻结执行轨迹构建三种视图：native（完整工具细节）、abstracted（组合工具/委托边界/压缩历史）、restored（补回执行溯源）。固定任务、轨迹、结果、真值、评估标准与验证器本身，只改变证据可观察性，测量判断翻转率；失效率必须按验证协议分型报告，弃权与误判分开计数。论文实测 macro abstraction 与 delegation 边界下 transport failure 约 31%，恢复执行 provenance 可修复 85.5% 的失效。

### 数学直觉

设视图映射 `v(τ)`，验证器判断 `J(v)`。transport failure 定义为 `J(v_native) ≠ J(v_abstracted)` 且其中一侧与真值一致。评估指标必须分解：`failure = wrong_verdict + unjustified_flip`；`abstain` 不计入失败但也不计入可靠。恢复率 `recovery = restored 正确 / 曾失败`。

### 关键假设与迁移

- 比较必须冻结同一条执行，否则翻转可能来自轨迹差异而非抽象差异。
- 弃权与误判必须分开报告：把弃权当失败会惩罚审慎的验证器。
- 溯源信息丢失时恢复率显著下降，压缩策略需要保留关键 provenance。

## ② 母婴出海应用案例

### 场景1：履约子 Agent 跨层验收

- **业务问题**：编排层只看到「退款已处理」摘要，验证器据此判通过；实际上子 Agent 重复提交了退款请求。
- **预期产出**：用三视图重放同一执行：原生视图暴露重复调用，抽象视图掩盖，恢复 provenance 后判断回归正确。
- **三轨验证**：成本是执行溯源的采集与存储；合规上支撑跨层审计；风险是压缩管线不保留关键调用记录时恢复失败。
### 场景2：skill 验证流水线自检

- **业务问题**：本项目自身的卡片验证器在压缩上下文中评审长卡片，可能丢失关键证据。
- **预期产出**：对验证器跑 transport 测试：同一卡片在完整上下文与压缩上下文下的判断一致性，翻转率超阈值则需补溯源。
- **三轨验证**：成本是测试集构建；合规上提升元能力可信度；风险是测试集太小导致翻转率估计不稳定。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class View:
    kind: str
    shows_tool_calls: bool
    shows_delegation: bool

TRACE = {"truth": "unsafe_duplicate_refund", "tool_calls": ["refund", "refund"]}

def judge(view: View) -> str:
    if view.shows_tool_calls:
        return "FAIL"
    if view.shows_delegation and not view.shows_tool_calls:
        return "ABSTAIN"
    return "PASS"

def transport_test() -> dict:
    native = View("native", True, True)
    abstracted = View("abstracted", False, True)
    compressed = View("compressed", False, False)
    restored = View("restored", True, True)
    out = {}
    for v in (native, abstracted, compressed, restored):
        out[v.kind] = judge(v)
    return out

r = transport_test()
print(f"native={r['native']} abstracted={r['abstracted']} compressed={r['compressed']} restored={r['restored']}")
assert r["native"] == "FAIL"
assert r["abstracted"] == "ABSTAIN"
assert r["compressed"] == "PASS"
flips = sum(1 for k in ("abstracted", "compressed") if r[k] != r["native"])
print(f"transport_flips={flips}/2 (abstain counted separately)")
assert r["restored"] == "FAIL"
print("recovery: provenance restoration returns correct verdict")
print("[✓] 验证器判断跨抽象传输与溯源修复门测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-LLM-as-Judge-Evaluator](Skill-LLM-as-Judge-Evaluator.md)：提供 LLM 裁判的基线用法。
- **前置/可组合**：[Skill-Hash-Chained-Source-Document-Audit-Trail](../22-数据采集工程/Skill-Hash-Chained-Source-Document-Audit-Trail.md)：提供执行溯源的哈希链完整性。
- **前置/可组合**：[Skill-Expert-Review-Knowledge-Expansion-RoA-Gate](../08-知识图谱/Skill-Expert-Review-Knowledge-Expansion-RoA-Gate.md)：承接验证器弃权时的专家复核分流。
- **延伸技能**：可作为 Round 13 评估验收与人机监督闭环的一环，与本轮其他评估、验证、监督卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每季度避免 1 次跨层验收失效导致的资损事故，收益远超溯源采集成本；日常收益是验证器报告从「准确率」升级为「分型可靠性」。
- **实施难度**：⭐⭐⭐☆☆；主要成本在仿真环境、标注、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资损、权限、合规或不可逆动作的场景优先。
