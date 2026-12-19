---
title: B2B Quote Confidence-Gated Delegation — B2B报价置信门控委派
doc_type: knowledge
module: 06-增长模型
topic: b2b-quote-confidence-gated-delegation
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2611.11234
roadmap_phase: phase4
expert_seats:
  - AGT-025
  - AGT-041
---

# Skill Card: B2B Quote Confidence-Gated Delegation — B2B报价置信门控委派

> **论文**：LoMASA: A Local Multi-Agent Sales Assistant with Confidence-Gated Delegation for B2B Quoting (2026)
> **arXiv**：2611.11234 | **桥梁**: 06-增长模型 ↔ 17-价格优化 ↔ 16-智能体工程 | **画布机制**: `C-035 价格与促销授权` | **席位**: `AGT-025`, `AGT-041`
> **反直觉来源**：报价 Agent 的价值不是把每单都自动答完，而是知道哪些报价不能自己拍板；LoMASA 只让销售员处理 19.5% 决策，38.0% 自动成交，42.5% 被硬规则直接升级。
> **业务桥**：母婴 B2B 批发报价里，数量、折扣、账期和成本每天都在变；真正可托付的系统必须把价格计算交给代码，把低置信或越权动作交给经理，而不是让 LLM 用一段话把毛利冒险吞掉。

---

## ① 算法原理

### 核心思想

把报价决策拆成三层：代码重算价格、毛利、库存和付款条件；小模型做单次 forward 的选项判断并读答案概率作为置信度；低置信或触发硬规则时升级给大模型/经理。LLM 不能覆盖价格硬约束，只能在被允许的决策集合内选择。论文在 500 个模拟 episode 的测试拆分上显示：1512 个测试决策中 42.5% 走硬规则升级、38.0% 自动结算、19.5% 留给销售员；System-2 只介入 1.5% commit 决策。

### 数学直觉

设硬规则谓词为 H(q)，模型最大选项概率为 p_b。委派函数是 `delegate = H(q) OR (p_b < tau)`；只有当 `not delegate` 且代码校验 `margin >= floor` 时才允许自动 commit。优化目标不是准确率单点，而是风险—覆盖率曲线下面积 AURC、升级成本和延迟的联合约束。

### 关键假设与迁移

- 价格、毛利、账期、库存覆盖必须由确定性代码重算，LLM 输出只作选择不作算术事实。
- 硬规则优先级高于所有模型置信度；越权折扣、负毛利、超限账期不得被提示词说服。
- 论文证据来自模拟 B2B quoting episodes，不是母婴生产成交数据。

## ② 母婴出海应用案例

### 场景1：批发客户改量改账期

- **业务问题**：母婴经销商把 2,000 包纸尿裤改为 3,500 包并要求 60 天账期，销售Agent若直接顺嘴承诺会压穿毛利与现金。
- **预期产出**：输出自动报价/经理升级/禁止承诺三态，并附价格重算轨迹、毛利底线、账期现金影响。
- **三轨验证**：成本是规则与价格表结构化；合规上避免未经授权折扣；风险是模拟置信度在真实客户语境漂移，需先影子运行。
### 场景2：成本异动后的报价冻结

- **业务问题**：汇率或原材料让成本单日波动超过阈值，历史报价单继续被客户追问。
- **预期产出**：触发硬规则冻结自动承诺，生成经理简报说明旧价失效、可售库存覆盖与新底价。
- **三轨验证**：成本是ERP成本同步；合规上保留人工批准；风险是过度升级导致销售响应慢，需要按AURC调阈值。

## ③ 代码模板

```python
DECISIONS = [
    {"id":"q1","hard_rule":False,"confidence":0.91,"margin":0.18,"floor":0.12},
    {"id":"q2","hard_rule":False,"confidence":0.42,"margin":0.20,"floor":0.12},
    {"id":"q3","hard_rule":True,"confidence":0.96,"margin":0.25,"floor":0.12},
    {"id":"q4","hard_rule":False,"confidence":0.95,"margin":0.07,"floor":0.12},
]
TAU = 0.70

def route(d):
    if d["hard_rule"]:
        return "MANAGER_HARD_RULE"
    if d["margin"] < d["floor"]:
        return "BLOCK_MARGIN"
    if d["confidence"] < TAU:
        return "SYSTEM2_REVIEW"
    return "AUTO_COMMIT"

out = {d["id"]: route(d) for d in DECISIONS}
assert out == {"q1":"AUTO_COMMIT","q2":"SYSTEM2_REVIEW","q3":"MANAGER_HARD_RULE","q4":"BLOCK_MARGIN"}
print("routes=" + ",".join(f"{k}:{v}" for k,v in out.items()))
print("[✓] B2B报价置信门控委派测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-B2B-Tiered-Contract-Quote-Optimization](../17-价格优化/Skill-B2B-Tiered-Contract-Quote-Optimization.md)：提供阶梯报价与账期经济测算上游。
- **前置/可组合**：[Skill-Sales-Rule-to-Action-Compliance-Gap-Gate](../19-风控反欺诈/Skill-Sales-Rule-to-Action-Compliance-Gap-Gate.md)：补销售话术到动作之间的合规断层。
- **延伸技能**：可作为 Round 31 缺口席承接资格、执行门禁与效果审计组合的一部分，与同批库存、制造、CRM、财务终局卡联动。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每个旺季避免数笔负毛利批发承诺，并把销售经理从重复改价中释放出来，收益来自毛利止损与响应速度，而不是替代销售。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在业务参数结构化、工具接口、状态日志或评测环境接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资金、毛利、质量放行或自动执行权限的场景优先。
