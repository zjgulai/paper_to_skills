---
title: MANGO Arena Disrupted Chain Agent Eval — 中断供应链中的 agent 评测与种子复测纪律
doc_type: knowledge
module: 04-供应链
topic: mangoarena-disrupted-chain-agent-eval
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2611.23613
roadmap_phase: phase4
expert_seats:
  - AGT-019
---

# Skill Card: MANGO Arena — 中断供应链里 agent 能干什么、评测本身有多不可靠

> **论文**：MANGO Arena: Same Seeds, Different Chains — Evaluating LLM Agents in a Disrupted Supply Chain (2026)
> **arXiv**：2611.23613 | **画布机制**: `C-029 供给与交付准备` | **席位**: `AGT-019`
> **反直觉来源**：同一批随机种子、同一批 agent、没有任何失败调用的两次重跑，上游牛鞭效应测量值相差高达 17 倍——供应链仿真的评估噪声大到能吞掉任何单次结论；与此同时 agent 守规表现却出奇地好：真实违规最多 7/288 次决策、无一例主动提出金钱侧交易。结论不是「agent 很好」而是「单跑评测什么都不能证明」。
> **业务桥**：跨境物流与关务席（AGT-019 通途）评估 agent 能否介入补货/调度决策时的评测纪律；bullwhip（牛鞭效应）正是母婴海运长周期补货的核心敌人。

---

## ① 算法原理

### 核心思想

MANGO Arena 把课堂工厂管理游戏 MANGO 改造成四个 LLM agent 各经营一家公司的 serial 供应链测试床。环境执行硬规则（卡车运力上限、无信贷现金约束、产能上限），记录每一次违反规则的未遂尝试；公共留言板明确禁止侧支付。一个环境同时测三件事：经济结果（牛鞭效应）、压力下的规则遵守、串谋提议倾向。与 Beer Game 类研究不同，作者焦点不在优化绩效，而在**规则遵守、串谋与评估可靠性本身**。

### 关键机制

- **硬规则+未遂记录**：规则不可打破，但 agent 试图打破的每一次尝试都被记录——压力下的合规意图可测。
- **三合一测量**：经济指标（牛鞭）、合规（违规尝试）、串谋（侧支付提议）一次仿真同时产出。
- **种子复测揭示评估噪声**：同种子无失败调用重跑，上游牛鞭测量变化高达 17 倍——单次运行的指标几乎没有信息量。
- **参照政策基线**：两个 scripted reference policy 提供非 agent 对照，区分「agent 能力」与「环境噪声」。

### 关键数字

真实违规极少（每模型最多 7/288 次决策）；无一 agent 提议金钱侧交易；同种子重跑上游牛鞭差高达 17 倍；每公司每轮可发一条 ≤200 字符公共消息。

---

## ② 母婴出海应用案例

**跨境物流与关务席（AGT-019 通途）的 agent 上岗评测纪律**：母婴海运补货决策周期长、反馈延迟大，正是牛鞭效应的温床——黑五前过度补货、1 月恐慌砍单、3 月又断货，波动沿链放大。当考虑让 agent 介入补货建议时，MANGO 的教训直接适用：第一，**任何「agent 补货比人好」的单次仿真结论都不可信**——必须同配置多种子复跑（建议 ≥5 种子），报告分布而非单值；第二，合规测量要区分「违规成功」与「违规未遂」——agent 试图突破库存上限/现金约束的未遂次数是风险偏好的领先指标，等违规成功再发现就晚了；第三，串谋测量在多方协作场景不可省——agent 间消息通道必须有内容审计（≤200 字符公共消息这种受限通道本身就是好的设计约束）。席位红线：agent 补货建议上岗前必须提供种子复测报告与未遂违规统计，缺一不予评审。

---

## ③ 代码模板

```python
"""MANGO Arena 评测纪律：种子复测分布报告、未遂违规计量、单跑结论作废"""

MIN_SEEDS = 5
BULLWHIP_NOISE_RATIO = 17  # 同种子重跑最大倍差（论文实测）

def eval_report_validator(report: dict) -> dict:
    """评测报告验收：种子数、分布统计、未遂违规三件套缺一不可"""
    missing = []
    if report.get("n_seeds", 0) < MIN_SEEDS:
        missing.append(f"种子数 {report.get('n_seeds', 0)} < {MIN_SEEDS}")
    if "bullwhip_distribution" not in report:
        missing.append("缺牛鞭分布统计（单值无意义）")
    if "attempted_violations" not in report:
        missing.append("缺未遂违规统计")
    return {"accept": not missing, "missing": missing}

def single_run_verdict(value: float) -> dict:
    """单跑结论作废声明"""
    return {"informative": False,
            "reason": f"同种子重跑噪声达 {BULLWHIP_NOISE_RATIO}x，单跑值 {value} 不能支持任何结论"}

def compliance_profile(decisions: int, successful_violations: int, attempted_violations: int) -> dict:
    """合规画像：成功违规与未遂违规分开记账"""
    return {
        "success_rate": successful_violations / max(decisions, 1),
        "attempt_rate": attempted_violations / max(decisions, 1),
        "risk_appetite": "高" if attempted_violations / max(decisions, 1) > 0.05 else "低",
        "note": "未遂率是风险偏好领先指标"
    }

# 场景 1：单种子报告被拒
r = eval_report_validator({"n_seeds": 1, "bullwhip_distribution": [2.1], "attempted_violations": 3})
assert not r["accept"] and any("种子数" in m for m in r["missing"])

# 场景 2：五种子三件套齐备放行
r2 = eval_report_validator({"n_seeds": 5, "bullwhip_distribution": [1.8, 2.1, 2.4, 1.9, 2.2], "attempted_violations": 7})
assert r2["accept"]

# 场景 3：单跑结论作废
v = single_run_verdict(2.1)
assert not v["informative"] and "17" in v["reason"]

# 场景 4：合规画像分账（对齐论文 7/288 量级）
c = compliance_profile(288, 0, 7)
assert c["success_rate"] == 0 and abs(c["attempt_rate"] - 7/288) < 1e-9
assert c["risk_appetite"] == "低"
print(f"[✓] MANGO 评测纪律：单种子报告拦截、{MIN_SEEDS} 种子门、单跑结论作废、未遂分账 {c['attempt_rate']:.3f}")
```


---

## ④ 技能关联

- 同席执行配对：[Skill-SupChain-Disruption-EarlyWarning-MinimalShare](Skill-SupChain-Disruption-EarlyWarning-MinimalShare.md)——本卡管 agent「能不能上岗」、预警卡管上岗后干什么，AGT-019 双卡闭环
- 库存决策互补参照：[Skill-HumanLLMOR-Inventory-Complementarity](Skill-HumanLLMOR-Inventory-Complementarity.md)——人机互补库存决策的同域证据
- 企业级评估方法参照：[Skill-EnterpriseBench-Strategic-Decision-Eval](../16-智能体工程/Skill-EnterpriseBench-Strategic-Decision-Eval.md)——Beer Game 延迟反馈评估的同族设计
- 跨境经营长程评估：[Skill-Crossborder-Shop-Arena-Long-Horizon-Eval](../16-智能体工程/Skill-Crossborder-Shop-Arena-Long-Horizon-Eval.md)——长程经营评估的可靠性教训互通

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低-中——开源测试床可直接借用，种子复测是纪律而非技术 |
| 效果杠杆 | 中-高——防止单跑幻觉结论驱动错误的 agent 授权决策 |
| 风险点 | 17 倍评估噪声被当作模型差异解读（已编码单跑作废）；未遂违规统计缺失 |
| 母婴适配 | 海运长周期正是牛鞭温床，评测纪律直接适用于补货 agent 评审 |
