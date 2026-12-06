---
title: EComStage Tri-Phase Agent Eval — 感知/规划/行动三阶段电商 agent 评估
doc_type: knowledge
module: 16-智能体工程
topic: ecomstage-triphase-eval
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2601.02752
roadmap_phase: phase4
expert_seats:
  - AGT-036
  - AGT-037
---

# Skill Card: EComStage Tri-Phase Eval — 电商 agent 三阶段评估框架

> **论文**：EComStage: A Three-Stage Reasoning Evaluation for E-commerce Agents (2026)
> **arXiv**：2601.02752 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-036`, `AGT-037`
> **反直觉来源**：总均分 80 的 agent 可能是感知 95/规划 58 的瘸子——而规划（多约束权衡）恰是购物决策最有商业价值的环节；30+ 模型评测证实 Planning 是普遍的能力断崖。
> **业务桥**：母婴新生儿套装的多约束组合规划是品类核心场景；阶段门槛制+商家侧沙箱隔离。

---

## ① 算法原理

### 核心思想

电商 agent 的能力评估长期用单任务 benchmark 拼盘，忽视电商决策的**阶段性结构**——用户购物决策实际经历感知（理解商品/需求）、规划（比较/权衡/预算分配）、行动（下单/加购/咨询）三阶段，每阶段的认知要求本质不同。EComStage 按此三阶段构建评估框架：**Perception**（商品理解、需求识别、属性提取）、**Planning**（多商品比较、预算约束下的组合优化、权衡推理）、**Action**（最终决策执行、工具调用、商家侧操作），7 类任务覆盖买家侧与**商家侧**双视角。

### 关键机制

- **阶段分解诊断**：30+ 主流 LLM 的系统评测显示模型在 Perception 阶段普遍较强，但 **Planning 阶段（多约束权衡）是能力断崖**——这恰是购物决策最有商业价值的环节。
- **商家侧任务**：不同于既有 benchmark 只看买家导购，EComStage 覆盖商家侧的定价、listing 优化、客服处置等操作型任务，更贴近平台与卖家的真实 agent 应用场景。

### 关键数字

7 类任务、30+ LLM 参评；Planning 阶段普遍成为性能瓶颈，验证了阶段分解评估的诊断价值。

---

## ② 母婴出海应用案例

**售前导购席（AGT-036）与售后席（AGT-037）的 agent 选型雷达**：母婴导购 agent 的核心挑战恰在 Planning 阶段——「预算 2000 元给新生儿备齐喂养用品，奶瓶要防胀气、奶粉要一段、还要留出应急预算」这种多约束组合优化。用三阶段框架做 agent 上线前诊断：Perception（能否正确识别「6 个月宝宝」对应的段数/尺码/材质安全标准）、Planning（预算约束下的品类组合与优先级排序）、Action（加购/领券/凑单的工具执行）。席位红线：**阶段通过率必须全部达标才允许上线，总均分不能掩盖单阶段短板**——一个 Perception 95 分但 Planning 60 分的导购 agent 会系统性推荐错配的组合；商家侧任务（改价/改库存/客服处置）的评估必须在与买家侧隔离的沙箱数据上进行，防止测试污染生产数据。

---

## ③ 代码模板

```python
"""EComStage 三阶段评估：阶段门槛制（非均分制）、商家侧沙箱隔离"""

def stage_eval(agent_outputs: dict) -> dict:
    """三阶段独立评分：perception/planning/action"""
    return {stage: round(sum(scores) / len(scores), 2)
            for stage, scores in agent_outputs.items()}

def launch_gate(stage_scores: dict, threshold: float = 70.0) -> dict:
    """阶段门槛制：任一阶段不达标即拒绝，总均分不能掩盖短板"""
    weak = [s for s, v in stage_scores.items() if v < threshold]
    if weak:
        return {"decision": "rejected", "weak_stages": weak,
                "reason": "阶段短板不可被均分掩盖"}
    return {"decision": "launch", "min_stage": min(stage_scores.values())}

def merchant_task_guard(env: str) -> dict:
    """商家侧操作型任务必须沙箱隔离"""
    if env == "production":
        return {"allowed": False, "reason": "商家侧评估禁止生产数据，防污染"}
    return {"allowed": True}

scores = {"perception": 95.0, "planning": 58.0, "action": 88.0}
mean = sum(scores.values()) / 3
g = launch_gate(scores)
assert mean > 80 and g["decision"] == "rejected" and "planning" in g["weak_stages"],     "均分 80+ 但 planning 短板必须拦截"
good = {"perception": 85.0, "planning": 76.0, "action": 82.0}
assert launch_gate(good)["decision"] == "launch"
assert not merchant_task_guard("production")["allowed"]
assert merchant_task_guard("sandbox")["allowed"]
print(f"[✓] EComStage 门禁：均分 {mean:.0f} 的 agent 因 planning 58 被拒，"
      f"全阶段达标才放行，商家侧沙箱隔离生效")
```

---

## ④ 技能关联

- 互补：[Skill-Shopping-Reasoning-Rubric-Harness](../06-增长模型/Skill-Shopping-Reasoning-Rubric-Harness.md)——评分细则 harness 与本卡阶段框架互为表里
- 治理对：[Skill-Session-Control-Shopping-Agent-State-Track](../06-增长模型/Skill-Session-Control-Shopping-Agent-State-Track.md)——会话状态追踪是运行时治理，本卡是上线前诊断
- 售后桥：[Skill-Complaint-Handling-Information-Asymmetry-Harness](../07-NLP-VOC/Skill-Complaint-Handling-Information-Asymmetry-Harness.md)——Action 阶段的客服处置评估延伸

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——评估框架可直接复用，无需训练 |
| 效果杠杆 | 中——避免错配 agent 上线的隐性损失 |
| 风险点 | 阶段划分的边界case（咨询算 planning 还是 action）需业务裁定 |
| 母婴适配 | 新生儿套装/喂养组合的多约束规划是品类核心场景，planning 诊断价值极高 |

