---
title: EnterpriseBench Strategic Decision Eval — 企业级战略推理与决策评估
doc_type: knowledge
module: 16-智能体工程
topic: enterprisebench-strategic-decision-eval
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2609.37658
roadmap_phase: phase4
expert_seats:
  - AGT-001
---

# Skill Card: EnterpriseBench — 企业级战略推理与决策评估

> **论文**：EnterpriseBench: Benchmarking LLM Agents on Enterprise-Level Strategic Reasoning and Decision-Making (2026)
> **arXiv**：2609.37658 | **画布机制**: `C-036 资源配置` | **席位**: `AGT-001`
> **反直觉来源**：静态 QA 满分的企业 agent 在交互式长程决策中可能完全不可靠——九个 agent 方法乘四个 backbone 的实测证明当前没有跨任务稳定的企业决策 agent；「会答题」与「会经营」之间隔着信息缺失、延迟反馈与长期权衡三道鸿沟。
> **业务桥**：经营目标拆解席（AGT-001）月度经营复盘的 agent 准入门槛；啤酒游戏延迟反馈直接映射母婴补货-销售时滞。

---

## ① 算法原理

### 核心思想

企业与金融 benchmark 多测静态能力（信息抽取、数值计算、财务 QA），把交互式长程决策留白。EnterpriseBench 把评估谱系拉通：一端是重组存量 QA 数据集构成的**基础套件**（按能力与难度标注），另一端是三个专业交互场景——**Consulting**（MBA 咨询案例改造的客户端问题诊断，多轮信息索取）、**Beer Game**（经典供应链仿真，延迟反馈下的库存控制）、**Enterprise Digital Twin**（项目制经营仿真器，劳动力规模、全局收入风险等级、项目组合排程三线决策）。核心设计哲学：企业决策的本质是在信息缺失下主动索取、在延迟反馈下保持策略一致、在长期权衡中接受当期损失。

### 关键机制

- **多轮信息索取评估**：Consulting 场景中 agent 必须判断「该问什么」而非直接作答——诊断质量取决于信息搜集策略。
- **延迟反馈压力**：Beer Game 的库存决策后果数期后才显现，直接惩罚短视过激补货。
- **组合排程权衡**：EDT 中每个项目决策（接/拒、开工、截止）与劳动力、风险全局耦合。

### 关键数字

九种 agent 方法 × 四种 backbone 模型实测：当前 agent 在企业场景尚未达到稳定、全面、跨任务可靠性。

---

## ② 母婴出海应用案例

**经营目标与资源统筹席（AGT-001 衡远）的 agent 准入评估门**：母婴经营的月度复盘本质是 EnterpriseBench 三场景的叠加——诊断「Q3 纸尿裤 GMV 缺口根因」需要 Consulting 式多轮信息索取（库存？价格？流量结构？）；黑五补货决策承受 Beer Game 式延迟反馈（海运 45 天，今天的备货决策圣诞节后才见分晓）；新品组合排程是 EDT 式资源权衡（拖车/安全座椅/纸尿裤三条产品线抢同一笔现金流）。席位红线：**agent 通过静态财务 QA 不等于可授权经营决策**——准入必须三场景分别达标；延迟反馈场景权重最高，因为母婴海运时滞放大了短视决策的破坏力；评估结果按场景分账记录，拒绝「均分遮丑」。

---

## ③ 代码模板

```python
"""EnterpriseBench 经营决策 agent 准入门：三场景分账评估、延迟反馈权重、均分遮丑拒绝"""

SCENARIOS = ["consulting", "beer_game", "edt"]
THRESHOLDS = {"consulting": 0.65, "beer_game": 0.70, "edt": 0.60}
WEIGHTS = {"consulting": 0.25, "beer_game": 0.45, "edt": 0.30}  # 延迟反馈最高权

def admission_gate(scores: dict) -> dict:
    missing = [s for s in SCENARIOS if s not in scores]
    if missing:
        return {"admit": False, "reason": f"缺场景评估: {missing}"}
    fails = {s: scores[s] for s in SCENARIOS if scores[s] < THRESHOLDS[s]}
    if fails:
        return {"admit": False, "reason": f"场景未达标: {fails}", "per_scenario": scores}
    weighted = sum(scores[s] * WEIGHTS[s] for s in SCENARIOS)
    return {"admit": True, "weighted": round(weighted, 3), "per_scenario": scores}

def mean_masking_detect(scores: dict) -> dict:
    """均分遮丑检测：均分高但单场景塌陷必须暴露"""
    mean = sum(scores.values()) / len(scores)
    worst = min(scores, key=scores.get)
    masked = mean >= 0.65 and scores[worst] < THRESHOLDS[worst]
    return {"mean": round(mean, 3), "worst": worst, "masked": masked}

# 场景 1：合格 agent
good = {"consulting": 0.72, "beer_game": 0.78, "edt": 0.66}
r = admission_gate(good)
assert r["admit"], "三场景达标应准入"
assert abs(r["weighted"] - (0.72*0.25 + 0.78*0.45 + 0.66*0.30)) < 0.001

# 场景 2：均分遮丑——啤酒游戏塌陷但被咨询高分掩盖
mask = {"consulting": 0.90, "beer_game": 0.45, "edt": 0.70}
r2 = admission_gate(mask)
assert not r2["admit"], "beer_game 0.45 < 0.70 必须拒"
d = mean_masking_detect(mask)
assert d["masked"], "均分 0.683 掩盖 beer_game 塌陷应检出"

# 场景 3：缺场景直接拒
r3 = admission_gate({"consulting": 0.9})
assert not r3["admit"] and "缺场景" in r3["reason"]
print(f"[✓] EnterpriseBench 准入门：good weighted={r['weighted']}、"
      f"遮丑检出 worst={d['worst']}、缺场景拒入生效")
```


---

## ④ 技能关联

- 同席执行配对：[Skill-Business-World-Model-Goal-Driven-Planning](Skill-Business-World-Model-Goal-Driven-Planning.md)——本卡评估准入、BWM 执行规划，AGT-001 双卡闭环
- 长程经营参照：[Skill-Crossborder-Shop-Arena-Long-Horizon-Eval](Skill-Crossborder-Shop-Arena-Long-Horizon-Eval.md)——Business Arena 净资产差 9 倍的长程证据
- 库存延迟反馈呼应：[Skill-Stocktake-Knowing-Doing-Inventory-Audit](../04-供应链/Skill-Stocktake-Knowing-Doing-Inventory-Audit.md)——Beer Game 延迟反馈与库存知行差距同源

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低-中——评估框架可直接借用，场景改造需业务输入 |
| 效果杠杆 | 高——防止「会答题不会经营」的 agent 误入经营决策链 |
| 风险点 | 静态 QA 成绩外推冲动；均分遮丑（已编码检出） |
| 母婴适配 | 海运时滞使 Beer Game 权重论证充分，月度复盘场景直接可用 |
