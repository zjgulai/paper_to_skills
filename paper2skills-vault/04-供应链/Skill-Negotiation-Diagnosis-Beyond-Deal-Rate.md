---
title: Negotiation Diagnosis Beyond Deal Rate — 超越成交率的谈判质量诊断
doc_type: knowledge
module: 04-供应链
topic: negotiation-diagnosis-beyond-deal-rate
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2605.13909
roadmap_phase: phase4
expert_seats:
  - AGT-014
---

# Skill Card: Negotiation Diagnosis Beyond Deal Rate — 超越成交率的谈判质量诊断

> **论文**：TERMS-Bench: Diagnosing LLM Negotiation Agents Beyond Deal Rate (2026)
> **arXiv**：2605.13909 | **桥梁**: 04-供应链 ↔ 16-智能体工程 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-014`
> **反直觉来源**：论文的反直觉发现：成交率已经接近饱和——除最弱模型外，被测模型几乎都能谈成deal。当「能不能成交」不再是区分度，真正的能力差隐藏在成交质量里：剩余分配、让步节奏、条款结构与对手类型的适配。用成交率做谈判 Agent 验收等于没有验收。
> **业务桥**：母婴跨境 OEM 谈判中「谈成了」常常意味着「让过头了」。采购席需要的不是成交喜报，而是知道这笔合同比基准多付出了多少、让步发生在哪一轮、是否对手类型被误读。

---

## ① 算法原理

### 核心思想

把谈判评估从结果指标扩展为诊断 taxonomy：对手是环境模拟的参数化随机 kernel 加语言实现层，保证可比与可复现；在成交率饱和的前提下，用结构化诊断维度拆解谈判质量——剩余捕获、让步模式、轮次效率、条款适配。论文核心实证：成交率除最弱模型外接近饱和，诊断区分度必须来自成交之外的维度。

### 数学直觉

谈判质量是多维向量 `Q = (surplus_share, concession_profile, round_efficiency, term_fit)`，成交只是进入评估的前提条件 `deal = true`。两个成交率相同的 Agent 可以在剩余捕获上相差数十个百分点；诊断报告必须按维度分解而非给单一总分。

### 关键假设与迁移

- 参数化对手 kernel 保证复现，但真实供应商行为谱更宽，结论应按对手类型分层外推。
- 诊断维度的权重与业务目标强相关，不存在脱离目标的「通用谈判分」。
- 语言实现层与决策 kernel 分离是复现关键，迁移时要保留这一架构。

## ② 母婴出海应用案例

### 场景1：年度议价复盘诊断

- **业务问题**：采购团队年度复盘时只有「成交价 vs 去年」一个数字，无法回答谈判能力是否在进步。
- **预期产出**：按诊断 taxonomy 输出年度谈判质量报告：剩余捕获趋势、让步轮次分布、不同供应商类型下的表现分层。
- **三轨验证**：成本是谈判记录结构化；合规上无额外风险；风险是基准线缺失导致诊断变玄学。
### 场景2：谈判 Agent 上线前分型验收

- **业务问题**：两个候选谈判 Agent 试点成交率都是 95%，无法选型。
- **预期产出**：分型验收报告在剩余捕获、轮次效率、让步节奏上给出区分，并标注各维度对采购成本的敏感度。
- **三轨验证**：成本是对抗性仿真场次；合规上避免高成本让利型 Agent 上线；风险是仿真对手与真实供应商分布偏差。

## ③ 代码模板

```python
deals = [
    {"agent": "A", "deal": True, "surplus_share": 0.62, "rounds": 3, "early_concession": 0.05},
    {"agent": "A", "deal": True, "surplus_share": 0.58, "rounds": 4, "early_concession": 0.08},
    {"agent": "B", "deal": True, "surplus_share": 0.41, "rounds": 2, "early_concession": 0.22},
    {"agent": "B", "deal": True, "surplus_share": 0.44, "rounds": 2, "early_concession": 0.19},
]

def diagnose(rows):
    out = {}
    for r in rows:
        a = out.setdefault(r["agent"], {"deals": 0, "surplus": [], "rounds": [], "early": []})
        a["deals"] += int(r["deal"])
        a["surplus"].append(r["surplus_share"])
        a["rounds"].append(r["rounds"])
        a["early"].append(r["early_concession"])
    for a, d in out.items():
        n = len(d["surplus"])
        print(f"agent-{a}: deal_rate={d['deals']/n:.0%} "
              f"avg_surplus={sum(d['surplus'])/n:.2f} "
              f"avg_rounds={sum(d['rounds'])/n:.1f} "
              f"early_concession={sum(d['early'])/n:.2f}")
    return out

out = diagnose(deals)
sa = sum(out["A"]["surplus"]) / 2
sb = sum(out["B"]["surplus"]) / 2
assert abs((sum(1 for r in deals if r["agent"] == "A") / 2) - 1.0) < 1e-9
assert sa - sb > 0.15
print(f"note: 成交率同为 100%，剩余捕获差 {sa - sb:.0%}——成交率无区分度")
print("[✓] 超越成交率的谈判质量诊断测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Supplier-Negotiation-Equilibrium-Guardrail](Skill-Supplier-Negotiation-Equilibrium-Guardrail.md)：均衡基准与理性护栏的兄弟卡。
- **前置/可组合**：[Skill-Bilateral-Trade-Strategy-Grading-Eval](Skill-Bilateral-Trade-Strategy-Grading-Eval.md)：策略分型证据的来源。
- **延伸技能**：采购席谈判诊断层，服务选型与复盘两场景。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若诊断驱动选型使平均剩余捕获提升 5 个百分点，按年采购额折算远超评估成本；更大价值是让谈判复盘从感觉变成可比较的质量曲线。
- **实施难度**：⭐⭐⭐☆☆；主要成本在谈判记录结构化与对手仿真标定。
- **优先级**：⭐⭐⭐⭐☆；采购额大且谈判频繁的类目优先。
