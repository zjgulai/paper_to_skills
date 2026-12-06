---
title: Bilateral Trade Strategy Grading Eval — 双边交易策略分型评估
doc_type: knowledge
module: 04-供应链
topic: bilateral-trade-strategy-grading-eval
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2604.16472
roadmap_phase: phase4
expert_seats:
  - AGT-014
---

# Skill Card: Bilateral Trade Strategy Grading Eval — 双边交易策略分型评估

> **论文**：Training Language Models for Bilateral Trade with Private Information (2026)
> **arXiv**：2604.16472 | **桥梁**: 04-供应链 ↔ 12-ML基础 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-014`
> **反直觉来源**：论文的反直觉发现：谈判最差的策略不是强硬而是「快速让步」——accommodating 型买家因为破坏了价格歧视结构，剩余捕获与成交率双低；最高剩余与最高成交率反而同时属于激进锚定+校准让步+时间耐心的组合。「好说话」在双边谈判里是双输策略，不是合作美德。
> **业务桥**：母婴跨境采购谈判中，「爽快答应」的采购 Agent 表面上供应商关系融洽，实际上放弃了按量分档的价格歧视空间，还让供应商学会了报高价。采购席需要能识别自己 Agent 的策略人格，而不是只看单次成交价。

---

## ① 算法原理

### 核心思想

把双边谈判策略变成可测量对象：在事件驱动仿真器中，LLM 通过工具调用谈判（约束性报价与自然语言消息分离，便于自动评估），私有信息下的双边交易要求个体理性、策略性剩余最大化与合作实现交易收益三者和解。论文在 5 个模型 15,000 场循环赛中识别出有效策略结构：序列报价实现价格歧视，激进锚定+校准让步+时间耐心对应最高剩余份额与最高成交率，强模型按商品价值比例缩放行为从而跨价格档一致。训练侧用 SFT+GRPO 训练 Qwen3 8B/14B，行为克隆灌输的是比例策略而非记忆价格点，可泛化到未见对手。

### 数学直觉

策略分型用三个可观测量：`anchor_ratio = first_offer / value`、`concession_curve = Δprice/round`、`patience = rounds_before_accept`。价格歧视能力是跨价值档的行为缩放一致性：`corr(offer, value)` 高的模型在宽 ZOPA 与窄 ZOPA 下都稳定，弱模型只能靠宽 ZOPA 掩盖策略缺陷。

### 关键假设与迁移

- 工具调用约束报价与自然语言分离是自动评估的前提，纯文本谈判无法判定承诺效力。
- 对手固定时训练会过拟合对手策略，评估必须跨对手类型。
- 比例缩放行为是策略能力的指纹，单点成交价不是。

## ② 母婴出海应用案例

### 场景1：采购 Agent 策略人格审计

- **业务问题**：两个采购 Agent 年化成交率相当，但审计发现一个是激进锚定型、一个是快速让步型，后者让供应商报价中枢逐年上移。
- **预期产出**：策略分型报告：锚定比率、让步曲线、耐心分布、跨价格档缩放一致性，按类型给出使用边界。
- **三轨验证**：成本是谈判日志结构化；合规上避免长期让利渗漏；风险是样本不足导致误分型。
### 场景2：新供应商首轮报价策略校准

- **业务问题**：对新类目供应商首轮报价没锚点，采购 Agent 按老类目习惯出价，要么吓跑要么吃亏。
- **预期产出**：按商品价值与 ZOPA 宽度校准锚定比率，输出首轮报价区间与让步节奏预案。
- **三轨验证**：成本是类目价格情报；合规上无特殊风险；风险是供应商成本结构估计错误。

## ③ 代码模板

```python
offers = [
    {"agent": "X", "value": 1000, "first_offer": 620, "rounds": 4, "deal": True},
    {"agent": "X", "value": 200, "first_offer": 124, "rounds": 3, "deal": True},
    {"agent": "Y", "value": 1000, "first_offer": 900, "rounds": 1, "deal": True},
    {"agent": "Y", "value": 200, "first_offer": 180, "rounds": 1, "deal": True},
]

def profile(rows):
    out = {}
    for r in rows:
        d = out.setdefault(r["agent"], {"ratios": [], "rounds": []})
        d["ratios"].append(r["first_offer"] / r["value"])
        d["rounds"].append(r["rounds"])
    for a, d in out.items():
        spread = max(d["ratios"]) - min(d["ratios"])
        print(f"agent-{a}: anchor_ratio_mean={sum(d['ratios'])/len(d['ratios']):.2f} "
              f"ratio_spread={spread:.2f} avg_rounds={sum(d['rounds'])/len(d['rounds']):.1f}")
        d["spread"] = spread
    return out

p = profile(offers)
anchor_x = sum(p["X"]["ratios"]) / 2
anchor_y = sum(p["Y"]["ratios"]) / 2
assert anchor_x < anchor_y, "X 锚定更激进"
assert p["X"]["spread"] < 0.05, "X 按比例缩放跨档一致"
assert sum(p["Y"]["rounds"]) / 2 < 2, "Y 是快速让步型"
print("note: 快速让步型成交快但破坏价格歧视结构，跨档缩放一致性是策略能力指纹")
print("[✓] 双边交易策略分型评估测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Supplier-Negotiation-Equilibrium-Guardrail](Skill-Supplier-Negotiation-Equilibrium-Guardrail.md)：均衡基准与理性护栏。
- **前置/可组合**：[Skill-Negotiation-Diagnosis-Beyond-Deal-Rate](Skill-Negotiation-Diagnosis-Beyond-Deal-Rate.md)：诊断 taxonomy 的策略分型补充。
- **延伸技能**：采购席谈判纵深组的策略层。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：策略人格错误在年度采购额上的渗漏以百分点计，远超审计成本；更大价值是把谈判能力从个人经验变成可分型、可训练、可验收的组织资产。
- **实施难度**：⭐⭐⭐☆☆；主要成本在谈判日志结构化与分型基线标定。
- **优先级**：⭐⭐⭐⭐☆；采购额大的核心类目优先。
