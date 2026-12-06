---
title: VOC Context Graph Analysis — 客户上下文图谱的反馈分析架构
doc_type: knowledge
module: 07-NLP-VOC
topic: voc-context-graph-analysis
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2610.09375
roadmap_phase: phase4
expert_seats:
  - AGT-038
  - AGT-006
---

# Skill Card: VOC Context Graph — 客户上下文图谱分析

> **论文**：From Retrieval to Customer Context: Evaluating Frontier-Model Systems for Voice-of-Customer Analysis (2026)
> **arXiv**：2610.09375 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-038`, `AGT-006`
> **反直觉来源**：答案质量差距的根源不是模型而是数据的组织方式——同一批反馈、同一批问题，图谱架构 0.961 碾压 Deep Research 0.710 与 Agentic RAG 0.651，最大差距恰在分析深度。
> **业务桥**：母婴售后数据散落四系统，图谱穿因是召回预警基础；无源断言不入图+洞察闭环追踪。

---

## ① 算法原理

### 核心思想

组织用前沿模型分析客户反馈，但答案质量同样取决于反馈的**组织与可及方式**。论文定义**客户上下文图谱**：客户对象（反馈/对话/用户/账户）、运营对象（工单/客服/商机/竞品）、分析行动对象（概念/证据/洞察/工作项/结果）以类型化关系连接的统一模型——agent 能调查的不只是客户说了什么，还有为什么说、谁受影响、后续什么行动、谁负责、解决了没有。对照实验用 Cursor 公开反馈 **9432 条**记录与 30 个真实问题，在同一数据上比较 Agentic RAG、Deep Research Agent、图谱支撑 agent 三种架构。

### 关键机制

- **三维联合评分**：答案质量（覆盖与组织）+分析深度（具体性与分解）+证据质量（引用支撑与可追溯），对齐 rubric 下等权。
- **图谱架构压倒性优势**：分析深度差距最大（0.967 vs 0.642）——具体化、层级化、量化主题+可追溯证据是结构化上下文的本质优势。

### 关键数字

图谱支撑 agent 总分 **0.961**，vs Deep Research **0.710**、Agentic RAG **0.651**；30 个配对问题中领先 27 个（符号检验 p<10^-5）。

---

## ② 母婴出海应用案例

**体验洞察与质量反馈席（AGT-038 回声）的架构选型**：母婴售后数据的现状是「反馈在评论系统、工单在客服系统、退换在履约系统、改进在产品 wiki」——问「磨牙棒差评激增是新批次问题还是季节因素」需要人工穿四个系统，等答案出来热点已过。上下文图谱落地：评论/工单/退换/批次/改进项类型化连接，agent 沿关系链追因。席位红线：**图谱的边必须带证据原文指针，无源断言不入图**——「该投诉与批次 B-2311 相关」这类推断边要标注置信度与推导链，否则图谱把猜测传染成事实；洞察到改进项的转化必须登记 owner 与解决状态，未闭环的洞察季度复审——分析深度 0.967 的价值只有在行动闭环后才兑现。

---

## ③ 代码模板

```python
"""VOC 上下文图谱：类型化关系、证据指针强制、洞察闭环追踪"""

class FeedbackGraph:
    def __init__(self):
        self.edges = []
    def link(self, src: str, dst: str, rel: str, evidence_ptr: str | None,
             confidence: float = 1.0, inferred: bool = False) -> dict:
        """入图强制证据指针；推断边标注置信度与推导链"""
        if evidence_ptr is None:
            return {"added": False, "reason": "无源断言不入图"}
        edge = {"src": src, "dst": dst, "rel": rel, "evidence": evidence_ptr,
                "confidence": confidence, "inferred": inferred}
        self.edges.append(edge)
        return {"added": True, "edge": edge}

def insight_closure_track(insights: list) -> dict:
    """洞察-行动闭环：无 owner/未解决季度复审"""
    open_items = [i for i in insights if not i.get("owner") or not i.get("resolved")]
    return {"open": len(open_items), "review_required": len(open_items) > 0}

g = FeedbackGraph()
r1 = g.link("review-8842", "batch-B2311", "mentions-defect",
            evidence_ptr="reviews-db/8842")
assert r1["added"]
# 推断边：低置信度但必须带证据
r2 = g.link("complaint-102", "batch-B2311", "possibly-related",
            evidence_ptr="ticket/102#para3", confidence=0.55, inferred=True)
assert r2["added"] and r2["edge"]["inferred"]
# 无源断言拦截
r3 = g.link("insight-x", "supplier-y", "caused-by", evidence_ptr=None)
assert not r3["added"], "无证据边必须拦截"

insights = [
    {"id": "I-1", "owner": "product-lead", "resolved": True},
    {"id": "I-2", "owner": None, "resolved": False},
]
c = insight_closure_track(insights)
assert c["open"] == 1 and c["review_required"]
print(f"[✓] VOC 图谱门禁：证据指针强制（无源拦截）、推断边置信度标注、"
      f"洞察闭环 {c['open']} 项待复审——分析深度须在行动中兑现")
```

---

## ④ 技能关联

- VOC 链配对：[Skill-LadderTeam-JTBD-Demand-Elicitation](Skill-LadderTeam-JTBD-Demand-Elicitation.md)——深访产出需求证据入图谱
- 互补：[Skill-MAA-Review-to-Action-Decision](../14-用户分析/Skill-MAA-Review-to-Action-Decision.md)——行动建议生成消费图谱证据
- 售后联动：[Skill-Complaint-Handling-Information-Asymmetry-Harness](Skill-Complaint-Handling-Information-Asymmetry-Harness.md)——客诉过程数据是图谱核心节点

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中-高——图谱 schema 设计与多系统对接是主要成本 |
| 效果杠杆 | 高——0.961 vs 0.651 的架构级差距，跨系统穿因从小时级到分钟级 |
| 风险点 | 图谱腐化（证据指针红线已编码）；建设期投入前置 |
| 母婴适配 | 安全敏感品类的追溯刚需，批次-反馈联动是召回预警基础 |

