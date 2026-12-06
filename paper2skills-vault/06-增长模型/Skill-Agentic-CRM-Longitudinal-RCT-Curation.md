---
title: Agentic CRM Longitudinal RCT Curation — 策展到自治的两期人机共生路径
doc_type: knowledge
module: 06-增长模型
topic: agentic-crm-longitudinal-rct
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2604.08621
roadmap_phase: phase4
expert_seats:
  - AGT-034
---

# Skill Card: Agentic CRM Longitudinal RCT — 11 个月纵向实证的人机共生模型

> **论文**：Agentic Personalized Marketing at Scale: An 11-Month Longitudinal RCT (2026)
> **arXiv**：2604.08621 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-034`
> **反直觉来源**：直接跳到自治的 agentic 营销不具备正提升的基础——11 个月 RCT 显示只有经历过主动策展期的系统才能在自治期维持提升；短期指标里促销轰炸伪装成个性化，6 个月后退订率才反噬。
> **业务桥**：母婴 CRM 的妈妈生命周期时序高度依赖专业策展；策展期不得压缩，纵向评估须跨两个育儿阶段窗口。

---

## ① 算法原理

### 核心思想

agentic AI 营销的真实效果证据几乎空白——多数评估是短期仿真或离线指标。这篇论文报告了罕见的 **11 个月纵向随机对照试验**：在真实 CRM 个性化营销场景中，对比 agent 主动策展期（human-in-the-loop 共同策展）与后续自治期的表现。核心发现是**人机共生模型**：主动策展期建立的能力与信任资产，使后续自治期仍能维持正提升——但前提是策展期真的发生，直接跳到自治的系统不具备这个基础。

### 关键机制

- **纵向设计**：11 个月跨度覆盖季节、促销、市场漂移，排除了「新奇效应」与短期噪声——短期 RCT 测不出 agent 系统的真实价值。
- **两期结构**：策展期人类专家与 agent 共同决策，agent 学习专家的策展判断；自治期 agent 独立运行。正提升的维持证明能力转移真实发生，而非单纯自动化。

### 对评估方法论的贡献

agentic 营销系统的效果声明必须回答「多久」与「谁在场」——没有纵向证据的提升数字不可信；人机共生不是过渡形态而是架构选择。

---

## ② 母婴出海应用案例

**CRM 复购席（AGT-034）的 agent 引入路径**：母婴 CRM 的核心资产是「妈妈生命周期时序」——孕期→新生儿→6 月龄辅食→1 岁学步，每个窗口的复购触发点高度依赖专业知识。落地路径按论文两期设计：前 3 个月策展期，CRM 专家与 agent 每周共审推送名单与内容（agent 学习「为什么这个阶段推吸管杯而不是学饮杯」），之后进入自治期但保留月度抽检。席位红线：**策展期不得压缩**——直接自治的 agent 会把促销轰炸当个性化，短期内打开率上升但 6 个月后退订率反噬，而短期指标根本看不出；纵向评估至少跨两个完整育儿阶段窗口（约 6 个月）才可下结论。

---

## ③ 代码模板

```python
"""两期人机共生引入路径：策展期门禁→自治期授权→纵向效果判定"""

def phase_gate(curation_weeks: int, co_review_coverage: float) -> dict:
    """策展期结业门禁：时长与共同策展覆盖率双达标才准进入自治"""
    if curation_weeks < 12:
        return {"pass": False, "reason": "策展期不足 12 周，能力转移未完成"}
    if co_review_coverage < 0.8:
        return {"pass": False, "reason": "共审覆盖率不足，agent 未充分学习策展判断"}
    return {"pass": True}

def longitudinal_verdict(uplift_by_month: list) -> dict:
    """纵向效果判定：新奇效应衰减后仍为正才算真实提升"""
    if len(uplift_by_month) < 6:
        return {"conclusive": False, "reason": "不足两个育儿阶段窗口，禁止下结论"}
    early = sum(uplift_by_month[:2]) / 2          # 新奇期
    late = sum(uplift_by_month[-3:]) / 3          # 稳态期
    return {"conclusive": True, "early": round(early, 3), "late": round(late, 3),
            "real_lift": late > 0, "novelty_decay": round(early - late, 3)}

# 场景 A：压缩策展期直接自治——被拒
g_a = phase_gate(6, 0.9)
assert not g_a["pass"], "策展期压缩必须拦截"
# 场景 B：完整策展期
g_b = phase_gate(14, 0.92)
assert g_b["pass"]

# 纵向判定：短期虚高、稳态仍正（人机共生有效）vs 稳态归零（新奇效应）
uplift_real = [0.12, 0.09, 0.06, 0.05, 0.04, 0.04, 0.05]
v = longitudinal_verdict(uplift_real)
assert v["conclusive"] and v["real_lift"] and v["novelty_decay"] > 0.03, \
    "典型模式：新奇效应衰减但稳态为正——策展期能力转移真实"
uplift_fake = [0.11, 0.08, 0.02, 0.0, -0.01, -0.02, -0.01]
v2 = longitudinal_verdict(uplift_fake)
assert not v2["real_lift"], "稳态归零/转负必须判为无效，不受早期数字误导"
print(f"[✓] 策展期门禁生效；纵向判定：稳态提升 {v['late']}（真实）"
      f"vs {v2['late']}（伪提升被识破），评估窗口须≥6个月")
```

---

## ④ 技能关联

- 互补：[Skill-Complaint-Handling-Information-Asymmetry-Harness](../07-NLP-VOC/Skill-Complaint-Handling-Information-Asymmetry-Harness.md)——CRM 与售后共享「长期信任 vs 短期指标」评估哲学
- 方法参照：[Skill-Session-Control-Shopping-Agent-State-Track](../06-增长模型/Skill-Session-Control-Shopping-Agent-State-Track.md)——触点控制的状态跟踪
- 下游：[Skill-Organic-Content-Causal-Attribution](../15-营销投放分析/Skill-Organic-Content-Causal-Attribution.md)——自治期内容效果的因果归因

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——是引入路径与评估设计而非技术系统 |
| 效果杠杆 | 中-高——防止错误引入路径导致的复购资产损耗，价值在于不犯错 |
| 风险点 | 策展期机会成本；管理层对「6 个月才能下结论」的耐心 |
| 母婴适配 | 育儿阶段窗口天然构成纵向评估的时间结构，适配度极高 |

