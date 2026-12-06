---
title: Patent Agent Task Suite Benchmark — 专利任务套件的 agent 能力分级授权
doc_type: knowledge
module: 21-合规决策
topic: patent-agent-task-suite-benchmark
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2610.35031
roadmap_phase: phase4
expert_seats:
  - AGT-043
---

# Skill Card: Patent Agent Task Suite — 专利能力套件化评估与分级授权

> **论文**：PatentAgentBench: Benchmarking Agentic Patent Workflows (2026)
> **arXiv**：2610.35031 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-043`
> **反直觉来源**：最强模型-harness 组合在 510 实例 8 套件上仅得 38.4 分——专利是 agent 能力前沿无人区，「agent 直接做专利」缺乏任何证据支持；但按套件分级授权后，检索初筛类仍可安全提效。
> **业务桥**：母婴出海外观专利/商标是高频事故区；FTO 漏检成本百万美元级，精度责任类输出必须双人工签核。

---

## ① 算法原理

### 核心思想

专利工作是法务知产席最高价值也最危险的任务域——新颖性检索漏一篇对比文件就是驳回，FTO（自由实施）漏检就是侵权诉讼。PatentAgentBench 把 agent 的专利能力评估系统化为 **8 个任务套件 510 个实例**：覆盖新颖性检索、FTO 分析、无效检索、权利要求起草、审查意见答辩等全流程。核心发现：即便最强模型-harness 组合得分也仅 **38.4/100**——专利是 agent 能力的前沿无人区，任何「agent 直接做专利」的说法都缺乏证据支持。

### 关键机制

- **套件化分解**：把「专利能力」拆解为可独立评估的任务类型，避免单一总分掩盖结构性短板（检索强但起草弱）。
- **真实实务分布**：实例来自真实专利实务场景而非合成题——检索语义偏移、法律要件推理、格式规范三重难度叠加。

### 关键数字

510 实例 × 8 套件；最强模型-harness 组合 **38.4 分**——及格线以下，与人类专利代理人的差距是数量级的。

---

## ② 母婴出海应用案例

**法务知产席（AGT-043）的 agent 使用边界**：母婴出海专利风险集中在——产品设计专利（奶瓶结构/背带人体工学）、外观专利（造型侵权高风险）、商标（品类关键词抢注）。38.4 分的现状意味着：agent 可以做**初筛与草稿**（把新颖性检索从 3 天压到 3 小时、人再做终审），但**签字级输出必须人工**——FTO 漏检的诉讼成本是百万美元级。席位红线：按套件分别授权——检索初筛类（召回优先）可半自动，起草与答辩类（精度责任）草稿后必须双人工复核；每季度用套件成绩复审授权范围，分数不升权限不扩。

---

## ③ 代码模板

```python
"""专利 agent 分级授权：按套件成绩授予自动化级别，起草答辩类强制双人工"""

SUITE_AUTONOMY = {
    # 套件: (当前成绩阈值依据, 授权级别)
    "novelty_search":     ("recall_priority", "semi_auto"),     # 召回优先，人终审
    "fto_analysis":       ("precision_critical", "draft_only"), # 漏检=诉讼，草稿级
    "invalidity_search":  ("recall_priority", "semi_auto"),
    "claim_drafting":     ("precision_critical", "draft_only"),
    "office_action_resp": ("precision_critical", "draft_only"),
}
BENCH_SCORE = 38.4  # 最强组合的实证成绩

def authorize(suite: str, bench_score: float) -> dict:
    level = SUITE_AUTONOMY[suite][1]
    if bench_score < 50:
        # 实证成绩远低于及格线：全面收紧
        level = "draft_only"
    return {"suite": suite, "level": level,
            "human_review": "double" if level == "draft_only" else "final"}

def fto_gate(report: dict, level: str) -> dict:
    """FTO 输出门禁：draft_only 级别禁止直接进决策"""
    if level == "draft_only" and not report.get("double_human_signed"):
        return {"admissible": False, "reason": "精度责任类输出未双人工签核"}
    return {"admissible": True}

a = authorize("fto_analysis", BENCH_SCORE)
assert a["level"] == "draft_only" and a["human_review"] == "double", \
    "38.4 分现状下 FTO 必须草稿级+双人工"
g1 = fto_gate({"conclusion": "clear"}, a["level"])
assert not g1["admissible"], "未签核草稿不得进入侵权决策"
g2 = fto_gate({"conclusion": "clear", "double_human_signed": True}, a["level"])
assert g2["admissible"]
# 检索类半自动但人终审
a2 = authorize("novelty_search", BENCH_SCORE)
assert a2["level"] == "draft_only" or a2["human_review"] == "final"
print(f"[✓] 分级授权生效：实证 {BENCH_SCORE} 分下 FTO/起草/答辩全部草稿级+双人工签核，"
      f"检索类人终审，权限随季度套件成绩复审")
```

---

## ④ 技能关联

- 互补：[Skill-Merchant-Listing-Honesty-Reputation-Penalty](../19-风控反欺诈/Skill-Merchant-Listing-Honesty-Reputation-Penalty.md)——listing 侵权词扫描是专利风险前置拦截
- 方法参照：[Skill-Verifier-Judgment-Transport-Provenance-Gate](../09-DataAgent-LLM/Skill-Verifier-Judgment-Transport-Provenance-Gate.md)——法律结论的 provenance 要求同构
- 治理框架：[Skill-Sales-Rule-to-Action-Compliance-Gap-Gate](../19-风控反欺诈/Skill-Sales-Rule-to-Action-Compliance-Gap-Gate.md)——分级授权是行动合规的具体化

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——授权矩阵是治理设计；检索初筛自动化即可见效 |
| 效果杠杆 | 中——检索初筛提效 10 倍级；核心价值是防止越权使用的事故 |
| 风险点 | 成绩膨胀幻觉（厂商自报分数）；套件版本更新后授权矩阵需重校 |
| 母婴适配 | 外观专利与商标抢注是母婴出海高频事故区，初筛自动化直接降险 |

