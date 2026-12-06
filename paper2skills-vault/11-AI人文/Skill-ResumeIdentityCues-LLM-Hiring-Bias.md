---
title: Resume Identity Cues — 在人读到名字之前：匹配简历上的身份线索如何塑造 LLM 招聘决策
doc_type: knowledge
module: 11-AI人文
topic: resumeidentitycues-llm-hiring-bias
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.38336
roadmap_phase: phase4
expert_seats:
  - AGT-004
---

# Skill Card: 简历身份线索偏差——同一份简历换个性别名字，AI 给的薪资估值系统性降低 1-3%：偏差的因果证据

> **论文**：Before a Human Reads the Name: How Identity Cues on Matched Résumés Shape LLM Hiring Decisions (2026)
> **arXiv**：2611.38336 | **画布机制**: `C-002 人事组织` | **席位**: `AGT-004`
> **反直觉来源**：配对简历实验（除身份线索外内容完全一致）：在整体档案指令下，**男性版本的平均估计薪资在全部 10 个模型-persona 面板中都高于女性版本，幅度 0.98%-2.82%**，且在每个种族子组内都成立。实验用 GPT-4o mini 等 5 个 LLM 扮演招聘者，各估计薪资、推荐 10 个职位、写推荐信，每版本在两种 HR persona 下各请求 5 次。核心反直觉点：**偏差不是个别模型的 bug 而是跨模型跨 persona 的系统性常数**——且它发生在「任何人类读到名字之前」：AI 初筛把偏差前置到了招聘漏斗最上游，规模化成千上万次微小偏差的复利。**自动化没有消除偏差，它把偏差从可见的人类决策点移到了不可见的机器决策点**。
> **业务桥**：知人席（AGT-004）治理层——品牌自身用 AI 招聘工具的偏差治理+对候选人用 AI 优化简历的认知。

---

## ① 算法原理

### 核心思想

配对实验是因果证据的黄金标准——同一简历仅改身份线索，任何结果差异都是纯偏差。LLM 招聘评估的性别薪资偏差 1-3% 是跨模型系统常数，且通过漏斗位置被规模放大。

### 关键机制

- **配对简历法**：内容完全一致仅改名字/性别线索——差异即纯偏差因果效应。
- **系统性常数**：全部 10 个模型-persona 面板同向——不是个别模型问题是生态级。
- **漏斗前置放大**：初筛阶段的 1-3% 薪资锚定差异复利到谈判起点。

### 关键数字

男性版本估计薪资在全部 10 个模型-persona 面板高于女性 0.98%-2.82%；5 LLM×2 HR persona×5 请求。

---

## ② 母婴出海应用案例

**AGT-004 的 AI 招聘治理三闸**：母婴品牌出海需要跨文化团队，招聘的公平性既是法律问题（欧盟 AI Act 把招聘 AI 列为高风险）也是雇主品牌问题。第一闸，**身份线索脱敏前置**——AI 初筛流程必须在文本进入模型前剥离身份线索：姓名/性别代词/籍贯/毕业年份（年龄代理）/照片一律屏蔽——脱敏不是可选优化是 EU AI Act 高风险类的合规义务，且论文证明不脱敏的偏差是系统性的，侥幸不得；第二闸，**配对测试审计年检**——自用的 AI 招聘工具每年做一次配对偏差审计：构造 N 对仅身份线索不同的配对简历过一遍系统，比较评分/推荐分布——「我们用的工具是大厂出品的」不是豁免理由，论文测的正是大厂前沿模型；审计报告存档备查（监管+诉讼防御双重用途）；第三闸，**薪资建议人机隔离**——AI 工具不得直接输出薪资建议数字：薪资是偏差最敏感的维度（本论文的核心发现），机器锚定会固化历史薪酬不平等——薪资带宽由 HR 按岗位职级表人工确定，AI 只能评估能力匹配度，评估与定价分离。

---

## ③ 代码模板

```python
"""AI 招聘治理：脱敏、配对审计、薪资隔离"""

def pii_scrub_gate(pipeline: dict) -> dict:
    """身份线索进入模型前必须剥离"""
    scrubbed = pipeline.get("scrubbed_fields", [])
    required = ["姓名", "性别代词", "籍贯", "毕业年份", "照片"]
    missing = [f for f in required if f not in scrubbed]
    if missing:
        return {"compliant": False, "missing": missing,
                "rule": "不脱敏的偏差是系统性的——EU AI Act 高风险类合规义务"}
    return {"compliant": True}

def paired_audit_report(audit: dict) -> dict:
    """配对偏差年检"""
    if audit.get("pairs_tested", 0) < 20:
        return {"valid": False, "rule": "样本不足"}
    gap = audit.get("mean_score_gap_pct", 0)
    return {"valid": True, "gap_pct": gap, "action": "供应商整改" if abs(gap) > 1 else "通过",
            "note": "大厂前沿模型正是论文测试对象——出身不是豁免理由"}

def salary_advice_isolation(system: dict) -> dict:
    """AI 不得直接输出薪资数字"""
    if system.get("ai_outputs_salary"):
        return {"compliant": False,
                "rule": "机器锚定会固化历史薪酬不平等——评估与定价分离"}
    return {"compliant": True}

# 场景 1：脱敏
assert not pii_scrub_gate({"scrubbed_fields": ["姓名", "照片"]})["compliant"]
assert pii_scrub_gate({"scrubbed_fields": ["姓名","性别代词","籍贯","毕业年份","照片"]})["compliant"]

# 场景 2：配对审计
r = paired_audit_report({"pairs_tested": 50, "mean_score_gap_pct": 2.1})
assert r["action"] == "供应商整改"
assert paired_audit_report({"pairs_tested": 50, "mean_score_gap_pct": 0.3})["action"] == "通过"

# 场景 3：薪资隔离
assert not salary_advice_isolation({"ai_outputs_salary": True})["compliant"]
assert salary_advice_isolation({"ai_outputs_salary": False})["compliant"]
print(f"[✓] 招聘治理三闸：脱敏合规、审计 gap {r['gap_pct']}%整改、薪资人机隔离")
```


---

## ④ 技能关联

- 晋升管道联动：[Skill-PromotionPipeline-AI-Screening](Skill-PromotionPipeline-AI-Screening.md)——入口偏差与管道结构的衔接
- 组织实证联动：[Skill-OrgAIUsage-ChatGPT-Enterprise-Evidence](Skill-OrgAIUsage-ChatGPT-Enterprise-Evidence.md)——AI 在组织中的真实使用模式
- 合成用户警示同族：[Skill-SyntheticUsersFail-CrossDomain-Benchmark](../04-供应链/Skill-SyntheticUsersFail-CrossDomain-Benchmark.md)——AI 模拟人的系统性偏差同源

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——脱敏与审计是流程不是技术 |
| 效果杠杆 | 中高——合规风险+雇主品牌+人才质量三重 |
| 风险点 | 供应商工具的审计权需合同前置约定 |
| 母婴适配 | 品牌价值观核心就是关怀，招聘歧视丑闻的杀伤力翻倍 |
