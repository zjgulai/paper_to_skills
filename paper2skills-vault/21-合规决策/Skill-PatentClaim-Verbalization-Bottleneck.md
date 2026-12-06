---
title: Patent Claim Verbalization — 推理伤害法律起草：专利权利要求生成的 verbalization 瓶颈
doc_type: knowledge
module: 21-合规决策
topic: patentclaim-verbalization-bottleneck
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2607.10480
roadmap_phase: phase4
expert_seats:
  - AGT-043
---

# Skill Card: 权利要求 verbalization 瓶颈——当推理伤害法律起草：想清楚≠说得出，且说得越多错得越多

> **论文**：When Reasoning Hurts Legal Drafting: The Verbalization Bottleneck in Patent Claim Generation (2026)
> **arXiv**：2607.10480 | **画布机制**: `C-050 法务知识产权` | **席位**: `AGT-043`
> **反直觉来源**：专利权利要求必须用层级化、逻辑严密、法律精确的语言表述发明核心新颖性，且上下文长度平均超过 **1,000 token**。论文揭示一个反直觉现象——**推理伤害法律起草（when reasoning hurts legal drafting）**：在 CoT/推理链范式横扫各领域的当下，专利权利要求生成上显式推理反而降低质量。瓶颈在 **verbalization**——模型能「想清楚」发明的技术逻辑，但把思考转化为法律精确语言的这个转换环节是瓶颈，显式推理链的松散语言污染了最终起草的精确性。核心洞察：**在法律精确文体任务上，「思考过程」与「最终文体」必须隔离**——这推广到一切高精确文体生成（合同/合规文件/监管申报）。
> **业务桥**：律衡席（AGT-043）起草层——与在先技术检索（攻防之防）构成专利工作双面。

---

## ① 算法原理

### 核心思想

权利要求写作的难点不在理解技术而在语言转换——技术逻辑到法律语言的 verbalization 是瓶颈；显式推理链的中间语言会污染最终文体的精确性。

### 关键机制

- **层级严密性**：权利要求书是层级引用结构（独立项+从属项），逻辑错误级联放大。
- **长上下文**：均值超 1,000 token——一致性维护困难。
- **推理-起草隔离**：思考可以用任何方式，但起草必须直接产出精确文体，中间推理语言不得渗入。

### 关键数字

专利权利要求长上下文均值超 1,000 token（Suzgun et al., 2024）。

---

## ② 母婴出海应用案例

**AGT-043 的法律文书生成三闸**：母婴出海法律文书场景——专利/商标申请、供应商合同、平台申诉函、合规声明（CPC/CE 技术文件）。第一闸，**推理-起草两阶段隔离**——用 AI 起草法律文书的工作流必须分段：第一阶段自由分析与讨论（可用推理链充分展开），第二阶段起草时**只给结论与要素清单、不带推理过程**——把推理笔记喂进起草 prompt 会让口语化的中间语言渗入正式文本，「根据上述分析我们可以看到」这类推理腔在法律文件里是业余的签名；第二闸，**层级一致性自动校验**——合同与权利要求的交叉引用（第 X 条引用第 Y 条/从属项引用独立项）必须自动化校验：引用目标存在、定义术语使用一致、修改后的连带更新——长文档的人工一致性维护是不可靠的，千 token 级文档的引用错位是 AI 起草的高发缺陷；第三闸，**人签即人责专业背书**——AI 起草的法律文书必须由持证专业人士审核签发，且审核时间预算不能压缩到「走形式」——权利要求一个术语选择错误可能让专利保护范围缩水一个数量级，专业审核的价值密度在关键少数术语上，审核者必须知道该盯哪里：定义条款、范围限定词（comprising vs consisting of）、数值范围的端点。

---

## ③ 代码模板

```python
"""法律文书：推理起草隔离、层级校验、专业背书"""

def drafting_workflow(stage: str, prompt_contents: list) -> dict:
    """第二阶段起草不得含推理过程"""
    if stage == "起草" and any("推理" in c or "分析过程" in c for c in prompt_contents):
        return {"valid": False,
                "rule": "推理腔在法律文件里是业余的签名——起草只给结论与要素清单"}
    return {"valid": True}

def cross_reference_check(doc: dict) -> dict:
    """交叉引用一致性"""
    refs = doc.get("references", [])
    defined = set(doc.get("sections", []))
    dangling = [r for r in refs if r["target"] not in defined]
    if dangling:
        return {"consistent": False, "dangling": dangling,
                "rule": "千 token 级文档的引用错位是 AI 起草高发缺陷——必须自动校验"}
    return {"consistent": True}

def professional_signoff(doc: dict) -> dict:
    """持证审核+关键少数聚焦"""
    if not doc.get("licensed_reviewer"):
        return {"approved": False, "rule": "人签即人责"}
    focus = ["定义条款", "范围限定词", "数值端点"]
    reviewed_focus = doc.get("focus_reviewed", [])
    missing = [f for f in focus if f not in reviewed_focus]
    if missing:
        return {"approved": False,
                "rule": "一个术语选择错误可能让保护范围缩水一个数量级——审核盯关键少数"}
    return {"approved": True}

# 场景 1：推理隔离
assert not drafting_workflow("起草", ["要素清单", "推理分析过程"])["valid"]
assert drafting_workflow("起草", ["要素清单", "结论"])["valid"]

# 场景 2：引用校验
doc = {"sections": ["1", "2", "3"], "references": [{"target": "2"}, {"target": "9"}]}
assert not cross_reference_check(doc)["consistent"]
assert cross_reference_check({"sections": ["1","2"], "references": [{"target": "2"}]})["consistent"]

# 场景 3：专业背书
assert not professional_signoff({"licensed_reviewer": True, "focus_reviewed": ["定义条款"]})["approved"]
assert professional_signoff({"licensed_reviewer": True, "focus_reviewed": ["定义条款","范围限定词","数值端点"]})["approved"]
print(f"[✓] 法律文书三闸：推理起草隔离、引用自动校验、关键少数审核")
```


---

## ④ 技能关联

- 检索联动：[Skill-PriorArtSearch-LLM-Benchmark-Eval](Skill-PriorArtSearch-LLM-Benchmark-Eval.md)——检索攻防与起草质量一体两面
- 跨语撰写联动：[Skill-CrossLingualPatent-PCT-Drafting-Dataset](Skill-CrossLingualPatent-PCT-Drafting-Dataset.md)——多法域起草的数据基础
- 规格悖论同族：[Skill-SpecificationParadox-Requirements-AIAge](../09-DataAgent-LLM/Skill-SpecificationParadox-Requirements-AIAge.md)——精确规格的价值在法律文体上放大

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——工作流纪律与校验脚本 |
| 效果杠杆 | 高——权利要求质量直接决定专利资产价值 |
| 风险点 | 专业审核不可省，AI 是放大器非替代 |
| 母婴适配 | 产品结构专利+合规文件密集行业 |
