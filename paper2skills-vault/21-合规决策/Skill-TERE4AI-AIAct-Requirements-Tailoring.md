---
title: TERE4AI — 从系统文档裁剪 EU AI Act 要求：知识图谱化法规让合规从律师意见变成工程输入
doc_type: knowledge
module: 21-合规决策
topic: tere4ai-aiact-requirements-tailoring
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.41104
roadmap_phase: phase4
expert_seats:
  - AGT-044
---

# Skill Card: TERE4AI——法规要求裁剪工程化：AI Act 知识图谱把「这部法规跟我有什么关系」变成可计算问题

> **论文**：Tailoring EU AI Act Requirements from a System's Documentation: Evaluating TERE4AI on Two Open Source Systems (2026)
> **arXiv**：2611.41104 | **画布机制**: `C-048 产品合规` | **席位**: `AGT-044`
> **反直觉来源**：TERE4AI 是开源工具，**把 EU AI Act 保存为知识图谱**，从系统文档出发裁剪出该系统适用的法规要求。评估：两个开源系统、**五位 AI 伦理专家评审 37 条裁剪后要求**——裁判模型在正确性与完整性上与专家多数意见**全部 37 条一致**（清晰度与具体性略低）。核心洞察：法规合规的瓶颈不是律师不够而是**法规知识没有机器可计算化**——「我的产品适用哪些条款」依赖昂贵的人工解读且不可复用。知识图谱化的法规+系统文档=自动裁剪合规义务清单——合规从项目后期的律师审查变成设计阶段的工程输入。
> **业务桥**：安界席（AGT-044）工具层——母婴出海欧盟市场（AI 玩具/智能喂养设备/App）AI Act 合规的规模化路径。

---

## ① 算法原理

### 核心思想

法规文本是为人读写的，合规工程需要机器可计算的义务模型：法规知识图谱化（条款-义务-适用条件）×系统文档结构化=自动裁剪适用要求清单。

### 关键机制

- **法规知识图谱**：AI Act 条款解构为义务节点+适用条件边。
- **系统文档驱动裁剪**：产品文档中的能力描述匹配适用条件，自动圈定义务范围。
- **专家验证闭环**：裁剪结果的正确性/完整性/清晰度/具体性可评审——37 条全一致是质量证据。

### 关键数字

5 位 AI 伦理专家、37 条裁剪要求、裁判模型正确性与完整性 37/37 与专家多数一致。

---

## ② 母婴出海应用案例

**AGT-044 的合规裁剪三闸**：母婴出海欧盟的 AI 相关产品（智能吸奶器 App 的喂养建议/AI 睡眠监测/育儿问答助手）落在 AI Act 辐射范围。第一闸，**产品-法规适用性建档**——每个含 AI 组件的产品必须建立「适用义务清单」档案：产品能力描述→匹配的法规条款→义务级别（禁止/高风险/有限风险/最小风险）——建档动作前置到产品设计阶段而非上市前，高风险分类会改变架构设计（数据治理/人类监督/日志）；第二闸，**义务-设计映射表**——每条适用义务必须映射到具体设计响应：数据治理义务→数据管道文档、人类监督义务→越权干预界面、透明度义务→用户告知文案——没有映射到设计响应的义务等于没有合规，只是知道；第三闸，**法规变更监控重裁剪**——AI Act 实施细则与成员国落地法规持续演化：产品档案必须在法规更新时重新裁剪——一次性合规咨询的有效期比想象短得多，法规知识图谱的价值恰在重裁剪成本趋零。

---

## ③ 代码模板

```python
"""合规裁剪：适用建档、义务映射、变更重裁剪"""

RISK_TIERS = ["禁止", "高风险", "有限风险", "最小风险"]

def applicability_dossier(product: dict) -> dict:
    """适用义务清单建档"""
    if not product.get("ai_components"):
        return {"dossier": "无 AI 组件", "required": False}
    obligations = product.get("matched_obligations", [])
    if not obligations:
        return {"required": True, "complete": False,
                "rule": "建档前置到设计阶段——高风险分类会改变架构设计（数据治理/人类监督/日志）"}
    return {"required": True, "complete": True, "count": len(obligations)}

def obligation_mapping(obligation: dict) -> dict:
    """义务必须映射设计响应"""
    if not obligation.get("design_response"):
        return {"compliant": False,
                "rule": "没有映射到设计响应的义务等于没有合规——只是知道"}
    return {"compliant": True, "response": obligation["design_response"]}

def re_tailoring_trigger(event: dict) -> dict:
    """法规变更强制重裁剪"""
    if event.get("type") in ["实施细则更新", "成员国落地", "指南发布"]:
        return {"action": "重新裁剪全部产品档案",
                "rule": "一次性合规咨询的有效期比想象短——图谱的价值在重裁剪成本趋零"}
    return {"action": "持续监控"}

# 场景 1：适用建档
d = applicability_dossier({"ai_components": ["喂养建议"], "matched_obligations": ["透明度", "人类监督"]})
assert d["complete"] and d["count"] == 2
assert not applicability_dossier({"ai_components": ["推荐"]})["complete"]

# 场景 2：义务映射
assert obligation_mapping({"design_response": "越权干预界面"})["compliant"]
assert not obligation_mapping({"title": "人类监督"})["compliant"]

# 场景 3：重裁剪
r = re_tailoring_trigger({"type": "实施细则更新"})
assert "重新裁剪" in r["action"]
print(f"[✓] 合规三闸：建档 {d['count']} 条义务、设计映射、变更重裁剪")
```


---

## ④ 技能关联

- GDPR 一致联动：[Skill-CTrace-Runtime-GDPR-Conformance](Skill-CTrace-Runtime-GDPR-Conformance.md)——运行时一致性是执行层、义务裁剪是设计层
- EU 合规架构联动：[Skill-EULaw-Agent-Compliance-Architecture](Skill-EULaw-Agent-Compliance-Architecture.md)——agent 合规架构的法规知识层
- 文档翻译联动：[Skill-StructurePreserving-DocTranslation-Pipeline](../07-NLP-VOC/Skill-StructurePreserving-DocTranslation-Pipeline.md)——合规文档多语化是市场准入配套

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中高——法规图谱是重资产但开源工具可用 |
| 效果杠杆 | 高——欧盟合规是市场准入前置，违规成本是营收百分比级 |
| 风险点 | 裁剪结果仍需法律专家终审，工具是增效不是替代 |
| 母婴适配 | 儿童相关产品在高风险分类边缘，裁剪精度双倍重要 |
