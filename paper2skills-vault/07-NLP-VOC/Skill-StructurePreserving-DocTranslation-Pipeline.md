---
title: Structure-Preserving Translation — 结构保持文档翻译：多阶段 LLM 流水线保住的不只是格式
doc_type: knowledge
module: 07-NLP-VOC
topic: structurepreserving-doctranslation-pipeline
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2606.28796
roadmap_phase: phase4
expert_seats:
  - AGT-028
---

# Skill Card: 结构保持翻译——表格/编号/层级的语义承载：多阶段流水线把翻译从「翻文字」升级为「翻文档」

> **论文**：Structure-Preserving Document Translation via Multi-Stage LLM Pipeline: A Case Study in Marathi (2026)
> **arXiv**：2606.28796 | **画布机制**: `C-042 本地化适配` | **席位**: `AGT-028`
> **反直觉来源**：政府机构日常发布行政命令、政策通知、法规文件（区域语言如马拉地语），这类文档的语义不只在文字——**表格结构、条款编号、层级嵌套本身就是意义的一部分**。主流 LLM 翻译直接丢进去会得到「文字对了但文档死了」的产物：表格散架、编号错乱、条款引用断链。多阶段流水线（结构提取→分段翻译→结构重组）证明：翻译质量问题往往不是语言问题而是**文档工程问题**——把结构化文档当纯文本喂给 LLM 是管线设计错误而非模型能力不足。
> **业务桥**：译境席（AGT-028）工具链层——母婴出海的说明书/合规文件/标签文档翻译，结构错误是合规风险不是美观问题。

---

## ① 算法原理

### 核心思想

结构化文档翻译 = 结构提取（格式骨架分离）→ 分段翻译（语言转换）→ 结构重组（骨架还原）。单步翻译把结构与内容混在一起，模型顾此失彼。

### 关键机制

- **结构即语义**：条款编号/表格行列/层级嵌套承载引用关系与逻辑结构。
- **多阶段分离**：结构处理与语言处理解耦——各阶段做各自擅长的事。
- **重组验证**：翻译后必须校验结构完整性（编号连续/引用闭环/表格对齐）。

### 业务含义

母婴产品说明书（警告标识/用量表格/月龄分段）与合规文件（FDA/CE 申报）翻译中，结构错位可致监管拒收或安全风险——说明书「见表 2」在译文里表格错位就是合规事故。

---

## ② 母婴出海应用案例

**AGT-028 的文档翻译三闸**：母婴出海文档密度极高——产品说明书（多语言强制）/合规申报（FDA 510k/CE 技术文档）/标签（成分表/警告语）。第一闸，**结构-内容分离管线强制**——所有正式文档翻译必须走结构提取管线：表格/编号/交叉引用先登记再翻译再重组——直接丢进聊天框翻译的说明书不得付印，结构散架的译文比没有译文更糟；第二闸，**引用闭环机器校验**——译文必须过引用完整性自动校验：「见条款 4.2」的条款 4.2 存在且编号一致、表格数量与行列一致、警告符号位置合规——引用断链在监管文档里是硬伤缺陷；第三闸，**关键数字双语锚定**——用量/月龄/温度等安全关键数字在译文中必须双语对照抽检：翻译错误的剂量表是产品责任事故——数字保留规则（单位换算/舍入/格式）必须成文而非依赖译者自觉。

---

## ③ 代码模板

```python
"""文档翻译：结构分离、引用闭环校验、数字锚定"""

def pipeline_gate(translation_job: dict) -> dict:
    """结构提取管线强制"""
    if translation_job.get("method") == "raw_llm_dump" and translation_job.get("doc_type") in ["说明书", "合规申报", "标签"]:
        return {"approved": False,
                "rule": "直接丢进聊天框翻译的说明书不得付印——结构散架的译文比没有译文更糟"}
    return {"approved": True}

def reference_integrity(doc: dict) -> dict:
    """交叉引用闭环校验"""
    refs = doc.get("cross_references", [])
    targets = set(doc.get("available_targets", []))
    broken = [r for r in refs if r not in targets]
    return {"broken": broken, "valid": len(broken) == 0,
            "rule": "引用断链在监管文档里是硬伤缺陷"}

def numeric_anchor_gate(translation: dict) -> dict:
    """安全关键数字双语对照"""
    critical = translation.get("critical_numbers", {})
    unchecked = [k for k, v in critical.items() if not v.get("dual_checked")]
    if unchecked:
        return {"passed": False, "unchecked": unchecked,
                "rule": "翻译错误的剂量表是产品责任事故——数字保留规则必须成文"}
    return {"passed": True}

# 场景 1：管线强制
assert not pipeline_gate({"method": "raw_llm_dump", "doc_type": "说明书"})["approved"]
assert pipeline_gate({"method": "structured_pipeline", "doc_type": "说明书"})["approved"]

# 场景 2：引用闭环
r = reference_integrity({"cross_references": ["4.2", "5.1"], "available_targets": ["4.2", "5.1"]})
assert r["valid"]
assert not reference_integrity({"cross_references": ["4.2"], "available_targets": ["4.3"]})["valid"]

# 场景 3：数字锚定
n = numeric_anchor_gate({"critical_numbers": {"剂量": {"dual_checked": True}}})
assert n["passed"]
assert not numeric_anchor_gate({"critical_numbers": {"用量": {"dual_checked": False}}})["passed"]
print(f"[✓] 翻译三闸：管线强制、引用闭环 {r['valid']}、数字锚定")
```


---

## ④ 技能关联

- 多语 ABSA 联动：[Skill-MultilingualABSA-ZeroShot-Prompting](Skill-MultilingualABSA-ZeroShot-Prompting.md)——翻译输出与 VOC 分析输入的多语一体
- 多语发布门禁联动：[Skill-Multilingual-ToolUse-Decay-Launch-Gate](Skill-Multilingual-ToolUse-Decay-Launch-Gate.md)——文档翻译质量是多语发布的准入件
- 合规联动：[Skill-TERE4AI-AIAct-Requirements-Tailoring](../21-合规决策/Skill-TERE4AI-AIAct-Requirements-Tailoring.md)——合规文档的多语版本是市场准入必需

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——结构提取管线现成工具可组装 |
| 效果杠杆 | 中高——合规文档错误的成本是批次级 |
| 风险点 | 低资源语言质量需抽检兜底 |
| 母婴适配 | 说明书/标签法规强制多语，刚需高频 |
