---
title: Stage-Gate Requirement Traceability Completeness — 阶段门需求追踪完整性评分
doc_type: knowledge
module: 04-供应链
topic: stage-gate-requirement-traceability-completeness
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2602.01253
roadmap_phase: phase4
expert_seats:
  - AGT-013
---

# Skill Card: Stage-Gate Requirement Traceability Completeness — 阶段门需求追踪完整性评分

> **论文**：TraceLLM: Leveraging Large Language Models with Prompt Engineering for Enhanced Requirements Traceability (2026)
> **arXiv**：2602.01253 | **桥梁**: 04-供应链 ↔ 08-知识图谱 | **画布机制**: `C-054 阶段验证` | **席位**: `AGT-013`
> **反直觉来源**：阶段门失败常不是因为“没做验证”，而是需求、测试、证据、决策之间的追踪链断裂；LLM 可辅助恢复链接，但必须被完整性度量约束。
> **业务桥**：母婴新品 EVT/DVT/PVT 不只看是否开会签字，而要量化每条安全/合规/功能需求是否被验证证据闭环。

---

## ① 算法原理

### 核心思想

把产品开发看成一组需求到证据的有向链：需求 → 测试计划 → 测试记录 → 缺陷处理 → gate 决策。阶段门完整性评分的重点不是测试数量，而是关键需求是否有可追踪证据链，缺失链必须阻断或降级决策。

### 数学直觉

设关键需求集合为 `R`，每条需求 `r` 的链完整度为：

`c(r)=1(test_plan)·1(test_record)·1(defect_closed)·1(gate_decision)`

整体完整性 `C=Σw_r c(r)/Σw_r`，其中 `w_r` 按安全、合规、功能、成本分级。任一安全/合规关键需求 `c(r)=0` 时，即使 `C` 较高也必须 `HOLD`。

### 关键假设与迁移

- 需求与证据必须有稳定 ID；只靠文档标题相似无法构成审计链。
- LLM 可用于候选链接恢复，但硬门禁必须以人工确认后的结构化证据为准。
- 该思想来自需求追踪研究，迁移到母婴新品开发可把“阶段验证”从会议记录升级为证据链完整性。

## ② 母婴出海应用案例

### 场景1：婴儿电动摇椅 EVT 阶段门

- **业务问题**：结构安全和电池安全是关键需求，但供应商测试报告常散落在邮件与 PDF 中，会议通过不代表证据链闭合。
- **数据要求**：需求 ID、测试计划、第三方报告、缺陷关闭记录、gate 决策记录。
- **预期产出**：每条关键需求输出链状态，缺失证据时 gate 自动 `HOLD`。
- **三轨验证**：成本是供应商证据结构化；合规上避免无报告上架；风险是供应商命名混乱造成误报，需要 LLM 辅助但人工确认。

### 场景2：婴儿辅食碗 DVT 阶段门

- **业务问题**：食品接触材料、耐温、跌落测试涉及不同实验室，部分测试完成但缺陷复测未关闭。
- **数据要求**：材料合规需求、实验室报告、缺陷状态、版本批次。
- **预期产出**：输出完整率、阻断项、可豁免项与下一行动。
- **三轨验证**：成本是跨实验室对账；合规上避免食品接触材料风险；风险是过度阻断导致上市延期，豁免必须限定非安全需求。

## ③ 代码模板

```python
WEIGHTS = {"safety": 5, "compliance": 4, "function": 2, "cost": 1}
HARD_TYPES = {"safety", "compliance"}

def chain_complete(item):
    return all(item.get(k) for k in ("plan", "record", "defect_closed", "decision"))

def gate_score(items):
    total = sum(WEIGHTS[i["type"]] for i in items)
    got = sum(WEIGHTS[i["type"]] for i in items if chain_complete(i))
    hard_missing = [i["id"] for i in items if i["type"] in HARD_TYPES and not chain_complete(i)]
    score = got / total if total else 0.0
    verdict = "HOLD" if hard_missing or score < 0.85 else "PASS"
    return score, verdict, hard_missing

items = [
    {"id":"REQ-S-001","type":"safety","plan":True,"record":True,"defect_closed":True,"decision":True},
    {"id":"REQ-C-002","type":"compliance","plan":True,"record":True,"defect_closed":False,"decision":False},
    {"id":"REQ-F-003","type":"function","plan":True,"record":True,"defect_closed":True,"decision":True},
]
score, verdict, missing = gate_score(items)
assert verdict == "HOLD"
assert missing == ["REQ-C-002"]
print(f"completeness={score:.2f} verdict={verdict} hard_missing={','.join(missing)}")
items[1]["defect_closed"] = True
items[1]["decision"] = True
score, verdict, missing = gate_score(items)
assert verdict == "PASS" and score == 1.0
print(f"completeness={score:.2f} verdict={verdict} hard_missing=none")
print("[✓] 阶段门需求追踪完整性评分测试通过")
```

## ④ 技能关联

- **前置技能**：[Skill-EVT-DVT-PVT-Stage-Gate-Verification](../16-智能体工程/Skill-EVT-DVT-PVT-Stage-Gate-Verification.md)：提供阶段门框架，本卡补齐证据链完整性度量。
- **可组合**：[Skill-Hash-Chained-Source-Document-Audit-Trail](../22-数据采集工程/Skill-Hash-Chained-Source-Document-Audit-Trail.md)：把报告 PDF 与原始文件哈希链对齐。
- **延伸技能**：可接 PLM/项目管理系统，把 `HOLD` 状态写回阶段门 workflow。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每个新品减少 1 次因证据缺失导致的返工会议与补测，按 4–8 人时计，10 个新品/季可节省 40–80 人时。
- **实施难度**：⭐⭐⭐☆☆；关键在证据结构化和供应商协作。
- **优先级**：⭐⭐⭐⭐⭐；`C-054` 是新品链质量与合规的前置闸门。
