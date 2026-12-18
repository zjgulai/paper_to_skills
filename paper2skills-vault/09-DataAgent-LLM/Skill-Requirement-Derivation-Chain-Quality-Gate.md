---
title: Requirement Derivation Chain Quality Gate — 需求派生链质量门
doc_type: knowledge
module: 09-DataAgent-LLM
topic: requirement-derivation-chain-quality-gate
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.08931
roadmap_phase: phase4
expert_seats:
  - AGT-009
---

# Skill Card: Requirement Derivation Chain Quality Gate — 需求派生链质量门

> **论文**：LLM-Augmented Flow for Project Conformation and Task Complexity Evaluation Based on the TLM Framework (2026)
> **arXiv**：2611.08931 | **桥梁**: 09-DataAgent-LLM ↔ 16-智能体工程 | **画布机制**: `C-026 产品验证 / C-040 口径治理` | **席位**: `AGT-009`
> **反直觉来源**：论文的反直觉设计：派生失败被当作一等公民——每条业务规则必须派生出至少一条业务需求，派生不出即视为 skill 执行失败并显式暴露，而不是让 LLM 静默跳过或编造。「没有产出」本身是必须上报的结果，需求文档的完整性靠断裂可见性保障而非文笔。
> **业务桥**：母婴新品立项的 PRD→业务规则→可验证需求这条链，最常见的事故不是写错而是「漏派生」：安全标准、年龄段标签、认证要求写进了规则却没变成可验收需求，到试产才发现没人认领。产品定义席需要的不是更快的写作，而是断链报警。

---

## ① 算法原理

### 核心思想

把需求文档生产组织成带质量门的派生链而非一次性生成：产品负责人写 PRD（人工审核后入知识库），业务分析为每条业务规则（BR）编写 Given/When/Then 行为规约，再由 LLM 从每条 BR 派生离散业务需求（BReq）；硬门禁是每条 BR 必须派生至少一条 BReq，派生为零即执行失败。BR 层由人 authored，BReq 层由 LLM 生成、人审后生效——两种人工介入程度刻意不同，因为业务语义权威在 BR、展开劳力在 BReq。

### 数学直觉

派生完备率是合取指标：`complete = ∀br ∈ BRD: |derive(br)| >= 1`。任意一条 BR 派生为空，整批不得进入开发排期；同时每条 BReq 必须可回溯到父 BR（`trace(breq) -> br`），孤立需求视为异物需人工裁决。

### 关键假设与迁移

- BR 的 Given/When/Then 质量决定派生质量，垃圾规则派生垃圾需求且更难察觉。
- 派生失败显式化要求流程设计上拒绝「尽力而为」语义，工具必须敢于报失败。
- 需求入知识库带版本，后续变更按派生链重放影响面。

## ② 母婴出海应用案例

### 场景1：新品立项需求完备性核验

- **业务问题**：奶瓶新品 BRD 写了 22 条业务规则，开发排期前无人核对每条是否都有可验收需求，试产时才发现「防胀气结构」规则没有任何对应需求。
- **预期产出**：派生链核验报告列出每条 BR 的派生计数与断裂清单，断裂清零前立项不进入下一阶段。
- **三轨验证**：成本是 BR 编写规范培训；合规上避免安全要求遗漏；风险是形式合规但需求质量低劣，需要抽样人审。
### 场景2：需求变更影响回放

- **业务问题**：上市前客户要求把消毒温度从 100 度提高到 120 度，需要知道波及哪些已派生需求。
- **预期产出**：按 trace 链回放受影响 BReq 清单与对应验收标准，变更评审按清单逐项裁决。
- **三轨验证**：成本是链路维护；合规上保证变更不留暗面；风险是 trace 断裂导致漏判。

## ③ 代码模板

```python
brd = [
    {"br": "BR-01 防胀气", "breqs": ["BReq-011 奶流速率可测", "BReq-012 负压阈值"]},
    {"br": "BR-02 材质安全", "breqs": ["BReq-021 不含双酚A 检测报告"]},
    {"br": "BR-03 消毒耐受", "breqs": []},
    {"br": "BR-04 刻度可读", "breqs": ["BReq-041 低光环境可读性"]},
]

broken = [r["br"] for r in brd if not r["breqs"]]
complete = not broken
for r in brd:
    status = "OK" if r["breqs"] else "BROKEN"
    print(f"{r['br']}: derived={len(r['breqs'])} {status}")
print(f"chain_complete={complete} broken={broken}")
assert not complete and broken == ["BR-03 消毒耐受"]
print("note: 存在断裂时立项不得进入下一阶段，派生为零是执行失败而非待办")
print("[✓] 需求派生链质量门测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Stage-Gate-Requirement-Traceability-Completeness](../04-供应链/Skill-Stage-Gate-Requirement-Traceability-Completeness.md)：阶段门追溯完备性的上游卡。
- **前置/可组合**：[Skill-Requirement-Change-Impact-Propagation-Review](../08-知识图谱/Skill-Requirement-Change-Impact-Propagation-Review.md)：变更影响传播的既有评审卡。
- **延伸技能**：产品定义席纵深，补齐新品链立项环节。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每款新品避免一次「试产才发现需求漏派生」的返工，按模具与试产批次成本估算收益显著；更大价值是让立项质量从评审印象变为断裂清零的硬门。
- **实施难度**：⭐⭐⭐☆☆；主要成本在 BR 编写规范与派生链工具接入。
- **优先级**：⭐⭐⭐⭐⭐；新品链源头环节，错的成本沿链放大。
