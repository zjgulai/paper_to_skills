---
title: EviBench Missing Conflicting Evidence — 商品证据缺失与冲突下的 grounded 生成评测
doc_type: knowledge
module: 22-数据采集工程
topic: evibench-missing-conflicting-evidence
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.39498
roadmap_phase: phase4
expert_seats:
  - AGT-021
---

# Skill Card: EviBench — 图说长袖、文写短袖：证据冲突时模型最常见的失败是假装没看见

> **论文**：EviBench: Multi-Modal Product Understanding under Missing and Conflicting Evidence (2026)
> **arXiv**：2611.39498 | **画布机制**: `C-031 商品资料管理` | **席位**: `AGT-021`
> **反直觉来源**：更全的输入并不等于更可靠的生成——当商品图文视频证据缺失或冲突时（图：长袖；文：短袖），模型的典型失败不是答错而是三类隐蔽模式：**无依据引用（unsupported citations）、错过矛盾（missed contradictions）、不必要的拒绝（unnecessary refusal）**。EviBench 3,182 例×5 电商场景系统测量这三指标——多数模型在冲突面前选择沉默地站队一方而非指出冲突。
> **业务桥**：Amazon 业务经营席（AGT-021 北辰）的商品资料治理升级——图文不一致不是小事而是转化杀手与合规风险，且 AI 工具不会自动帮你发现。

---

## ① 算法原理

### 核心思想

电商多模态理解的真实场景是证据不完备且常冲突。既有 benchmark 只测「输入齐全时答对率」，掩盖了证据缺失/冲突下的三类失败。EviBench 系统构造缺失与冲突扰动，测量模型是否引用无依据内容、是否漏掉矛盾、是否该答不答。

### 关键机制

- **三失败指标**：unsupported citations / missed contradictions / unnecessary refusal。
- **证据遮蔽对照**：遮蔽图像/文本后看模型是否还「记得」编造。
- **冲突注入**：图文矛盾样本检验模型是否识别还是沉默站队。

### 关键数字

3,182 例×5 电商场景；三失败指标首次系统化测量。

---

## ② 母婴出海应用案例

**AGT-021 北辰的图文一致性治理**：母婴 listing 的图文冲突高频且致命——主图两件装文字写一件装、A+ 图宣称「可机洗」详情写「仅手洗」、视频展示旧款包装图文已更新。操作规约：第一，**上架前冲突扫描**——把「图文/文视频/图图文」三方一致检查写进上架 checklist：规格数量/洗涤方式/年龄段/配件清单四项必核，AI 初审+人工终审（记住：AI 会 missed contradictions，不能单独依赖）；第二，**矛盾不沉默原则**——客服/评论中出现「图文不符」反馈必须 48 小时内裁决哪方为准并同步修订所有素材，沉默等于欺诈指控的呈堂证供；第三，**拒绝过度与引用不足的双向监测**——AI 客服回答商品问题时，既防编造（unsupported）也防过度拒绝（unnecessary refusal 损失转化），两类错误抽样审计分别记账；第四，**证据资产化**——商品核心属性的权威来源（规格书/检测报告）单一化管理，图文视频都从同一来源派生，冲突产生于多源不同步。

---

## ③ 代码模板

```python
"""证据冲突治理：上架四项必核、矛盾裁决 SLA、双向错误分账、单一权威源"""

CORE_CHECK_FIELDS = ["规格数量", "洗涤方式", "年龄段", "配件清单"]

def listing_conflict_scan(text_claims: dict, image_claims: dict) -> dict:
    """上架前四项必核冲突扫描"""
    conflicts = []
    for f in CORE_CHECK_FIELDS:
        t, i = text_claims.get(f), image_claims.get(f)
        if t and i and t != i:
            conflicts.append({"field": f, "text": t, "image": i})
    return {"conflicts": conflicts, "passed": not conflicts,
            "rule": "AI 初审+人工终审——AI 会 missed contradictions 不可单依赖"}

def contradiction_sla(feedback_hours: float) -> dict:
    """图文不符反馈 48h 内必裁决"""
    return {"within_sla": feedback_hours <= 48,
            "rule": "沉默=欺诈指控的呈堂证供"}

def ai_answer_audit(audits: list) -> dict:
    """双向错误分账：编造 vs 过度拒绝"""
    unsupported = sum(1 for a in audits if a.get("unsupported_citation"))
    over_refusal = sum(1 for a in audits if a.get("unnecessary_refusal"))
    return {"unsupported": unsupported, "over_refusal": over_refusal,
            "rule": "两类错误分别记账——防编造也防拒答损失转化"}

# 场景 1：冲突扫描拦截
s = listing_conflict_scan({"规格数量": "一件装", "洗涤方式": "机洗"}, {"规格数量": "两件装", "洗涤方式": "机洗"})
assert not s["passed"] and s["conflicts"][0]["field"] == "规格数量"

# 场景 2：SLA
assert contradiction_sla(24)["within_sla"]
assert not contradiction_sla(72)["within_sla"]

# 场景 3：双向分账
a = ai_answer_audit([{"unsupported_citation": True}, {"unnecessary_refusal": True}, {}])
assert a["unsupported"] == 1 and a["over_refusal"] == 1
print(f"[✓] 证据治理：四项必核、48h SLA、双向分账（编造 {a['unsupported']}/拒答 {a['over_refusal']}）")
```


---

## ④ 技能关联

- 目录上游：[Skill-CatalogAgent-Catalog-Attribute-SelfLearning](Skill-CatalogAgent-Catalog-Attribute-SelfLearning.md)——属性补全与冲突治理的商品资料双防线
- 诚信机制：[Skill-HonestyMechanism-Marketplace-Agent-Reputation](../10-MAS/Skill-HonestyMechanism-Marketplace-Agent-Reputation.md)——宣称证据链在图文一致性上的落地
- 直播内容：[Skill-GPUB-Livestream-Product-Grounding](../13-广告分析/Skill-GPUB-Livestream-Product-Grounding.md)——视频证据理解的同源难题

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——checklist 与 SLA 是流程变更 |
| 效果杠杆 | 中高——图文一致直通转化与合规，双向错误分账保护 AI 客服 ROI |
| 风险点 | AI 单依赖幻觉（已编码人工终审强制） |
| 母婴适配 | 规格/年龄段/配件高精细品类，冲突代价最高 |
