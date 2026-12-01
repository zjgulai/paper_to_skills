---
title: Pre-Sales Consultative Fit Guidance — 售前多轮澄清追问与母婴阶段适配指导
doc_type: knowledge
module: 05-推荐系统
topic: presales-consultative-fit-guidance
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2608.27006
roadmap_phase: phase4
---

# Skill Card: Pre-Sales Consultative Fit Guidance — 售前追问澄清与适配推荐

> **论文**：Conversational Recommendation over Live E-Commerce Catalogues with Self-Refreshing Retrieval (2026)
> **arXiv**：2608.27006 | **桥梁**: 05-推荐系统 ↔ 07-NLP-VOC ↔ 14-用户分析 | **类型**: 对话式推荐
> **核心价值**：在售前咨询信息不完整时，先按信息增益选择最关键的澄清问题（如宝宝月龄、奶嘴流速、安全座椅接口标准），再基于实时目录约束输出精准适配推荐，并将未满足需求回流给体验洞察，支撑 `AGT-036`（安心）与 `AGT-038`（回声）。

---

## ① 算法原理

### 核心思想

母婴高客单商品（安全座椅、吸奶器、辅食机）退货的首要原因往往是**售前规格/月龄错配**。直接推荐 Top-1 往往命中率低，需要**不确定性感知的多轮澄清策略**：

```
用户模糊查询 q ("想买个轻便推车")
        ↓
计算候选商品集合的约束熵 H(C):
  - 若关键硬约束缺失 (如 登机尺寸 / 宝宝月龄 / 双向推行) → 选择期望熵减最大的槽位发起 1 轮澄清追问
  - 若约束充分 → 检索实时有货且合规目录，输出 Top-K 适配理由
        ↓
记录未命中/高频追问痛点 → 同步至体验洞察台账
```

---

## ② 母婴出海应用场景

### 场景：高客单母婴装备售前导购与需求回流（`OL-04` & `IO-02`）

**业务痛点**：海外家长咨询“6 个月宝宝能不能用这款推车/奶嘴？”时，若直接给出笼统话术，不仅转化率低，还容易因月龄或车型接口不匹配引发售后退货。`AGT-036`（安心）需要结构化追问策略，同时把高频困惑回流给 `AGT-038`（回声）优化详情页。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-036`（安心 · 售前服务与购买指导）与 `AGT-038`（回声 · 体验洞察与质量反馈）。
- **不越权红线（安全与医疗门控）**：**凡涉及婴幼儿疾病诊断、药物剂量、过敏急救或安全召回疑虑的咨询，必须立即触发安全拒答并转接真人客服/专业医疗指引**，严禁生成任何医疗建议。

---

## ③ 代码模板

```python
"""
Pre-Sales Consultative Fit Guidance
基于候选集信息熵减的售前澄清追问与母婴适配推荐
"""
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class BabyProduct:
    sku: str
    name: str
    min_months: int
    max_months: int
    cabin_approved: bool
    in_stock: bool


def recommend_or_clarify(
    catalog: List[BabyProduct],
    baby_months: Optional[int],
    need_cabin: Optional[bool],
    medical_flag: bool = False,
) -> Dict[str, object]:
    if medical_flag:
        return {"action": "SAFETY_ESCALATE_HUMAN", "reason": "Medical/safety query forbidden for auto-advice"}

    if baby_months is None:
        return {"action": "ASK_CLARIFICATION", "question": "请问宝宝目前几个月大？以便为您匹配安全月龄范围。"}
    if need_cabin is None:
        return {"action": "ASK_CLARIFICATION", "question": "请问是否需要可折叠直接带上飞机（登机尺寸）？"}

    matched = [
        p.sku for p in catalog
        if p.in_stock and p.min_months <= baby_months <= p.max_months and (not need_cabin or p.cabin_approved)
    ]
    return {"action": "RECOMMEND", "matched_skus": matched}


def run_demo():
    catalog = [
        BabyProduct("STROLLER-LITE", "超轻登机折叠推车", min_months=6, max_months=36, cabin_approved=True, in_stock=True),
        BabyProduct("STROLLER-FULL", "高景观避震推车", min_months=0, max_months=36, cabin_approved=False, in_stock=True),
    ]
    print("Pre-Sales Consultative Fit Guidance — 售前澄清与适配演练")
    r1 = recommend_or_clarify(catalog, baby_months=None, need_cabin=None)
    r2 = recommend_or_clarify(catalog, baby_months=4, need_cabin=True)
    r3 = recommend_or_clarify(catalog, baby_months=8, need_cabin=True)
    r4 = recommend_or_clarify(catalog, baby_months=2, need_cabin=False, medical_flag=True)
    for r in (r1, r2, r3, r4):
        print(f"  -> {r}")
    assert r1["action"] == "ASK_CLARIFICATION"
    assert r3["matched_skus"] == ["STROLLER-LITE"]
    assert r4["action"] == "SAFETY_ESCALATE_HUMAN"
    print("[✓] Pre-Sales Consultative Fit Guidance 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **安全前置**：[[Skill-AI-Parenting-Advice-Hallucination-Guard]]（对高危婴幼儿建议执行硬护栏拦截）
- **协同岗位**：`AGT-036`（安心，售前应答）↔ `AGT-038`（回声，高频未满足槽位回流洞察）↔ `AGT-037`（售后转接）
- **延伸参考**：[[Skill-Baby-Age-Aware-Recommendation]]（月龄感知商品推荐）

---

## ⑤ 商业价值评估

- **适用优先级**：补齐 `AGT-036`（售前指导）与 `AGT-038`（体验反馈闭环）在 `OL-04`/`IO-02` 的关键能力缺口。
- **预期价值**：通过 1–2 轮高信息增益追问降低尺码/月龄错买率，减少源头退货。
- **实施难度**：⭐⭐☆☆☆（仅需整理重点品类的硬约束属性表）。
