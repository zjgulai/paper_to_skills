---
title: Brand Voice Consistency & Compliance Scorer — 品牌调性与母婴宣称合规评分
doc_type: knowledge
module: 13-广告分析
topic: brand-voice-consistency-compliance-scorer
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2505.12348
roadmap_phase: phase4
expert_seats:
  - AGT-029
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Brand Voice Consistency & Compliance Scorer — 品牌调性与宣称合规评分

> **论文**：Reasoning-CV: Fine-tuning Powerful Reasoning LLMs for Knowledge-Assisted Claim Verification (2025)
> **arXiv**：2505.12348 | **桥梁**: 13-广告分析 ↔ 21-合规决策 ↔ 07-NLP-VOC | **类型**: 知识辅助宣称核验
> **核心价值**：在广告文案、Listing 卖点与达人脚本发布前，将内容拆解为原子宣称（Atomic Claims），对照品牌调性词库、实测证据库与母婴禁用宣称规则进行逐条核验，补厚 `AD-01` 并支撑 `AGT-031`。

---

## ① 算法原理

### 核心思想

AIGC 批量生成营销内容时，极易出现**“语气飘移”**（过度夸张）或**“无证医疗/安全宣称”**（如在没有 FDA/CPC 临床依据的情况下写“防猝死/治疗湿疹/100% 绝对安全”）：

```
营销文案 → 原子宣称拆解 [c_1, c_2, ..., c_m]
   ├── 轨道 A (禁止宣称硬拦截): 匹配医疗功效/绝对化词典 → 命中即 BLOCKED
   ├── 轨道 B (证据锚定核验):   数值/认证宣称必须能锚回产品实测证据库
   └── 轨道 C (品牌调性评分):   温和、科学、非焦虑贩卖维度打分 (0~100)
```

---

## ② 母婴出海应用场景

### 场景：跨市场母婴广告文案与 Listing 发布前合规及调性门控（`AD-01`）

**业务痛点**：多站点本地化生成英文/德文/日文素材时，翻译或大模型润色常把“透气舒适”夸大成“医用级防过敏”或“绝对零刺激”，一旦上线极易触发 Amazon 医疗器械误判下架或 FTC 虚假宣传罚单。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-031`（品牌内容与表达）。
- **不越权红线（合规硬阻断）**：**任何命中婴幼儿医疗功效、安全绝对化或缺少实测依据的数值宣称，必须强制阻断发布（`BLOCKED`）并交合规复核**，禁止仅因高转化预测而自动放行。

---

## ③ 代码模板

```python
"""
Brand Voice Consistency & Compliance Scorer
原子宣称合规硬拦截 + 品牌调性一致性评分
"""
from dataclasses import dataclass
from typing import Dict, List, Set


@dataclass(frozen=True)
class CopyDraft:
    draft_id: str
    claims: List[str]
    tone_warmth: float    # 0~1
    evidence_ids: Set[str]


FORBIDDEN_MEDICAL_TERMS = ("cure", "treat eczema", "prevent sids", "100% safe", "medical grade")


def score_copy_draft(draft: CopyDraft, valid_evidence: Set[str]) -> Dict[str, object]:
    violations = []
    for c in draft.claims:
        low = c.lower()
        for term in FORBIDDEN_MEDICAL_TERMS:
            if term in low:
                violations.append(f"FORBIDDEN_TERM:{term}")
    missing_evid = sorted(draft.evidence_ids - valid_evidence)
    if violations or missing_evid:
        return {
            "draft_id": draft.draft_id,
            "status": "BLOCKED",
            "violations": violations,
            "unverified_evidence": missing_evid,
        }
    voice_score = round(60.0 + 40.0 * draft.tone_warmth, 1)
    return {"draft_id": draft.draft_id, "status": "APPROVED", "brand_voice_score": voice_score}


def run_demo():
    valid_evid = {"LAB-BPA-FREE-2026", "SGS-TEAR-TEST"}
    d1 = CopyDraft("AD-01", ["BPA-free PPSU material", "Gentle flow for 3m+ babies"], tone_warmth=0.9, evidence_ids={"LAB-BPA-FREE-2026"})
    d2 = CopyDraft("AD-02", ["Clinically proven to treat eczema and 100% safe"], tone_warmth=0.7, evidence_ids={"FAKE-CERT"})

    print("Brand Voice Consistency & Compliance Scorer — 宣称合规与调性核验")
    r1 = score_copy_draft(d1, valid_evid)
    r2 = score_copy_draft(d2, valid_evid)
    print(f"  -> {r1}")
    print(f"  -> {r2}")
    assert r1["status"] == "APPROVED" and r1["brand_voice_score"] == 96.0
    assert r2["status"] == "BLOCKED" and len(r2["violations"]) == 2
    print("[✓] Brand Voice Consistency & Compliance Scorer 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游证据**：[[Skill-AI-Product-Safety-Certification]]（提供合法有效的产品安全认证编号）
- **协同岗位**：`AGT-031`（品牌内容）↔ `AGT-045`（合规审核）
- **下游联动**：[[Skill-AutoCopy-LLM-Ad-Copy-AB-Generator]]（仅允许通过合规门控的文案进入 A/B 测试）

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `AD-01`（品牌与宣称规范），守住母婴品类广告合规生命线。
- **预期价值**：上线前拦截医疗/绝对化禁用词与无证数值宣称，降低账号受限与下架风险。
- **实施难度**：⭐⭐☆☆☆（维护禁用词典与实测证据 ID 白名单即可接入）。
