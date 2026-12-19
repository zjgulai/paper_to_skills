---
doc_type: skill-card
module: 11-AI人文
topic: 跨市场术语库治理与合规翻译校准
title: Skill-Cross-Market-Terminology-Localization-Governance
domain: 11-AI人文
expert_seats: ["AGT-028"]
tags: [localization, terminology, translation-qa, market-adaptation, agt-028]
source: arxiv:2106.11891
created: 2026-12-02
roadmap_phase: phase4
---

# 跨市场术语库治理与本地化语境校准（Cross-Market Terminology & Localization QA）

> **归属数字专家**：`AGT-028`（译境 · 本地化与市场适配） | **画布定位**：新市场主链 · 本地化、市场语境审查与术语治理

## ① 算法原理

母婴出海进入德、法、日、西等非英语站点时，普通机器翻译常出现“术语前后不统一”（同一安全锁在不同页面叫法不一）、“度量单位未本地化”（盎司 oz vs 毫升 ml）以及“禁限医疗宣称误译”（把“辅助安抚”译成“治疗绞痛/防窒息”触发平台合规下架）。

参考术语一致性评估基准（`arXiv:2106.11891`）与低资源术语约束框架 **TULUN**（`arXiv:2505.18683`），本 Skill 执行三步自动化本地化 QA：
1. **强制术语表命中率（Glossary Exact Match）**：校验原文命中的标准术语在目标语种译文中是否严格使用核准译法（$R_{\text{term}} = 1.0$）。
2. **禁限宣称词黑名单拦截（Prohibited Claim Scan）**：扫描目标站点法规禁词（如医疗疗效、绝对零风险承诺）。
3. **单位与安全警告完整性检查**：核对电源制式、适用月龄与安全警告标语是否完整保留。

## ② 母婴出海应用场景

1. **德国/日本站 Listing 与说明书术语一致性校验**：确保奶瓶材质（PPSU）、刻度单位（ml）与吸奶器吸力档位名称在详情页、A+ 与纸质说明书中 100% 一致。
2. **多语种合规禁词发布前扫描**：拦截法语、德语翻译中因直译导致的“治疗/预防婴儿疾病”类高危宣称，避免 Listing 审核被拒。
3. **品牌核心心智词库沉淀**：维护各市场育儿文化适配的官方译法，减少不同代理商翻译漂移。

## ③ 代码模板

```python
from typing import Dict, List


def audit_localization_terminology(
    source_text: str,
    target_text: str,
    glossary: Dict[str, str],
    prohibited_target_terms: List[str],
) -> Dict[str, object]:
    """校验本地化译文的术语表一致率与禁限宣称命中情况."""
    src_lower = source_text.lower()
    tgt_lower = target_text.lower()

    expected_terms = {src: tgt for src, tgt in glossary.items() if src.lower() in src_lower}
    missing_glossary = sorted(
        f"{src}->{tgt}" for src, tgt in expected_terms.items() if tgt.lower() not in tgt_lower
    )
    prohibited_hits = sorted(term for term in prohibited_target_terms if term.lower() in tgt_lower)

    consistency = (
        round((len(expected_terms) - len(missing_glossary)) / len(expected_terms), 4)
        if expected_terms else 1.0
    )
    passed = (not missing_glossary) and (not prohibited_hits)
    return {
        "glossary_consistency": consistency,
        "missing_glossary": missing_glossary,
        "prohibited_hits": prohibited_hits,
        "decision": "APPROVE_LOCALE_COPY" if passed else "BLOCK_FIX_TRANSLATION",
    }


if __name__ == "__main__":
    gloss = {"PPSU": "PPSU", "bottle warmer": "Flaschenwärmer", "BPA-free": "BPA-frei"}
    bad_claims = ["heilt koliken", "garantiert erstickungssicher"]

    ok = audit_localization_terminology(
        "Our BPA-free PPSU bottle warmer heats milk evenly.",
        "Unser BPA-frei PPSU Flaschenwärmer erwärmt Milch gleichmäßig.",
        gloss, bad_claims,
    )
    assert ok["decision"] == "APPROVE_LOCALE_COPY" and ok["glossary_consistency"] == 1.0

    bad = audit_localization_terminology(
        "Our BPA-free PPSU bottle warmer heats milk evenly.",
        "Unser PPSU Gerät heilt Koliken zuverlässig.",
        gloss, bad_claims,
    )
    assert bad["decision"] == "BLOCK_FIX_TRANSLATION"
    assert len(bad["missing_glossary"]) == 2 and bad["prohibited_hits"] == ["heilt koliken"]
    print(f"[✓] 跨市场术语库治理与本地化校验测试通过: ok={ok['glossary_consistency']} bad_hits={bad['prohibited_hits']}")
```

## ④ 技能关联

- **售前问答一致性**：[Skill-PreSales-Need-Discovery-Guided-Selection](../05-推荐系统/Skill-PreSales-Need-Discovery-Guided-Selection.md)
- **视频字幕联动**：[Skill-Video-Production-Collaboration-Shot-Compliance](../20-AI视频生成/Skill-Video-Production-Collaboration-Shot-Compliance.md)

## ⑤ 商业价值评估

- **消除跨语种合规下架风险**：在发布前拦截误译导致的医疗宣称与安全警告缺失。
- **提升品牌专业度与复购信任**：保证欧美日多站点说明书、包装与详情页术语高度统一。
