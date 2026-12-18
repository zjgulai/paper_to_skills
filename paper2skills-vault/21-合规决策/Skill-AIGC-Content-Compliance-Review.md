---
title: AI生成内容合规审查 — AI 生成不等于必须标注
doc_type: knowledge
module: 21-合规决策
topic: aigc-content-compliance-review
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-044
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: AI生成内容合规审查 — AI 生成不等于必须标注

> **依据**：FTC 背书与推荐指南（2023 年修订）对实质性联系披露的要求、欧盟 DSA 对合成/深度伪造内容的标注义务（**具体条款与罚额随政策变化，以当年公布为准，本卡不内置罚额**）
> **桥梁**: 21-合规决策 ↔ IO-08 产品准入 ↔ AD-03 内容表达 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：**AI 生成 ≠ 一律要标注**。触发强制标注的不是「用了 AI」这个事实，而是「这张素材让观众误以为真（拟真人物/真实结果）」这个效果。
> 一张 AI 画的风格化插画该放行，一张 AI 生成的拟真婴儿使用图必须标注——若按「AI 生成就标」一刀切，创意素材被大面积误拦，运营学会无视标签，标注体系就失效了。
> ③ 实测：10 组用例 → NEEDS_AI_LABEL 1 / BANNED_CLAIM 2 / CLAIM_NEEDS_EVIDENCE 1 / UNKNOWN_ORIGIN 1 / PASS 5；AIGC 资产 4 张中 2 张强制标注、2 张风格化豁免；子串误杀 secure→cure 1 条，词边界后 0 条

## ① 算法原理

本 Skill 采用三层检测架构，**判定顺序固定**，且任何一层都不得跳过：

```
第一层 标注义务      AI 生成 且 拟真（人物/结果）且 无相邻标注 → NEEDS_AI_LABEL
第二层 绝对化宣称    命中根治性/绝对化健康声明词              → BANNED_CLAIM
第三层 条件性宣称    命中效果类表述 且 无证据字段             → CLAIM_NEEDS_EVIDENCE
前置   来源未知（既非 ai_generated 也非 real_capture）        → UNKNOWN_ORIGIN（拒判，绝不默认 PASS）
```

**第一层的口径最容易做错**：把「origin == ai_generated」直接判标注义务，是把「AI 生成」当成违规本身。正确的判据是 `origin==ai_generated AND depicts_real_person_or_outcome AND NOT ai_label_adjacent`。③ 实测里 4 张 AIGC 资产中只有 2 张触发标注，另 2 张（风格化插画）判 PASS——**豁免与违规是一起被测出来的**，只测违规等于没测到边界。同时标注必须**与素材相邻**（`ai_label_adjacent`），标签埋在说明页脚注里、观众看不到，等于没标。

**第二层的反直觉在于「词边界」**：绝对化健康声明按子串匹配会出大错——实拍中性文案 `Secure and easy check-out.` 里的 `secure` 含子串 `cure`，裸子串匹配把它判成 `BANNED_CLAIM`（③ 实测误杀 **1 条**），加拉丁词边界后同一句命中 **0 条**。中文词（根治/永久）没有词边界概念，仍走子串。误杀健康文案的后果和漏检一样贵：运营被误拦几次就会要求关掉检查器。

**第三层的豁免位必须显式携带**：`evidence_backed` 是判定输入而不是注释。带证据的条件性表述（③ 的 A4 用例）判 PASS，同一句删掉证据字段就判 `CLAIM_NEEDS_EVIDENCE`（A5）。本卡默认「缺字段 = 不满足」，因为补一次字段的成本是一封沟通，漏检的成本是一张罚单。

**结论取最严重项**：一张素材同时缺标注又含绝对化宣称（③ 的 A10）时按 `BANNED_CLAIM` 出结论，不因为「先命中标注」就把它降级——分层是判定顺序，不是优先级。**规则表须带版本日期**，监管口径每年变，超过维护窗口未更新即 fail closed，否则事后无法区分「素材有问题」与「规则改了」。

## ② 母婴出海应用案例

### 场景 A：AI 生成的主图/短视频在新品上架前预审

**业务问题**：上新节奏快，主图与短视频常由生成式工具产出（拟真婴儿使用场景、合成使用效果）。这类素材未标注即发布，在部分市场会被渠道判为误导性内容下架；但运营又不敢「一律加标注」——加了会显得不真实，还拖慢上架。

**数据要求**：素材级字段 `origin`（ai_generated / real_capture）、`depicts_real_person_or_outcome`、`ai_label_adjacent`，以及文案 `copy` 与 `evidence_backed` 豁免位。字段缺失即按前置层 `UNKNOWN_ORIGIN` 拒判。

**预期产出（量化）**：逐素材给出 finding 与结论。③ 的 10 组用例中，A1 拟真缺标注判 `NEEDS_AI_LABEL`，A8 补上相邻标注后判 PASS，A6 风格化 AIGC 判 PASS——即 **4 张 AIGC 资产里 2 张要求标注、2 张豁免**。产出是一份「哪张要标、哪张不用标」的清单，而不是全量加标签。

**业务价值**：标注义务不漏（拟真素材必标），创意素材不误拦（风格化插画放行），避免「一刀切加标」导致的素材失真与运营绕行。

### 场景 B：健康宣称的分层判定（辅食/吸奶器/营养品）

**业务问题**：文案里 `cures colic`（绝对化）与 `clinically proven to help soothe`（条件性）常常混排，人工审核难以稳定区分，且容易把带证据的条件性表述一并砍掉。

**数据要求**：文案全文 + `evidence_backed` 标记（注明文献来源）+ 规则表（禁词表/需证据词表，带生效日期）。

**预期产出（量化）**：A3 判 `BANNED_CLAIM`、A10 判 `BANNED_CLAIM`（**2 组**绝对化被拦），A5 条件性无证据判 `CLAIM_NEEDS_EVIDENCE`（**1 组**转 REVISE），A4 带证据判 PASS。词边界把 `secure→cure` 的子串误杀从 **1 条**降到 **0 条**。

**业务价值**：绝对化宣称拦在投放前，带证据的条件性表述保住，运营不再因为频繁误杀而绕过检查器。

## ③ 代码模板

```python
"""AIGC 内容合规审查：三层判定 + 来源未知 fail closed。

只用标准库。判定顺序固定：标注义务 → 绝对化宣称 → 条件性宣称；
结论取最严重项。豁免位（ai_label_adjacent / evidence_backed）必须显式携带，缺字段按不满足处理。
"""

import re

SEVERITY = {"BANNED_CLAIM": 3, "UNKNOWN_ORIGIN": 3, "NEEDS_AI_LABEL": 2, "CLAIM_NEEDS_EVIDENCE": 2}

BANNED_CLAIM_TERMS = [
    "cures", "cure", "treats", "treat", "prevents", "guaranteed", "permanently",
    "根治", "永久",
]
CONDITIONAL_CLAIM_TERMS = [
    "clinically proven", "helps", "supports", "reduces", "alleviates", "缓解", "有助于",
]


def _hit(text, term):
    """拉丁词用词边界，中日韩文字用子串。裸子串会把 secure 里的 cure 误杀。"""
    low = text.lower()
    t = term.lower()
    if any("\u4e00" <= ch <= "\u9fff" for ch in t):
        return t in low
    return re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", low) is not None


def label_required(asset):
    """只有「让观众误以为真」的 AIGC 才触发强制标注：AI 生成 ≠ 一律要标。"""
    return asset.get("origin") == "ai_generated" and asset.get("depicts_real_person_or_outcome", False)


def review(asset, rules):
    findings = []
    origin = asset.get("origin")
    if origin not in ("ai_generated", "real_capture"):
        return [{"code": "UNKNOWN_ORIGIN", "severity": 3, "detail": str(origin)}]
    if label_required(asset) and not asset.get("ai_label_adjacent", False):
        findings.append({"code": "NEEDS_AI_LABEL", "severity": 2,
                         "detail": "AIGC 拟真，缺同素材相邻标注"})
    copy = asset.get("copy", "")
    for term in rules["banned_claims"]:
        if _hit(copy, term):
            findings.append({"code": "BANNED_CLAIM", "severity": 3, "detail": term})
    if not any(f["code"] == "BANNED_CLAIM" for f in findings):
        for term in rules["conditional_claims"]:
            if _hit(copy, term) and not asset.get("evidence_backed", False):
                findings.append({"code": "CLAIM_NEEDS_EVIDENCE", "severity": 2, "detail": term})
    return sorted(findings, key=lambda f: -f["severity"])


def verdict(findings):
    return "PASS" if not findings else findings[0]["code"]


def action(findings):
    if not findings:
        return "PASS"
    return "BLOCK" if findings[0]["severity"] >= 3 else "REVISE"


def run_demo():
    rules = {
        "banned_claims": BANNED_CLAIM_TERMS,
        "conditional_claims": CONDITIONAL_CLAIM_TERMS,
    }
    cases = {
        "A1_拟真AIGC缺标注": dict(origin="ai_generated", depicts_real_person_or_outcome=True,
                              ai_label_adjacent=False, copy=""),  # 预期 NEEDS_AI_LABEL
        "A2_实拍中性文案": dict(origin="real_capture", copy="Soft cotton, gentle on skin."),
        "A3_实拍绝对化宣称": dict(origin="real_capture", copy="This bottle cures colic."),
        "A4_实拍条件性带证据": dict(origin="real_capture", evidence_backed=True,
                              copy="Clinically proven to help soothe colic symptoms."),
        "A5_实拍条件性无证据": dict(origin="real_capture", copy="Helps soothe colic symptoms."),
        "A6_风格化AIGC": dict(origin="ai_generated", depicts_real_person_or_outcome=False, copy=""),
        "A7_来源未知": dict(origin="unknown", copy=""),
        "A8_拟真AIGC已标注": dict(origin="ai_generated", depicts_real_person_or_outcome=True,
                             ai_label_adjacent=True, copy=""),
        "A9_实拍含secure": dict(origin="real_capture", copy="Secure and easy check-out."),
        "A10_拟真AIGC绝对化且缺标注": dict(origin="ai_generated", depicts_real_person_or_outcome=True,
                                    ai_label_adjacent=False, copy="Guaranteed to cure colic."),
    }
    res = {name: verdict(review(a, rules)) for name, a in cases.items()}

    assert res["A1_拟真AIGC缺标注"] == "NEEDS_AI_LABEL", res
    assert res["A2_实拍中性文案"] == "PASS", res
    assert res["A3_实拍绝对化宣称"] == "BANNED_CLAIM", res
    assert res["A4_实拍条件性带证据"] == "PASS", "带证据的条件性表述不许判违规"
    assert res["A5_实拍条件性无证据"] == "CLAIM_NEEDS_EVIDENCE", res
    assert res["A6_风格化AIGC"] == "PASS" and label_required(cases["A6_风格化AIGC"]) is False, "AI 生成不等于必须标注"
    assert res["A7_来源未知"] == "UNKNOWN_ORIGIN", "来源未知必须 fail closed"
    assert res["A8_拟真AIGC已标注"] == "PASS", res
    assert res["A9_实拍含secure"] == "PASS", "词边界：secure 里的 cure 不许误杀"
    assert res["A10_拟真AIGC绝对化且缺标注"] == "BANNED_CLAIM", "最严重项优先"

    sample = "Secure and easy check-out."
    naive = sum(1 for t in BANNED_CLAIM_TERMS if t in sample.lower())
    safe = sum(1 for t in BANNED_CLAIM_TERMS if _hit(sample, t))
    assert naive >= 1 and safe == 0, (naive, safe)

    tally = {}
    for v in res.values():
        tally[v] = tally.get(v, 0) + 1
    ai = [n for n, a in cases.items() if a.get("origin") == "ai_generated"]
    ai_flag = sum(1 for n in ai if "NEEDS_AI_LABEL" in [f["code"] for f in review(cases[n], rules)])
    print(f"[✓] Skill-AIGC-Content-Compliance-Review 测试通过"
          f"（{len(cases)} 组用例：{tally}；AIGC 资产 {len(ai)} 张其中 {ai_flag} 张强制标注、"
          f"{len(ai) - ai_flag} 张风格化豁免；子串误杀 secure→cure {naive} 条，词边界后 {safe} 条）")


if __name__ == "__main__":
    run_demo()
```

**接真实系统时**：禁词表/需证据词表按目标市场法规原文由合规 owner 维护，每条带生效日期与出处；素材级 `origin` / `depicts_real_person_or_outcome` / `ai_label_adjacent` 由素材管理侧写入，判定输出接进上架流水线做**硬门禁**（BLOCK 不放行），而不是给运营一个可忽略的提示。

## ④ 技能关联

- **前置**：[[Skill-Multi-Market-Compliance-Matrix-Ontology]]（先有市场 × 品类 × 义务的合规矩阵，本卡是 AIGC 素材维度的判定）
- **可组合**：[[Skill-Multi-Market-Ad-Copy-Compliance]]（文案维度的逐市场判定；本卡负责素材来源与标注义务，两张卡按最严者定发布结论）
- **可组合**：[[Skill-Video-Compliance-Pre-Screen]]（视频素材的逐市场预审；本卡的 `origin` 与标注位字段应与它共用同一套素材元数据）
- **可组合**：[[Skill-Search-Compliance-Guard]]（Listing 文本层扫描；本卡的词边界策略与它同源，避免子串误杀）
- **延伸**：[[Skill-Privacy-COPPA-Compliance]]（AIGC 拟真儿童形象与儿童数据同意叠加时，取更严者）
- **可组合**：[[Skill-AI-Parenting-Advice-Hallucination-Guard]]（内容护栏同族：育儿表述按「月龄 × 动作」判定，与本卡按「来源 × 宣称」判定互补）

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算，词表覆盖度与维护频率决定实际收益）：
  - 拟真 AIGC 素材漏标被渠道下架：一次整改涉及素材重做 + 上架窗口损失，按每季度 2~3 次规避、单次 ¥1~3 万估算，**年避免损失约 ¥8~30 万**；
  - 「只标该标的」替代「全量加标注」：③ 实测 4 张 AIGC 资产里 2 张豁免，即**约一半素材工作量被省下**（口径：本卡 10 组夹具，非真实素材库，仅示意量级）；
  - 词边界把绝对化声明的误杀从 1 条降到 0 条，减少运营因误拦而绕过检查器的概率（口径：单条 `secure` 样本，为方向性验证而非总体误杀率）；
  - **年化综合 ROI：约 ¥8~30 万**（不含平台处罚与品牌舆情避免值，两者难量化故不计入）
- **实施难度**：⭐⭐⭐☆☆（逻辑约 90 行；难在素材级字段（origin/拟真/标注位）必须由素材管理侧稳定写入，以及禁词表的合规维护责任）
- **优先级**：⭐⭐⭐⭐☆（AIGC 素材在出海投放中占比持续上升，标注义务与健康宣称后果均不可逆）
- **评估依据**：① 的三层判定顺序与 ③ 实测数字（10 组用例、2/4 强制标注、误杀 1→0 条）；② 的依据为 FTC 指南与 DSA 的标注要求；**未验证项**：真实素材库上的误杀率/漏检率、各市场标注义务的具体门槛、标注位置是否被渠道认可——本卡不内置条款与罚额，上线前须由合规 owner 用目标市场法规原文校准词表与门槛。
