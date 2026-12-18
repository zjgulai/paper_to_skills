---
title: 多市场广告文案合规矩阵 — FDA/FTC/ASA 差异自动对比
doc_type: knowledge
module: 21-合规决策
topic: multi-market-ad-copy-compliance
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-030
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Multi-Market Ad Copy Compliance — 一条文案的结论由最严的市场定

> **依据**：美国 FTC「实质性证据」要求（competent and reliable scientific evidence）与 FDA 健康声明规范、
> 英国 ASA/CAP（BCAP Code）、欧盟 UCPs 指令及各国广告标准自律体系。
> **规则表（禁词/需证据词/必需声明）由合规 owner 注入并注明版本日期，本卡不内置任何法定条文**
> | **桥梁**: 21-合规决策 ↔ AD-03 内容创意本地化审核与发布 ↔ IO-08 产品准入 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：跨国文案合规的真正难点不是"知道哪个词违规"，而是**豁免信息在传递链里丢了**。
> 一份有临床证据支撑的宣称在 US 本该放行，到了自动检查器却因为"没带证据字段"被误杀，
> 于是运营学会手写绕过检查——**检查器一旦频繁误杀，它就会被人关掉**。

---

## ① 算法原理

### 三层判定 + 两个 fail-closed

```
① 禁词命中                        → BLOCK（不可改写放行，只能删/换表述）
② 需证据词命中 且 无 evidence_backed → REVISE（补齐证据字段，或删除宣称）
③ 需声明词命中 且 无 disclaimer_present → REVISE（补声明）
未配置的市场 / 规则表过期           → BLOCK（UNKNOWN_MARKET / STALE_RULES），绝不返回 PASS
```

多市场投放时，**同一条文案逐市场分别判定，取最严结论作为发布结论**，
但逐市场结果必须留痕：`Guaranteed weight loss` 只在 DE 违规、US 无 finding，
这个差异本身就是可执行信息（该文案可投 US，投 DE 需改）。

### 豁免位必须显式携带

`evidence_backed` / `disclaimer_present` 是判定输入的一部分，不是注释。
缺字段一律按"不满足"处理：把缺字段当满足 = 静默放行违规宣称；当不满足 = 误杀合规文案。
本卡的取舍是**默认不满足**（宁可 REVISE 让人补字段），因为 REVISE 的成本是一次沟通，
而漏检的成本是律师函。这与"生成候选时漏带豁免位"是同一类 bug 的两面——
生成侧漏字段，判定侧就会大面积误杀，所以 ③ 同时断言"带豁免位后必须 PASS"。

### 规则表要有版本日期

监管口径每年都在变。判定结果必须能回答"当时用的是哪版规则"，
否则事后无法区分"文案有问题"和"规则后来改了"。超过维护窗口未更新的规则表直接 fail closed。

---

## ② 母婴出海应用案例

### 场景 A：同一套 A+ 内容 / 广告素材多国复用

**痛点**：一支"医生推荐、临床验证"的吸奶器素材在美国有文献支撑，直接复用投放德国、英国后，
因各国对健康宣称的口径不同被平台要求整改，素材反复上下架，投放窗口错过。

**做法**：素材文案进矩阵逐市场判定，US/DE/UK 分别给出 finding 与最严结论；
需要证据的宣称必须随文案带上文献来源标记（`evidence_backed=True` 且注明出处），
只有 DE 命中的禁词在 DE 版本单独改写，其他市场保持原文。

**量化产出**：违规拦在投放前；"哪个市场需要改哪个词"变成逐市场清单，而不是全量下架重做，
素材多国复用率提升而整改不再靠事后。

### 场景 B：新品上架前的宣称预审（婴儿相关尤其敏感）

**痛点**：辅食/营养品写"适合 6 月龄以下婴儿"这类表述，在多数市场要求附加声明；
人工审核时容易漏，漏了就是平台警告 + 差评舆情。

**做法**：把"需附加声明"的词表单独成组，命中即判 REVISE 并给出建议声明位置；
未配置的新目标市场（如新开站点）一律拒判转人工，等规则补齐再放。

**量化产出**：宣称类漏审从"靠人记"变成"词表命中即拦"，新市场接入前必须先补规则表，
避免出现"没规则=合规"的假阳性。

---

## ③ 代码模板

```python
SEVERITY = {"ban": 3, "needs_evidence": 2, "disclaimer": 1}
RULES_STALE_DAYS = 60
RANK = {"PASS": 0, "REVISE": 1, "BLOCK": 2}


def check_copy(copy, ctx, market, rules, as_of_day):
    """单市场文案判定，返回 findings 列表（空列表即 PASS）。

    豁免位必须显式传入：`evidence_backed`、`disclaimer_present`。缺字段一律按"不满足"处理——
    把缺字段当满足会静默放行违规宣称，是这层最贵的错误。
    """
    spec = rules["markets"].get(market)
    if spec is None:
        return [{"code": "UNKNOWN_MARKET", "severity": 3, "term": market}]
    if as_of_day - rules["updated_day"] > RULES_STALE_DAYS:
        return [{"code": "STALE_RULES", "severity": 3, "term": f"rules@{rules['updated_day']}"}]
    low, out = copy.lower(), []
    for term in spec.get("banned", []):
        if term.lower() in low:
            out.append({"code": "ban", "severity": SEVERITY["ban"], "term": term})
    for term in spec.get("needs_evidence", []):
        if term.lower() in low and not ctx.get("evidence_backed", False):
            out.append({"code": "needs_evidence", "severity": SEVERITY["needs_evidence"], "term": term})
    for term in spec.get("requires_disclaimer", []):
        if term.lower() in low and not ctx.get("disclaimer_present", False):
            out.append({"code": "disclaimer", "severity": SEVERITY["disclaimer"], "term": term})
    return sorted(out, key=lambda f: -f["severity"])


def verdict(findings):
    return "PASS" if not findings else ("BLOCK" if findings[0]["severity"] >= 3 else "REVISE")


def matrix_check(copy, ctx, markets, rules, as_of_day):
    """同一条文案投放多市场：由最严市场定结论，但逐市场留痕——差异定位才是可执行信息。"""
    per = {m: check_copy(copy, ctx, m, rules, as_of_day) for m in markets}
    worst = max((verdict(v) for v in per.values()), key=lambda x: RANK[x])
    return worst, per


def run_demo():
    # 规则表数值/词表均为测试夹具，实际使用必须替换为合规 owner 维护并标注生效日期的版本
    rules = {
        "updated_day": 1,
        "markets": {
            "US": {"banned": ["cures"], "needs_evidence": ["clinically proven", "doctor recommended"],
                   "requires_disclaimer": ["for infants under 6 months"]},
            "DE": {"banned": ["cures", "guaranteed weight loss"], "needs_evidence": ["clinically proven"],
                   "requires_disclaimer": []},
            "UK": {"banned": ["cures"], "needs_evidence": ["doctor recommended"], "requires_disclaimer": []},
        },
    }
    as_of, empty = 20, {}

    v1, per1 = matrix_check("This formula cures colic.", empty, ["US", "DE", "UK"], rules, as_of)
    assert v1 == "BLOCK" and all(per1[m] for m in per1), "禁词在三个市场都应拦截"

    c2 = "Clinically proven comfort, doctor recommended."
    v2, per2 = matrix_check(c2, empty, ["US", "DE"], rules, as_of)
    assert v2 == "REVISE" and any(f["code"] == "needs_evidence" for f in per2["US"]), "缺证据要判 REVISE"
    v2b, per2b = matrix_check(c2, {"evidence_backed": True}, ["US", "DE"], rules, as_of)
    assert v2b == "PASS", f"豁免位传到位就不该误杀合规文案：{per2b}"

    c3 = "Suitable for infants under 6 months."
    assert matrix_check(c3, empty, ["US"], rules, as_of)[1]["US"][0]["code"] == "disclaimer"
    assert matrix_check(c3, {"disclaimer_present": True}, ["US"], rules, as_of)[0] == "PASS"

    v4, per4 = matrix_check("Soft and comfortable.", empty, ["US", "FR"], rules, as_of)
    assert v4 == "BLOCK" and per4["FR"][0]["code"] == "UNKNOWN_MARKET", "未配置市场必须拒判，不能默认放行"

    stale = dict(rules, updated_day=as_of - RULES_STALE_DAYS - 1)
    v5, per5 = matrix_check("Soft and comfortable.", empty, ["US"], stale, as_of)
    assert v5 == "BLOCK" and per5["US"][0]["code"] == "STALE_RULES", "规则表过期整体拒判"

    v6, per6 = matrix_check("Guaranteed weight loss in two weeks.", empty, ["US", "DE"], rules, as_of)
    assert v6 == "BLOCK" and not per6["US"] and per6["DE"], "该文案只在 DE 违规，最严市场定结论"

    blocked = sum(1 for v in (v1, v4, v5, v6) if v == "BLOCK")
    print(f"[✓] 多市场文案合规矩阵测试通过（6 组判定：{blocked} 组 BLOCK / 1 组 REVISE→补证据后 PASS；"
          f"禁词三市场全拦、DE 专有禁词只在 DE 命中；豁免位缺失判 REVISE 而非静默放行；"
          f"未配置市场与规则表过期均 fail closed）")


if __name__ == "__main__":
    run_demo()
```

**接真实系统时**：词表按目标市场法规原文由合规 owner 维护，每条规则带生效日期与出处；
判定输出接进素材发布流水线做**硬门禁**（BLOCK 不放行），而不是给运营一个"提示"。

---

## ④ 技能关联

- **前置**：[[Skill-Multi-Market-Compliance-Matrix-Ontology]]（先有市场×品类×义务的合规矩阵，本卡是文案维度的判定）
- **可组合**：[[Skill-Listing-AI-Copywriting]]（生成侧产出的豁免字段必须由本卡校验，否则大面积误杀或放行）
- **可组合**：[[Skill-Multilingual-Listing-Localization]]（本地化改写后再过矩阵，避免翻译把禁词带回来）
- **延伸**：[[Skill-Amazon-ToS-Compliance-Guardrail]]（平台条款与法规口径叠加时，取更严者）
- **可组合**：[[Skill-Marketing-Mix-Modeling]]（存根期原有关系，重建时按线上图谱回补）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算，词表与维护频率决定实际收益）：
  - 违规拦在投放前：一次跨市场素材整改通常涉及下架重做 + 投放窗口损失，
    按每季度 3 次规避估算，**年避免损失 ¥8~20 万**；
  - 逐市场差异清单让"只改 DE 版本"成为可能，替代全量重做，素材复用率提升；
  - fail-closed 设计把"新市场没规则"变成上线前的补齐动作，而不是上线后的漏审；
  - **年化综合 ROI：¥8~20 万**（不含平台处罚避免值）
- **实施难度**：⭐⭐⭐☆☆（逻辑不到 100 行；难在词表的合规维护责任与"生成侧必须带豁免字段"的流程约束）
- **优先级**：⭐⭐⭐⭐☆（多市场母婴品牌的高频动作，且宣称类违规后果不可逆）
