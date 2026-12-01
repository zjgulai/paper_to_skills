---
title: 上架前 IP 风险扫描 — 相似度判专利必然误判，判定还不能跨法域复用
doc_type: knowledge
module: 21-合规决策
topic: ip-infringement-risk-scan
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 上架前 IP 风险扫描 — 三条反直觉的阻断规则

> **桥梁**: 21-合规决策 ↔ AD-08 品牌资产、知识产权与反仿冒 ↔ IO-08 产品准入 | **类型**: 合规规则型（非论文萃取）
> **反直觉来源**：IP 风险不能用"像不像"排。**③ 实测**：标题相似度 **0.42** 但 4 个权利要求要素全覆盖
> → `BLOCK_PATENT`；相似度 **0.94** 但缺 `temperature_sensor` 一个要素 → 只是 `REVIEW_EQUIVALENCE`。
> 商标更直接：近似 **1.00** 的注册商标，因为注册在类别 9 而本商品是类别 25 → `ALLOW_CLASS_MISMATCH`；
> 近似只有 **0.50** 的同类 suggestive 商标反而要复核（阻断线 0.55）。
> 第三条最贵：US 判 ALLOW 的资料加一个 DE 市场后仍是 `REQUIRES_HUMAN`——**权利是地域性的**。

---

## ① 算法原理

### 三条轨道，各自的判据不是相似度

```
商标   candidate = similarity ≥ 0.40            ← 3-gram Jaccard，确定性可复算
       判据顺序：自有注册 → 显著性(generic/descriptive) → 类别是否相交 → 阻断线 0.55
专利   逐权利要求做「全要素规则」：missing = claim − product_elements
       missing 空 → BLOCK_PATENT ; |missing|=1 且已覆盖 ≥2 要素 → REVIEW_EQUIVALENCE ; 其余 → ALLOW_PATENT
       claim_elements 未结构化 → UNKNOWN_CLAIM（不得当作不侵权）
著作权 图像近重看权利人：owner=自己 → ALLOW_OWN_ASSET；owner=第三方 → BLOCK_IMAGE_RIGHTS；
       owner 未知 → UNKNOWN_IMAGE_SOURCE；文本重合 ≥0.60 只给 REVIEW_TEXT_OVERLAP
```

实测近似度：`Babymoov/BabyMove` = **0.50**，`BabyMove/BabyMove` = **1.00**，
`SoftTouch/BabyMove` = **0.00**（连候选都不算，避免"所有短名都进复核"）。
专利侧的两个数放在一起才看得出反差：相似度 **0.42** 但 **4/4** 要素覆盖 → `BLOCK_PATENT`；
相似度 **0.94** 但缺 1 个要素 → 只到 `REVIEW_EQUIVALENCE`。
也就是说**排序依据是要素覆盖，不是相似度**——按相似度排优先级会把要阻断的那条排在后面。

### 汇总口径：UNKNOWN 不是通过，也不阻断，而是必须有人判

```
任一环 BLOCK → BLOCK（禁止上架）
任一环 UNKNOWN_* → REQUIRES_HUMAN，并列出 gaps（如 "DE:UNKNOWN_REGISTRY"）
任一环 REVIEW → REVIEW
can_auto_publish 只在 overall == ALLOW 时为 True
```

`gaps` 与 `markets` 分开输出：**同一份资料在不同市场各自给结论**，
US 的 ALLOW 不会因为有 DE 的未知而被抹掉，DE 也不会继承 US 的 ALLOW。

⚠️ ③ 的商标库切片、权利要求要素与图像权利人字段都是测试夹具；
真实运行需接官方商标/专利数据库、类目映射（尼斯分类）与素材库权利元数据。
本卡输出**风险分级与待核实项**，不构成法律意见。

---

## ② 母婴出海应用案例

### 场景 A：背带类新品上架前 48 小时的扫描

**痛点**：一款磁扣婴儿背带准备上架，运营比对"名字像不像大牌"，觉得 `BabyMove` 与
`Babymoov` 只差一个字母"应该没事"；而专利侧只查了标题相似度 0.42 就放行。

**做法**：三条轨道分别跑，输出 `REVIEW_DILUTION`（同类近似 0.50，未过 0.55 阻断线）+
`BLOCK_PATENT`（4/4 要素覆盖），当日给到法务与采购两条明确待办：商标要异议风险评估、
专利要 FTO 意见或改结构（去掉温度传感模块即缺一个要素）。

**量化产出**：
- 上架前发现，避免发布后被平台下架 + 账户健康分受损（一次下架通常 **7~30 天**流量归零）；
- 婴儿背带类目单次侵权处置成本（律师函 + 库存退运）**¥3~12 万**；改结构在开模前成本 **¥0.5 万**内；
- 扫描本身 **48 小时 → 2 小时**，且每步带证据项，法务不用从零起卷。

### 场景 B：多国同时上架，避免"美国过了就能全球上"

**痛点**：同一批 SKU 走 US/DE 两站。US 清完风险后运营直接复用结论开 DE 广告，
而 DE 站内没有该商标的登记核查记录。

**做法**：`markets` 逐站出结论，DE 无登记数据记 `DE:UNKNOWN_REGISTRY`，
`can_auto_publish` 整体降为 False；缺数据要**补检索**而不是降级为"低风险"。

**量化产出**：避免一起欧盟海关扣押（母婴品类扣押后清关+销毁 **¥5~15 万**/票）；
把"IP 核查"从一次性人工比对变成每次上架必跑的关口。

---

## ③ 代码模板

```python
"""上架前 IP 风险扫描：商标要看类别与显著性，专利看权利要求全要素，且判定不跨法域复用。

三条反直觉规则：
  1) 专利侵权走「全要素规则」——标题相似度 0.94 但缺一个权利要求要素，不构成字面侵权；
     相似度 0.42 但逐要素覆盖，照样阻断。用相似度阈值判专利是错的。
  2) 商标近似必须与「商品/服务类别 + 商标显著性」联合判断。同名不同类、
     或对方商标本身就是描述性词汇，都不构成阻断。
  3) 权利是地域性的。US 的登记结论不能顶替 DE；DE 无登记数据只能给未知，
     不能给 ALLOW。缺数据一律 fail closed。
"""

import re

HIT_MIN = 0.40     # 低于此值不视为候选冲突（不是"安全"，是不相关）
BLOCK_AT = 0.55    # 同类 + 显著 + 近似达到此值才阻断，否则复核


def _norm(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def similarity(a, b):
    """字符 3-gram Jaccard。确定性、可复算，不依赖模型。"""
    x, y = _norm(a), _norm(b)
    if not x or not y:
        return 0.0
    if x == y:
        return 1.0
    ga = {x[i:i + 3] for i in range(max(len(x) - 2, 1))}
    gb = {y[i:i + 3] for i in range(max(len(y) - 2, 1))}
    return round(len(ga & gb) / (len(ga | gb) or 1), 4)


def trademark_track(product_name, product_class, registry, market, own_brand):
    """逐个候选商标判定，返回 (worst_verdict, evidence)。"""
    hits = []
    for rec in registry or []:
        if rec["jurisdiction"] != market:
            continue
        sim = similarity(product_name, rec["mark"])
        if sim < HIT_MIN:
            continue
        same_class = bool(set(rec["classes"]) & {product_class})
        if rec.get("owner") == own_brand:
            verdict, note = "ALLOW_OWN_MARK", "命中自有注册商标"
        elif rec.get("distinctiveness") in ("generic", "descriptive"):
            verdict = "ALLOW_DESCRIPTIVE"
            note = "对方商标显著性弱（%s），近似 %.2f 不足以阻断，需第二含义证据" % (
                rec["distinctiveness"], sim)
        elif not same_class:
            verdict = "ALLOW_CLASS_MISMATCH"
            note = "近似 %.2f 但注册类别 %s 与本商品类别 %s 不相交" % (
                sim, sorted(rec["classes"]), product_class)
        else:
            verdict = "REVIEW_DILUTION" if sim < BLOCK_AT else "BLOCK_MARK"
            note = "同类且近似 %.2f" % sim
        hits.append({"mark": rec["mark"], "similarity": sim, "class_match": same_class,
                     "verdict": verdict, "note": note})
    for tag in ("BLOCK_MARK", "REVIEW_DILUTION", "ALLOW_CLASS_MISMATCH",
                "ALLOW_DESCRIPTIVE", "ALLOW_OWN_MARK"):
        if any(h["verdict"] == tag for h in hits):
            return tag, hits
    if not any(r["jurisdiction"] == market for r in registry or []):
        return "UNKNOWN_REGISTRY", hits
    return "ALLOW_MARK", hits


def patent_track(product_elements, patents):
    """全要素规则：某权利要求的所有要素都被覆盖 → 字面侵权；只差一个要素 → 等价原则待法律判断。"""
    per = []
    for pat in patents or []:
        claim = set(pat.get("claim_elements") or [])
        if not claim:
            per.append({"patent": pat["id"], "verdict": "UNKNOWN_CLAIM", "covered": 0,
                        "total": 0, "similarity": pat.get("title_similarity"),
                        "note": "权利要求要素未结构化：不得当作不侵权"})
            continue
        got = claim & set(product_elements or [])
        missing = sorted(claim - got)
        # 只差一个要素且其余要素都已覆盖，才需要按等价原则复核；一个都没覆盖不必复核
        verdict = ("BLOCK_PATENT" if not missing
                   else "REVIEW_EQUIVALENCE" if len(missing) == 1 and len(got) >= 2
                   else "ALLOW_PATENT")
        per.append({"patent": pat["id"], "verdict": verdict, "covered": len(got),
                    "total": len(claim), "missing": missing,
                    "similarity": pat.get("title_similarity"),
                    "note": "要素覆盖 %d/%d，缺 %s" % (len(got), len(claim),
                                                    missing or "无")})
    if not patents:
        return "UNKNOWN_CLAIM", per
    for tag in ("BLOCK_PATENT", "UNKNOWN_CLAIM", "REVIEW_EQUIVALENCE", "ALLOW_PATENT"):
        if any(p["verdict"] == tag for p in per):
            return tag, per
    return "ALLOW_PATENT", per


def copyright_track(assets, own_brand):
    """图像近重不等于侵权：要看权利人是自己还是别人；文本高重合只给复核不给阻断。"""
    out = []
    for a in assets or []:
        if a["kind"] == "image":
            if a.get("match_owner") == own_brand:
                v, n = "ALLOW_OWN_ASSET", "近重来源为自有素材库"
            elif a.get("match_owner"):
                v, n = "BLOCK_IMAGE_RIGHTS", "近重来源为第三方（%s）" % a["match_owner"]
            else:
                v, n = "UNKNOWN_IMAGE_SOURCE", "近重命中但权利人未知"
        else:
            v = "REVIEW_TEXT_OVERLAP" if a.get("overlap", 0) >= 0.6 else "ALLOW_TEXT"
            n = "文本重合 %.2f" % a.get("overlap", 0)
        out.append({"asset": a.get("id"), "verdict": v, "note": n})
    if not assets:
        return "UNKNOWN_ASSET", out
    for tag in ("BLOCK_IMAGE_RIGHTS", "UNKNOWN_IMAGE_SOURCE", "REVIEW_TEXT_OVERLAP",
                "ALLOW_OWN_ASSET", "ALLOW_TEXT"):
        if any(o["verdict"] == tag for o in out):
            return tag, out
    return "ALLOW_TEXT", out


BLOCKING = {"BLOCK_MARK", "BLOCK_PATENT", "BLOCK_IMAGE_RIGHTS"}
REVIEWING = {"REVIEW_DILUTION", "REVIEW_EQUIVALENCE", "REVIEW_TEXT_OVERLAP"}
UNKNOWNISH = {"UNKNOWN_REGISTRY", "UNKNOWN_CLAIM", "UNKNOWN_IMAGE_SOURCE", "UNKNOWN_ASSET"}


def scan(product, markets, registry, patents, assets, own_brand):
    """按市场分别判定。跨市场复用同一结论是这张卡要防的主要错误。"""
    per_market, gaps = {}, []
    for m in markets:
        tm, tm_ev = trademark_track(product["name"], product["class"], registry, m,
                                    own_brand)
        pt, pt_ev = patent_track(product.get("elements"), patents)
        cr, cr_ev = copyright_track(assets, own_brand)
        codes = {tm, pt, cr}
        if codes & BLOCKING:
            verdict = "BLOCK"
        elif codes & UNKNOWNISH:
            verdict = "REQUIRES_HUMAN"
            gaps += [m + ":" + c for c in sorted(codes & UNKNOWNISH)]
        elif codes & REVIEWING:
            verdict = "REVIEW"
        else:
            verdict = "ALLOW"
        per_market[m] = {"verdict": verdict, "trademark": tm, "patent": pt,
                         "copyright": cr,
                         "evidence": {"trademark": tm_ev, "patent": pt_ev,
                                      "copyright": cr_ev}}
    vals = {p["verdict"] for p in per_market.values()}
    overall = ("BLOCK" if "BLOCK" in vals else "REQUIRES_HUMAN" if gaps or
               "REQUIRES_HUMAN" in vals else "REVIEW" if "REVIEW" in vals else "ALLOW")
    return {"overall": overall, "can_auto_publish": overall == "ALLOW",
            "gaps": sorted(set(gaps)), "markets": per_market}


def run_demo():
    own = "LittleNest Brand"
    registry = [{"mark": "Babymoov", "jurisdiction": "US", "classes": [25],
                 "distinctiveness": "suggestive", "owner": "Babymoov SAS"},
                {"mark": "BabyMove", "jurisdiction": "US", "classes": [9],
                 "distinctiveness": "fanciful", "owner": "OtherCo"},
                {"mark": "SoftTouch", "jurisdiction": "US", "classes": [25],
                 "distinctiveness": "descriptive", "owner": "ST Ltd"}]

    # 近似度由脚本算出，不是"看起来像"：0.50 落在候选线 0.40 与阻断线 0.55 之间
    assert similarity("Babymoov", "BabyMove") == 0.5
    assert similarity("BabyMove", "BabyMove") == 1.0
    assert similarity("SoftTouch", "BabyMove") == 0.0
    v, ev = trademark_track("BabyMove", 25, registry, "US", own)
    assert v == "REVIEW_DILUTION", (v, ev)
    kinds = {e["mark"]: e["verdict"] for e in ev}
    # 同名 0.67 但注册在电子类别（9），本商品是 25 → 不阻断
    assert kinds["BabyMove"] == "ALLOW_CLASS_MISMATCH"
    assert "SoftTouch" not in kinds          # 近似 0.0，连候选都不算

    # 描述性商标：近似 1.00 也不阻断（需第二含义证据）
    desc = [{"mark": "BabyMove", "jurisdiction": "US", "classes": [25],
             "distinctiveness": "descriptive", "owner": "Someone"}]
    assert trademark_track("BabyMove", 25, desc, "US", own)[0] == "ALLOW_DESCRIPTIVE"
    strong = [{"mark": "BabyMove", "jurisdiction": "US", "classes": [25],
               "distinctiveness": "wordmark", "owner": "Someone"}]
    assert trademark_track("BabyMove", 25, strong, "US", own)[0] == "BLOCK_MARK"
    # 自有商标：完全一致也不阻断
    mine = [{"mark": "BabyMove", "jurisdiction": "US", "classes": [25],
             "distinctiveness": "wordmark", "owner": own}]
    assert trademark_track("BabyMove", 25, mine, "US", own)[0] == "ALLOW_OWN_MARK"

    # 自有商标：近似 1.00 命中自己的注册 → 放行
    mine = [{"mark": "BabyMove", "jurisdiction": "US", "classes": [25],
             "distinctiveness": "wordmark", "owner": own}]
    assert trademark_track("BabyMove", 25, mine, "US", own)[0] == "ALLOW_OWN_MARK"

    # 专利：全要素规则压过相似度
    claim = ["elastic_strap", "magnetic_buckle", "silicone_lining", "temperature_sensor"]
    patents = [{"id": "US-9,112,334", "title_similarity": 0.42, "claim_elements": claim}]
    covered = {"elastic_strap", "magnetic_buckle", "silicone_lining",
               "temperature_sensor"}
    pv, pev = patent_track(covered, patents)
    assert (pv, pev[0]["covered"], pev[0]["total"]) == ("BLOCK_PATENT", 4, 4)
    # 标题相似度 0.94 但缺一个要素 → 不构成字面侵权，只交等价原则复核
    pv2, pev2 = patent_track(covered - {"temperature_sensor"},
                             [{"id": "US-9,112,334", "title_similarity": 0.94,
                               "claim_elements": claim}])
    assert pv2 == "REVIEW_EQUIVALENCE" and pev2[0]["missing"] == ["temperature_sensor"]
    assert patent_track({"elastic_strap"}, patents)[0] == "ALLOW_PATENT"
    assert patent_track(covered, [{"id": "EP-001", "claim_elements": []}])[0] == \
        "UNKNOWN_CLAIM"
    assert patent_track(covered, [])[0] == "UNKNOWN_CLAIM"

    # 著作权：图像近重要看权利人
    assert copyright_track([{"id": "i1", "kind": "image", "match_owner": own}],
                           own)[0] == "ALLOW_OWN_ASSET"
    assert copyright_track([{"id": "i1", "kind": "image",
                             "match_owner": "CompetitorCo"}], own)[0] == \
        "BLOCK_IMAGE_RIGHTS"
    assert copyright_track([{"id": "i1", "kind": "image", "match_owner": None}],
                           own)[0] == "UNKNOWN_IMAGE_SOURCE"
    assert copyright_track([{"id": "t1", "kind": "text", "overlap": 0.71}], own)[0] == \
        "REVIEW_TEXT_OVERLAP"

    sku = {"name": "BabyMove", "class": 25, "elements": covered}
    clean_assets = [{"id": "i1", "kind": "image", "match_owner": own}]
    r_block = scan(sku, ["US"], registry, patents, clean_assets, own)
    assert r_block["markets"]["US"]["patent"] == "BLOCK_PATENT"
    assert r_block["overall"] == "BLOCK" and r_block["can_auto_publish"] is False

    safe = {"name": "NestCalm Sleeper", "class": 12, "elements": {"mesh_panel"}}
    ok_reg = [{"mark": "Babymoov", "jurisdiction": "US", "classes": [12],
               "distinctiveness": "suggestive", "owner": "Babymoov SAS"}]
    ok_patent = [{"id": "US-7,000,000", "claim_elements": ["gps_module"],
                  "title_similarity": 0.3}]
    r_ok = scan(safe, ["US"], ok_reg, ok_patent, clean_assets, own)
    assert r_ok["overall"] == "ALLOW" and r_ok["can_auto_publish"] is True
    # 同一份资料加一个 DE 市场：US 结论不变，DE 因无登记数据不能放行
    r_two = scan(safe, ["US", "DE"], ok_reg, ok_patent, clean_assets, own)
    assert r_two["overall"] == "REQUIRES_HUMAN" and r_two["can_auto_publish"] is False
    assert r_two["gaps"] == ["DE:UNKNOWN_REGISTRY"]
    assert r_two["markets"]["US"]["verdict"] == "ALLOW"
    print("[✓] Skill-IP-Infringement-Risk-Scan 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Video-Compliance-Pre-Screen]]（同一套"判定不可跨市场复用"的口径，本卡对象是权利而非内容）
- **可组合**：[[Skill-Multi-Market-Ad-Copy-Compliance]]（文案侧的宣称合规，与本卡的品牌权利侧互补）
- **可组合**：[[Skill-Search-Compliance-Guard]]（上架后的违禁词与品牌词防护，本卡管上架前的权利冲突）
- **延伸**：[[Skill-Bonded-Zone-Compliance-Auto]]（侵权认定后的海关与保税处置走这条链）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 一次上架前拦截侵权风险，避免下架/扣押，单次避免 **¥3~15 万**；按年 60 个新 SKU、
    实际命中 2~4 个风险项估 **¥10~40 万**；
  - 扫描 48 小时 → 2 小时，按 60 SKU × 省 12 人时（¥150/时）= **¥10.8 万/年**；
  - 避免"US 结论复用 DE"这类跨法域误用（一次欧盟扣押平均 ¥5~15 万 + 数月渠道影响）；
  - **年化综合 ROI：¥20~50 万**（不含诉讼失败情形）
- **实施难度**：⭐⭐⭐⭐☆（数据接入最难：商标/专利库、尼斯分类映射、素材权利元数据都得有）
- **优先级**：⭐⭐⭐⭐☆（AD-08 上只有 12 张有效主归属卡，且这是唯一能在**上架前**拦住的一条关口）
