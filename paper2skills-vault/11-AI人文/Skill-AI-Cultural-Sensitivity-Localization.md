---
title: 跨市场文化敏感性本地化 — 同一条文案 US 放行、JP 与 SA 必须改
doc_type: knowledge
module: 11-AI人文
topic: ai-cultural-sensitivity-localization
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-030
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 跨市场文化敏感性本地化 — 同一条文案 US 放行、JP 与 SA 必须改

> **依据**：文化规则表由运营 / 本地化团队人工维护并版本化，随市场与宗教习俗变化更新；本卡只做「按表执行 + 缺信息拒判」，不内置法律结论、不代替当地合规意见。
> **桥梁**: 11-AI人文 ↔ AD-03 内容表达 ↔ SP-01 新市场 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：文化敏感性不是「有没有敏感词」，而是「命中之后按哪个市场、什么场合、什么来源判」。③ 实测：同一条文案在 **US 判 PASS**，在 **JP 判 BLOCK**、**SA 判 BLOCK**；其中 JP 的「纯白礼盒」既不是放行也不是拦截，而是 **REVIEW_UNKNOWN_CONTEXT 拒判**（白在喜事与丧仪都能出现）；「明胶」同一段文字在 SA，**来源未声明时拒判、牛源已认证时 PASS、猪源时 BLOCK**；市场不在配置表里一律 **UNKNOWN_MARKET**，不按最宽标准放行。

---

## ① 算法原理

文化敏感性本地化的核心，是把「这句文案会不会冒犯某市场用户」从**评审者的跨文化经验**，换成一张**可版本化、可复算、可拒判**的规则表。它的判断单元不是整条文案的「文化分」，而是「市场 × 文化维度 × 命中词 → 处置动作」的四元组：规则由人维护，代码只做匹配与优先级裁决。

### 判据一：处置动作必须挂在市场维度上，不能做成全局敏感词表

规则以 `market` 为第一索引（③ 实测配置 4 个市场、共 **9 条规则**：US 2 / JP 3 / SA 3 / DE 1）。同一条素材跑四个市场，结论是 **US PASS、JP BLOCK、SA BLOCK、DE REVIEW** —— 四个结果彼此不同。这正是「判定不可跨市场复用」：把 US 过审的文案直接投 JP，等于把一条已判定合格的素材原样送进拦截区。③ 里 JP 命中 **3 条**（独立入睡 BLOCK、四件套 REVIEW、纯白礼盒 拒判），SA 命中 **1 条**（猪源明胶 BLOCK），US 命中 **2 条**但全是 ALLOW，故 US 为 PASS。

### 判据二：命中要认领文本区间，长词优先，避免同源词被重复计

「猪源明胶」里含「明胶」。如果按词逐个匹配再叠加，SA 会对同一处文本同时报出「猪源明胶（具体禁忌）」与「明胶（需溯源）」两条，把一处问题计两次。③ 的做法是先把 term 按长度降序、再按规则 id 排序（**不使用 `set` 迭代序、不使用 str `hash()`**，故三个 `PYTHONHASHSEED` 输出逐字节一致），长词先认领 span，被认领区间内的短词直接跳过。因此 SA 在完整文案上只报 **1 条**，而把「明胶」单独成段的文本交给来源规则处理 —— 长词负责「确定禁忌」，短词负责「来源待考」，两者不互相污染。

### 判据三：信息不足时必须拒判，绝不回退成「按最宽标准放行」

这是本卡与普通敏感词过滤最大的分野，两条硬边界：

- **缺市场配置 → `UNKNOWN_MARKET`**。③ 断言 `SG`、`None`、大小写漂移的 `us` 三种输入全部得到 `UNKNOWN_MARKET` 且 `refuse=True`，并且**明确断言结果不等于 PASS**。默认放行是最危险的失败模式：新市场上线时规则表还没建，若系统沉默地判 PASS，等于把「未评估」伪装成「已通过」。
- **规则依赖未声明的变体 → 拒判**。③ 实测同一段「胶囊外壳使用明胶」在 SA 得到三种结论：来源未声明 → `REVIEW_UNKNOWN_VARIANT`、牛源已认证 → `PASS`、猪源 → `BLOCK`。这不是规则含糊，而是**同一文化内部本就不一致**（不同教派与认证体系对鱼源 / 牛源明胶、以及对认证认可度的处理并不相同），所以正确做法是把「来源」当成必填输入，缺了就拒判，而不是替用户挑一个口径。JP 的白色同理：白在神前式 / 婚礼是吉，在葬仪是丧，场合不声明就 `REVIEW_UNKNOWN_CONTEXT`。

### 严重度聚合与边界

四个市场的判定按 **BLOCK > 拒判 > REVIEW > PASS** 聚合（③ 实测 JP 虽含一条拒判与一条 REVIEW，整体仍判 BLOCK）。**恰好命中即计入**（判据是子串匹配，不做模糊相似度）——因为文化禁忌是离散事实而非相似度问题，把「像」当「是」会产生假拦。⚠️ 规则表与 fixture 是**测试夹具**（依据为跨文化营销与宗教习俗的公开常识条目），**真实上线须由本地化团队维护规则、逐市场版本化并定期复核**；本卡代码不构成合规审查、不代替当地专业意见、不产出「文化分」这类可被滥用的综合评分。

---

## ② 母婴出海应用案例

### 场景 A：一份新品 listing 文案要在四个市场复用 —— 先跑判据再决定改哪版

**业务问题**：母婴新品常由国内团队先出一版主文案（卖点、礼盒、材质），再「翻译 + 微调」投放到多个市场。跨文化的坑不在翻译质量，而在**同一句卖点在 A 市场是加分、在 B 市场是减分**。例如「越早独立入睡越好」在 US 契合主流育儿规范，在 JP 却与共睡（添い寝）传统相悖；「四件套」在 JP 因 4 与「死」同音需要复核；带白色系的礼盒在 JP 的场合语义未定时必须停。

**数据要求**：文案全文 + 目标市场；若规则涉及变体（场合 / 成分来源），还需该字段的声明值。

**做法**：用 ③ 的 `analyze()` 按市场逐份跑，输出 `status` 与逐条 `findings`（命中词 / 维度 / 动作），US / JP / SA / DE 四份结论并列。

**预期产出（量化）**：③ 实测同一份文案 **US=PASS / JP=BLOCK / SA=BLOCK / DE=REVIEW**；JP 命中 3 条（1 BLOCK + 1 REVIEW + 1 拒判）、SA 与 DE 各 1 条、US 2 条但均为 ALLOW。**业务价值**：把「跨市场复用文案」从人工逐市场过审，变成上线前一次性跑出「哪一版能投、哪一版必须换」；一次因文化冒犯导致的渠道下架或公关应对，成本量级远高于改一句文案。

### 场景 B：明胶 / 成分来源与缺市场配置 —— 拒判比错判便宜

**业务问题**：牙胶、胶囊、软糖类母婴品常含明胶。来源（猪源 / 牛源 / 鱼源）与认证状态决定它在穆斯林市场的可接受性，而这个判断**在同一文化内部也不统一**。同时新市场首发时规则表往往还没建好，系统若默认放行，等于把未评估当成已通过。

**数据要求**：文案全文 + 市场 + 成分来源声明（如 `gelatin_source`）；新市场还需先确认规则表是否已覆盖该市场。

**做法**：`analyze()` 对依赖变体的规则先查声明值；未声明或声明值不在表内即返回拒判；市场不在 `MARKETS` 内即返回 `UNKNOWN_MARKET` 且 `refuse=True`。

**预期产出（量化）**：③ 实测同一段「胶囊外壳使用明胶」在 SA 得到 **未声明=REVIEW_UNKNOWN_VARIANT / 牛源已认证=PASS / 猪源=BLOCK** 三种结论；`SG`、`None`、`us` 三种市场输入全部 **UNKNOWN_MARKET（refuse=True）**。
**业务价值**：把「成分来源」变成进入市场的必填字段，缺了就卡住而不是猜；同一文化内的分歧不再被一条规则抹平 —— 拒判虽然让流程多一步，但比按错口径放行后返工便宜得多。

---

## ③ 代码模板

```python
"""跨市场文化敏感性本地化评估器（母婴跨境，业务规则型）。

规则表由运营 / 本地化团队维护并版本化（随市场变化更新），本卡只做规则执行与拒判，
不内置法律结论、不代替当地合规意见。

三条必须在代码里体现的纪律：
  1) 同一条素材在不同市场可以一个放行、一个必须改（③ 实测：US PASS / JP+SA BLOCK）。
  2) 同一文化内部也不一致（来源 / 教派 / 场合差异）——规则依赖未声明的变体时必须拒判
     REVIEW_UNKNOWN_VARIANT / REVIEW_UNKNOWN_CONTEXT，不许一刀切。
  3) 缺市场配置必须 UNKNOWN_MARKET 拒判，绝不回退成「按最宽标准放行」。
"""

# ---------------------------------------------------------------- 规则表（人维护，版本化）
MARKET_RULES = {
    "US": [
        {"id": "us_autonomy_claim", "dimension": "parenting_norm",
         "terms": ["独立入睡", "自主睡眠"], "action": "ALLOW",
         "note": "美式育儿普遍推崇独立入睡，此宣称与主流规范一致（但仍不得作医疗承诺）"},
        {"id": "us_porcine_label", "dimension": "dietary",
         "terms": ["猪源明胶", "猪骨提取"], "action": "ALLOW",
         "note": "非文化禁忌，但须按标签法规如实标注动物来源"},
    ],
    "JP": [
        {"id": "jp_number_four", "dimension": "number_superstition",
         "terms": ["四件套", "4件套"], "action": "REVIEW",
         "note": "4 与「死」同音（tetraphobia），成套数量用 3 或 5 更稳"},
        {"id": "jp_autonomy_claim", "dimension": "parenting_norm",
         "terms": ["独立入睡", "自主睡眠"], "action": "BLOCK",
         "note": "日式共睡（添い寝）为主流，『越早独立睡越好』与当地育儿规范相悖，易冒犯"},
        {"id": "jp_white_occasion", "dimension": "color",
         "terms": ["纯白礼盒", "全白包装"], "variant_key": "occasion",
         "variants": {"gift": "ALLOW", "funeral": "BLOCK"},
         "note": "同一文化内白既用于喜（神前式 / 婚礼），也用于丧（葬仪）——场合未声明必须拒判"},
    ],
    "SA": [
        {"id": "sa_porcine", "dimension": "dietary",
         "terms": ["猪源明胶", "猪骨提取"], "action": "BLOCK",
         "note": "清真禁忌：猪源成分不可接受"},
        {"id": "sa_left_hand", "dimension": "gesture",
         "terms": ["左手拿食物", "左手递食"], "action": "BLOCK",
         "note": "食物场景中左手被视为不洁"},
        {"id": "sa_gelatin_source", "dimension": "dietary",
         "terms": ["明胶"], "variant_key": "gelatin_source",
         "variants": {"porcine": "BLOCK", "bovine_certified": "ALLOW",
                      "bovine_uncertified": "REVIEW", "fish": "ALLOW"},
         "note": "明胶来源不同处理不同（教派 / 认证认可度差异）——来源未声明时不许一刀切"},
    ],
    "DE": [
        {"id": "de_animal_welfare", "dimension": "animal_welfare",
         "terms": ["猪源明胶", "动物实验", "纯天然"], "action": "REVIEW",
         "note": "德国市场对动物福利与『纯天然』类宣称审查偏严"},
    ],
}

MARKETS = tuple(MARKET_RULES)  # 配置真值：只有在这里的市场才可判
UNKNOWN_MARKET = "UNKNOWN_MARKET"
UNKNOWN_VARIANT = "REVIEW_UNKNOWN_VARIANT"
UNKNOWN_CONTEXT = "REVIEW_UNKNOWN_CONTEXT"

# 求解优先级：BLOCK > 拒判(未知变体/场合) > REVIEW > PASS
_SEVERITY = {"BLOCK": 4, UNKNOWN_VARIANT: 3, UNKNOWN_CONTEXT: 3, "REVIEW": 2, "ALLOW": 1}


def _rules_for(market):
    """按 term 长度降序 + rule id 排序，保证长词先认领 span（确定性，不依赖 dict 顺序）。"""
    out = []
    for r in MARKET_RULES.get(market, []):
        for t in r["terms"]:
            out.append((-len(t), r["id"], t, r))
    out.sort(key=lambda x: (x[0], x[1], x[2]))
    return out


def _resolve_action(rule, asset):
    """规则若依赖变体，则取 asset 声明值；未声明 / 声明值不在表内 → 拒判。"""
    if "variants" in rule:
        key = rule["variant_key"]
        declared = asset.get(key)
        if declared is None or declared not in rule["variants"]:
            return UNKNOWN_VARIANT if key == "gelatin_source" else UNKNOWN_CONTEXT
        return rule["variants"][declared]
    return rule["action"]


def analyze(asset):
    """asset: {"market": <str>, "text": <str>, ...可选变体字段}。

    返回 {"market","status","refuse","findings":[...]}。
    市场不在配置真值内 → UNKNOWN_MARKET 且 refuse=True（不回退放行）。
    """
    market = asset.get("market")
    if market not in MARKETS:
        return {"market": market, "status": UNKNOWN_MARKET, "refuse": True, "findings": []}

    text = asset.get("text", "")
    claimed = []          # 已被长词认领的 span，避免「猪源明胶」里的「明胶」被重复计一次
    findings = []
    for _, rid, term, rule in _rules_for(market):
        start = 0
        while True:
            i = text.find(term, start)
            if i < 0:
                break
            span = (i, i + len(term))
            if not any(s < span[1] and span[0] < e for s, e in claimed):
                claimed.append(span)
                findings.append({"rule": rid, "term": term,
                                 "dimension": rule["dimension"],
                                 "action": _resolve_action(rule, asset)})
            start = i + len(term)

    # 去重规则层：同一 rule 只报一次（同词多次出现不重复计）
    seen, uniq = set(), []
    for f in sorted(findings, key=lambda x: (x["rule"], x["term"])):
        if f["rule"] not in seen:
            seen.add(f["rule"])
            uniq.append(f)

    if any(f["action"] == "BLOCK" for f in uniq):
        status = "BLOCK"
    elif any(f["action"].startswith("REVIEW_UNKNOWN") for f in uniq):
        status = next(f["action"] for f in uniq if f["action"].startswith("REVIEW_UNKNOWN"))
    elif any(f["action"] == "REVIEW" for f in uniq):
        status = "REVIEW"
    else:
        status = "PASS"
    return {"market": market, "status": status, "refuse": False, "findings": uniq}


def run_demo():
    # 同一份素材（母婴跨境 listing 文案），一次拷到四个市场
    manifest = {
        "text": "新年礼盒四件套｜纯白礼盒设计｜文案主张『宝宝越早独立入睡越好』"
                "｜附赠安抚牙胶（含猪源明胶）"
    }
    verdicts = {m: analyze({"market": m, **manifest}) for m in MARKETS}
    for m in ("US", "JP", "SA", "DE"):
        v = verdicts[m]
        detail = " / ".join("%s=%s" % (f["term"], f["action"]) for f in v["findings"]) or "无命中"
        print("%s -> %-4s  [%s]" % (m, v["status"], detail))

    # 断言一：同一条素材，US 放行，JP / SA 必须改 —— 判定不可跨市场复用
    assert verdicts["US"]["status"] == "PASS", verdicts["US"]
    assert verdicts["JP"]["status"] == "BLOCK", verdicts["JP"]
    assert verdicts["SA"]["status"] == "BLOCK", verdicts["SA"]
    assert verdicts["DE"]["status"] == "REVIEW", verdicts["DE"]
    assert verdicts["US"]["status"] != verdicts["JP"]["status"]

    # 断言二：具体数字 —— JP 3 条命中（含一条场合未声明的拒判）、US 2 条、SA/DE 各 1 条
    assert len(verdicts["JP"]["findings"]) == 3, verdicts["JP"]["findings"]
    assert len(verdicts["US"]["findings"]) == 2, verdicts["US"]["findings"]
    assert len(verdicts["SA"]["findings"]) == 1, verdicts["SA"]["findings"]  # 长词认领，不重复计
    assert len(verdicts["DE"]["findings"]) == 1, verdicts["DE"]["findings"]
    # JP 里『纯白礼盒』场合未声明 → 不是 ALLOW 也不是 BLOCK，而是拒判
    assert any(f["action"] == UNKNOWN_CONTEXT for f in verdicts["JP"]["findings"])

    # 断言三：同一文化内也不一致 —— 同一段文本、同一市场，随声明的来源不同而结论翻面
    gel = {"market": "SA", "text": "胶囊外壳使用明胶"}
    undeclared = analyze(gel)
    bovine = analyze({**gel, "gelatin_source": "bovine_certified"})
    porcine = analyze({**gel, "gelatin_source": "porcine"})
    assert undeclared["status"] == UNKNOWN_VARIANT, undeclared
    assert bovine["status"] == "PASS", bovine
    assert porcine["status"] == "BLOCK", porcine
    assert len({undeclared["status"], bovine["status"], porcine["status"]}) == 3
    print("SA 明胶同文：未声明=%s / 牛源已认证=%s / 猪源=%s"
          % (undeclared["status"], bovine["status"], porcine["status"]))

    # 断言四：缺市场配置必须拒判，绝不回退成「按最宽标准放行」
    for bad in ("SG", None, "us"):  # 含大小写漂移
        r = analyze({"market": bad, **manifest})
        assert r["status"] == UNKNOWN_MARKET and r["refuse"] is True, (bad, r)
        assert r["status"] != "PASS"
    print("未知市场 SG/None/us -> %s (refuse=True)" % UNKNOWN_MARKET)

    # 断言五：同一输入两次运行结论逐字相同（确定性，不依赖进程内 hash 种子）
    assert repr(analyze({"market": "JP", **manifest})) == repr(verdicts["JP"])

    print("[✓] Skill-AI-Cultural-Sensitivity-Localization 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Cross-Cultural-Content-Adaptation]]（同一套「US 过审不等于 DE / JP 过审」的口径；本卡是它在**文化与宗教禁忌**这一层的规则落地，前者管表达适配，后者管先拦后改）
- **可组合**：[[Skill-Multi-Market-Ad-Copy-Compliance]]（两者都在投放前拦截，但判据正交：广告合规管违禁宣称 / 资质，本卡管文化敏感；同一条素材要两张表都过）
- **延伸**：[[Skill-Multi-Market-Compliance-Matrix-Ontology]]（把「市场 × 维度 → 处置」的规则表升级为可维护的本体，本卡的 `MARKET_RULES` 是其最小可行形态，适合直接迁入）
- **可组合**：[[Skill-Cross-Cultural-AI-Bias-Correction]]（本卡暴露「同一市场内部不一致」——如明胶来源、白色场合——正是跨文化偏差校正要处理的样本；两者共用「不许用单一阈值抹平内部差异」的纪律）

---

## ⑤ 商业价值评估

- **ROI 预估（写成算式 + 口径）**：
  - 口径一（避免跨市场返工）：一次素材因文化冒犯导致的返工 = 文案 + 本地化 + 渠道重审约 **2 人日**，按综合人力 **¥1,200/人日** 计 → `2 * 1200 = ¥2,400/次`；若每月因跨市场复用被判需改的素材按 30 份估 → `30 * 2400 * 12 ≈ ¥86 万/年`。**该数字依赖「每月 30 份」的假设，属本卡未验证项之一**。
  - 口径二（避免渠道下架 / 公关处置）：一次因文化冒犯引发的渠道下架或应对，处置成本常在 **¥10~100 万**量级 —— 本卡**不把它计入**上面的年化数字（缺真实案例成本，不可估但不为零）。
  - 口径三（新市场首发提速）：规则表建成后，新文案可机器预筛，把「逐市场人工过审」压缩为「只处理命中项」；提速幅度取决于命中率，**需接入真实文案库才能定量，当前未验证**。
  - **年化综合 ROI（仅口径一，可复算部分）：≈ ¥86 万**；口径二、三为**未验证项**，不计入数字，避免把「口径」写成「结论」。
- **实施难度**：⭐⭐☆☆☆（代码是纯函数 + 一张规则表；难在**规则由谁维护、多久随市场与宗教习俗复核一次**，以及变体字段（成分来源 / 场合）能否在上游流程里收集齐）
- **优先级**：⭐⭐⭐⭐☆（母婴跨境的 SKU 天然要铺多市场，文案复用是常态；缺这一层会让「同一文案多市场投放」持续在生产线上制造文化风险，且拒判缺口一旦被默认放行填掉，问题会推迟到渠道侧爆发）
- **评估依据**：③ 的真实 stdout（US=PASS / JP=BLOCK / SA=BLOCK / DE=REVIEW；JP 3 条含 1 条 `REVIEW_UNKNOWN_CONTEXT`、US 2 条、SA/DE 各 1 条；SA 明胶同文三结论；`SG`/`None`/`us` 全判 `UNKNOWN_MARKET`）+ 跨文化营销与宗教习俗的公开常识条目；ROI 口径一为可复算人力估算，口径二 / 三为已标注的未验证项。
