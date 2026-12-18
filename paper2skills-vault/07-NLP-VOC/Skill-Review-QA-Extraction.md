---
title: Review QA Extraction — 评论问答抽取（从评论隐含Q&amp;A生成FAQ）
doc_type: knowledge
module: 07-NLP-VOC
topic: review-qa-extraction
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Review-QA-Extraction

## ① 算法原理

买家在评论中隐含大量问答对：&#x27;我家宝宝6个月能用吗？用了3个月效果很好&#x27;→Q:6个月宝宝适用? A:适用。从海量评论中自动抽取这类隐含Q&amp;A，构建产品FAQ，提升Listing问答区质量和买家转化。

抽取分三步，每一步都是一个可判定的规则而不是"让模型读一遍"：

**第一步 问句识别**。句子含 `?` 且命中疑问线索（句首 wh-word / 情态助动词 can·does·is·will·should，中文侧是「适合…吗」式尾缀）才算提问。只靠 `?` 会把反问和感叹误收，只靠疑问词会把陈述句里的 "I asked whether…" 漏掉，两者取交集。

**第二步 槽位归一（去重的关键）**。把问句映射到有限的业务槽位（月龄适配 / 尺寸 / 材质安全 / 清洗消毒 / 兼容性 / 耐久与保修 / 安装），"can a 6 month old use it"、"is it for newborns"、"what age can the baby sit alone" 归为同一个 `age_fit`。支持度按**去重后的评论数**计，而不是字面问句数——否则同一句话的十种写法会把一个伪问题顶到榜首。支持度排序决定内容的生产优先级，这是一个可核对的量化排名，不是"我觉得这个important"。

**第三步 答案配对与分级**。问句之后第一句非疑问、含答案线索的句子作为其答案，并判极性（正面/负面）。跨评论聚合后，每个 slot 落入四类之一：Listing 已有官方答案（跳过）、评论里答得出且不矛盾（可直接生成 FAQ）、答不出或买家答案互相矛盾（需官方补答）、**安全类 slot（月龄适配、材质安全）无条件走强制复核分支**——买家说"能用"不能作为 6 个月婴儿用品的适配承诺，直接引用会把不合规表述写进详情页。

关键假设：评论语言以英文为主（中文需换疑问词表）；一个 slot 的业务含义稳定（换品类要重训词典）；买家答案的质量取决于评论者是否真的用过该场景。

## ② 母婴出海应用案例

**场景 1：Amazon US 辅食器具线的 Listing Q&A 补答清单**

- **业务问题**：婴儿辅食研磨碗 ASIN 的 Q&A 区只有卖家自己放的 4 条自问自答，而评论里每月都在重复问"6 个月能用吗""能不能煮沸消毒""是不是 BPA free"。没人答 → 买家转去开客服工单，或者跳去竞品。运营凭感觉先补了"尺寸"和"清洗"两条（③ 里即 `COVERED`），而真正被问最多的是月龄适配。
- **数据源**：品牌分析 Voice of the Customer / Review Insights 导出的评论正文（SP-API 不返回评论文本，评论只能走品牌分析或合规范围内的人工导出）+ 商品页现有 Q&A 导出（映射成 `COVERED` 集合）+ 客服工单标题（对齐 slot 口径）；评论只取到 ASIN 粒度，不留存买家身份。
- **决策动作**：③ 在 26 条评论上抽出 36 个隐含问题（1.38 问/条），归并成 7 个 slot，按支持度分档：`age_fit` 9 次提问（占全部问题 25%，最高频）与 `material_safety` 6 次进**安全强制复核**队列（不得直接引用买家答案，由产品+合规出官方口径）；`durability` 9 次里 6 次来自 ≤3 星评论 → 不是内容问题，转产品/采购查批次；`compatibility` 6 次买家答案互相矛盾（3 条负面）→ 官方补一条兼容清单；`assembly` 覆盖率 100% 且不矛盾 → 直接生成 FAQ 进 A+ 模块。
- **可核对量级**：按 120 个在售 ASIN、单 ASIN 年 600 条评论外推 → 年约 **99,692 个隐含问题**，其中 **83%** 落在未覆盖或答案矛盾的 slot，按 25% 转成咨询 → **20,769 次无人应答的客服工单/年**。

**场景 2：TikTok Shop 欧洲新渠道的答疑短视频与客服 macro 补录**

- **业务问题**：抖店评论 + 飞鸽私信里同样的问题反复出现（"新生儿能躺吗""收纳能折吗"），直播间没答、详情页没写，客服 macro 只挂了 12 条固定话术，与真实提问分布错位。
- **数据源**：抖店评论导出 + 飞鸽会话记录（聚合到 slot，不留存个人）+ 千川素材库标签（判断哪条问题已有视频答过）。
- **决策动作**：同一套归并结果直接产出三种物料——按支持度排序的前三 slot（`age_fit` 25% + `durability` 25% + `material_safety` 17% ≈ **67% 的隐含提问量**）排进 3 条答疑短视频脚本；`assembly` 类直接写进详情页 FAQ；安全类 slot 只走官方话术进 macro，买家答案仅作选题信号、不作答案来源。
- **可核对量级**：三条答疑物料覆盖 67% 的提问量，替代原先按人工经验配的 12 条 macro；缺口不补的部分（`washing`、`size_fit` 已在 Listing 覆盖）不占用内容产能。

**三轨验证** | 成本轨：词典 + 规则版零训练成本，首期 slot 词典与现网 Q&A 映射约 12 小时；换品类补词典 2 小时/品类；若接 LLM 提召回，按 99,692 问题/年 × 单次调用 $0.002 约 $200/年 | 合规轨：评论正文属买家个人数据，GDPR/《个保法》下只做 slot 级聚合、不留存可回溯到个人的组合字段，FAQ 上线前的引用句需去标识；**安全类 slot 的适配与材质承诺必须由官方检测口径出具，禁止引用买家答案**（③ 把这条写死成分支，不是靠人自觉） | 风险轨：词典漏召回使长尾 slot 消失（概率 30%，需定期抽查未被命中的问句占比）；支持度受刷单与评论噪声污染（概率 20%，清洗层与 ④ 前置的评论结构化抽取卡共用）；把买家答案当事实上线导致合规风险（概率 15%，本卡的安全分支即为此设计）

## ③ 代码模板

```python
"""Review QA Extraction（评论隐含问答抽取）— Python 标准库实现。

管线三步：
  1) 问句识别：句子含 ? 且命中疑问线索（wh-word / 助动词开头 / "适合…吗"），排除反问与纯感叹；
  2) 槽位归一：按词典把问句映射到业务 slot（月龄适配 / 尺寸 / 材质安全 / 清洗 / 兼容 / 耐久 / 安装），
     同一 slot 的不同字面（"can a 6 month old use it" vs "is it for newborns"）合并，支持度按**去重评论数**计；
  3) 答案配对与缺口：问句的下一非疑问句作为答案（带极性），跨评论聚合出 slot 级答案；
     slot 有支持度但评论里答不出、且 Listing 现有 Q&A 未覆盖 → 进补答清单（gap）。
安全相关 slot（月龄适配、材质安全）无条件优先，不受支持度排序影响。
"""
import re

# 现有 Listing Q&A 已覆盖的 slot（从亚马逊商品页 Q&A 区导出后人工映射）
COVERED = {"size_fit", "washing"}
SAFETY_SLOTS = {"age_fit", "material_safety"}
FX_USD_CNY = 7.1
CS_TICKET_USD = 2.8          # 单条重复咨询的客服处理成本（美元，含 macro 外的人工兜底）
REVIEWS_PER_ASIN_YEAR = 600  # 单 ASIN 年新增评论量（月均 50 条）
ASIN_COUNT = 120             # 需维护问答的在售 ASIN 数
ASK_TO_TICKET = 0.25         # 隐含问题里实际转成客服咨询的比例（② 用问卷口径估，此处取保守值）
RECOVER_RATE = 0.30          # 咨询者拿到答案后继续下单的比例（待 A/B 验证的假设，非实测）
AOV_USD = 42.0               # 母婴小件客单价（美元）
FAQ_MIN_COVERAGE = 0.6       # slot 答案覆盖率低于此值 → 评论答不齐，需官方补答

LEXICON = {
    "age_fit": ["month", "months", "newborn", "age", "old can", "weeks old", "toddler", "infant"],
    "size_fit": ["size", "fit", "cm", "inch", "inches", "weight", "lb", "too small", "too big"],
    "material_safety": ["material", "toxic", "bpa", "phthalate", "latex", "nickel", "food grade",
                        "safe for", "chemical", "odor"],
    "washing": ["wash", "clean", "dishwasher", "steril", "dryer", "hand wash"],
    "compatibility": ["compatible", "works with", "work with", "charger", "connector", "model",
                      "does it fit my", "app"],
    "durability": ["how long", "last", "break", "durabl", "warranty", "return", "sturdy"],
    "assembly": ["assemble", "install", "instruction", "setup", "put together", "battery replace"],
}
Q_CUE = re.compile(r"(?:^(?:can|does|do|is|are|will|should|what|which|how|is it|could)\b)|(?:适合.{0,8}吗)",
                   re.IGNORECASE)
A_CUE = re.compile(r"\b(yes|no|not |only|about|around|up to|cannot|can't|works|fits|isn't|"
                   r"i used|i've used|i bought|i put|recommend|avoid|check)\b", re.IGNORECASE)
NEG_CUE = re.compile(r"\b(no|not |can't|cannot|avoid|doesn't|don't|broke|unsafe|too small|"
                     r"too big|returned|disappointed)\b", re.IGNORECASE)
SPLIT = re.compile(r"(?<=[.!?])\s+")

CORPUS = [
    ("B0CR8K2LM1", 5, "My daughter is 7 months and she started using this puree bowl right away. "
                      "Can a 6 month old use it safely? Yes, it's fine from weaning age onwards."),
    ("B0CR8K2LM1", 4, "How long does the silicone lid last before it tears? Mine is still intact "
                      "after 5 months of daily boils."),
    ("B0CR8K2LM1", 3, "Is this BPA free? I could not find the material listed anywhere on the box. "
                      "Please check before giving it to a newborn."),
    ("B0CR8K2LM1", 5, "Does it fit my baby? My son is 11 months and the spoon head is still a bit "
                      "too big. What age is this really for? Around 9 months and up I'd say."),
    ("B0CR8K2LM1", 2, "Can it go in the dishwasher? Yes top rack only. I wish the answer was on "
                      "the listing."),
    ("B0CR8K2LN8", 5, "We bought this for our 5 week old. Is it safe for a newborn? Not really, "
                      "the recline is too flat without the insert."),
    ("B0CR8K2LN8", 4, "What is the weight limit in lb? Around 35 lb, so it outlasts most infant "
                      "seats. Will it work with a Chicco base? No, only our brand's connectors."),
    ("B0CR8K2LN8", 1, "How long does the battery last? About 2 hours, and it broke after 3 months. "
                      "Should I return it? I did, shipping back cost me $28."),
    ("B0CR8K2LN8", 5, "Is it easy to assemble? Instructions are pictures only but I put it together "
                      "in 10 minutes."),
    ("B0CR8K2LN8", 3, "Is the fabric toxic smelling? There was a chemical odor for two days, it "
                      "faded after washing. Can a 3 month old lie in it? Only with the newborn "
                      "insert, otherwise too flat."),
    ("B0CR8K2PQ3", 5, "My son is 13 months. Can a toddler use this carrier? Yes up to about 40 lb."),
    ("B0CR8K2PQ3", 4, "Does it work with the Philips Avent bottle? No, the connector is different. "
                      "Which models are compatible? Only the 2024 and later warmers."),
    ("B0CR8K2PQ3", 2, "How long does one charge last? Barely 3 feeds. Is there a warranty? Not "
                      "outside the US."),
    ("B0CR8K2PQ3", 5, "Is it food grade silicone? Yes, FDA listed. Can I sterilize it in boiling "
                      "water? Yes, 5 minutes max."),
    ("B0CR8K2PQ3", 3, "What age can the baby sit in this alone? Around 8 months when they can sit "
                      "unaided. My girl was 9 months."),
    ("B0CR8K2RT5", 5, "Perfect for our 6 month old starting solids. Can a 6 month old handle the "
                      "spoon? Yes, the handle is short enough."),
    ("B0CR8K2RT5", 4, "Is the size adjustable? Yes, 3 positions from 60 to 75 cm."),
    ("B0CR8K2RT5", 1, "Does it fit my 2019 stroller frame? No. I had to return it. Are the "
                      "adapters sold separately? They are, but only in the US store."),
    ("B0CR8K2RT5", 5, "How long until it arrives to Germany? 6 days, faster than I expected."),
    ("B0CR8K2RT5", 4, "Is the padding washable? Yes, remove 2 screws and machine wash cold."),
    ("B0CR8K2RT5", 2, "Is it safe for a teething baby? The silicone is fine but two small parts "
                      "came loose, so I would watch a newborn around it."),
    ("B0CR8K2W7D", 5, "My baby is 4 months. What age should I start tummy time with this mat? "
                      "From day one, 5 minutes a session."),
    ("B0CR8K2W7D", 3, "Does the arch break easily? Mine snapped after 2 months. Is it under "
                      "warranty? The arch is a consumable, so no."),
    ("B0CR8K2W7D", 5, "Can it be wiped clean? Yes, alcohol free wipes only. Does it work with the "
                      "Tuya app? No, it is not a smart mat."),
    ("B0CR8K2W7D", 4, "Is there any latex in it? No latex, and no nickel in the clips either."),
    ("B0CR8K2W7D", 5, "How long does the mat stay flat? About a year of daily use before the "
                      "edges curl. Should I fold it for storage? Only flat, folds leave marks."),
]


def sentences(text):
    return [s.strip() for s in SPLIT.split(text) if s.strip()]


def slot_of(sentence):
    """一句话可命中多个 slot（"does it fit my 2019 stroller" 既是尺寸也是兼容），按字典序返回。"""
    low = " " + sentence.lower() + " "
    return sorted(name for name, cues in LEXICON.items() if any(c in low for c in cues))


def answer_of(sents, i):
    """问句后第一句非疑问、含答案线索的句子即为答案，附极性。"""
    if i + 1 >= len(sents):
        return None
    nxt = sents[i + 1]
    if "?" in nxt or len(nxt.split()) < 3 or not A_CUE.search(nxt):
        return None
    return nxt, ("negative" if NEG_CUE.search(nxt) else "positive")


def extract(corpus):
    qa, n_q = [], 0
    for rid, (asin, star, text) in enumerate(corpus):
        sents = sentences(text)
        for i, s in enumerate(sents):
            if "?" not in s or not Q_CUE.search(s):
                continue
            slots = slot_of(s)
            if not slots:
                continue
            n_q += 1
            ans = answer_of(sents, i)
            for slot in slots:
                qa.append({"rid": rid, "asin": asin, "star": star, "slot": slot, "q": s,
                           "a": ans[0] if ans else None,
                           "polarity": ans[1] if ans else None})
    return qa, n_q


def aggregate(qa):
    """slot 级合并：asked = 提问次数，review_count = 涉及的去重评论数。"""
    out = {}
    for row in qa:
        d = out.setdefault(row["slot"], {"asked": 0, "answered": 0, "reviews": set(),
                                         "answers": set(), "neg": 0, "bad": 0})
        d["asked"] += 1
        if row["star"] <= 3:          # 差评里的提问＝退货/差评根因候选，单独计数用于排序
            d["bad"] += 1
        d["reviews"].add(row["rid"])
        if row["a"]:
            d["answered"] += 1
            d["answers"].add(row["a"])
        if row["polarity"] == "negative":
            d["neg"] += 1
    for d in out.values():
        d["review_count"] = len(d["reviews"])
        d["coverage"] = d["answered"] / d["asked"]
        d["conflict"] = d["answered"] > 0 and d["neg"] / d["answered"] >= 1 / 3
    return out


def main():
    qa, n_q = extract(CORPUS)
    slots = aggregate(qa)
    n_asin = len({c[0] for c in CORPUS})

    print(f"语料 {len(CORPUS)} 条评论 / {n_asin} 个 ASIN → 隐含问题 {n_q} 个"
          f"（{n_q / len(CORPUS):.2f} 问/条），归并为 {len(slots)} 个 slot")
    order = sorted(slots, key=lambda s: (-slots[s]["asked"], s))
    faq, gaps, review = [], [], []
    for slot in order:
        d = slots[slot]
        if slot in COVERED:
            tag = "Listing 已覆盖"
        elif slot in SAFETY_SLOTS:
            tag = "安全类，强制官方复核（不得直接引用买家答案）"
            review.append(slot)
        elif d["coverage"] >= FAQ_MIN_COVERAGE and not d["conflict"]:
            tag = "可直接生成 FAQ"
            faq.append(slot)
        else:
            tag = "需官方补答（" + ("答案互相矛盾）" if d["conflict"] else "评论答不齐）")
            gaps.append(slot)
        print(f"  {slot:15s} 提问 {d['asked']:2d} 次 / 涉及 {d['review_count']:2d} 条 / "
              f"答案覆盖 {d['coverage']:2.0%} / 负面答案 {d['neg']:d} 条 / ≤3 星提问 {d['bad']:d} 条"
              f" → {tag}")

    need = sorted(set(gaps) | set(review))
    print(f"可直接生成 FAQ：{faq}｜需官方补答：{gaps}｜安全复核：{review}")
    gap_share = sum(slots[s]["asked"] for s in need) / n_q
    print(f"最高频 slot「{order[0]}」占全部隐含问题的 {slots[order[0]]['asked'] / n_q:.0%}；"
          f"需补答/复核的 {len(need)} 个 slot 合计占问题量 {gap_share:.0%}")

    annual_q = REVIEWS_PER_ASIN_YEAR * (n_q / len(CORPUS)) * ASIN_COUNT
    tickets = annual_q * gap_share * ASK_TO_TICKET
    ticket_cost = tickets * CS_TICKET_USD
    recovered = tickets * RECOVER_RATE * AOV_USD
    print(f"外推：年 {ASIN_COUNT} 个 ASIN 共约 {annual_q:,.0f} 个隐含问题，"
          f"其中 {gap_share:.0%} 落在需补答/复核的 slot，按 {ASK_TO_TICKET:.0%} 转成咨询 → "
          f"{tickets:,.0f} 次无人应答的客服工单")
    print(f"    下限＝省下的重复工单成本 ${ticket_cost:,.0f}/年（{CS_TICKET_USD} 美元/单）；"
          f"上限＝再按 {RECOVER_RATE:.0%} 咨询者拿到答案后下单（{AOV_USD:.0f} 美元客单价，"
          f"待 A/B 验证）${recovered:,.0f} → 合计 ${ticket_cost + recovered:,.0f}/年，"
          f"约 {ticket_cost * FX_USD_CNY / 10000:.0f}–{(ticket_cost + recovered) * FX_USD_CNY / 10000:.0f} 万元")

    assert n_q >= 15 and n_q / len(CORPUS) > 0.8, f"问题密度异常: {n_q}"
    assert len(slots) == 7, f"归并后 slot 数应为 7，实得 {len(slots)}"
    assert set(faq) | set(gaps) | set(review) | COVERED == set(slots), "每个 slot 必须落到四类之一"
    assert not (set(faq) & set(review)) and not (set(gaps) & COVERED)
    assert all(slots[s]["coverage"] >= FAQ_MIN_COVERAGE and not slots[s]["conflict"] for s in faq)
    assert all(slots[s]["coverage"] < FAQ_MIN_COVERAGE or slots[s]["conflict"] for s in gaps)
    assert review == sorted(SAFETY_SLOTS) and gaps == ["durability", "compatibility"]
    assert faq == ["assembly"] and "age_fit" in order[:1]
    assert "age_fit" in slots and slots["age_fit"]["asked"] == max(
        d["asked"] for d in slots.values()), "月龄适配应是最高频 slot"
    assert "size_fit" not in faq and "washing" not in faq, "已覆盖 slot 不该重复进 FAQ 清单"
    assert 20000 < ticket_cost < 60000 and 200000 < recovered < 350000, f"外推量级异常: {ticket_cost:,.0f}/{recovered:,.0f}"

    print("[✓] Skill-Review-QA-Extraction 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-LLM-Review-Structured-Extraction]] — 前置：同走评论结构化拆解，复用其 JSON 抽取管线
- [[Skill-InstructUIE-Unified-Information-Extraction]] — 可组合：统一指令抽取框架直接承载 Q/A 槽位抽取

## ⑤ 商业价值评估

- **ROI 预估**：年化影响区间 **$5.8 万–32.0 万美元（约 41–227 万元）**。下限是可直接核对的客服成本：③ 实测缺口占隐含问题的 83%，外推 120 个 ASIN × 600 条评论 × 1.38 问/条 × 83% × 25% 转咨询 = **20,769 单/年 × $2.8 = $58,154**；上限再叠加"拿到答案后 30% 咨询者继续下单、客单价 $42"的假设（**该转化率提升未经验证，需 A/B 复核**）= $261,692 GMV
- **实施难度**：⭐⭐（词典 + 正则 + 聚合，纯标准库可跑，无训练、无外部依赖；接 LLM 提升长尾召回才升到 ⭐⭐⭐）
- **优先级**：**中高** — 抽取本身便宜，且产出是可直接排期的内容清单（本例 4 个补答/复核 slot + 1 个可直接生成 FAQ），其中安全类（`age_fit` 占问题量 25%、`material_safety`）属合规必查项，不能等；`durability` 的 9 次提问里 6 次来自 ≤3 星评论，等于顺带把差评根因筛了出来
- **评估依据**：③ 在 26 条评论 / 5 个 ASIN 上抽出 36 个隐含问题（1.38 问/条）、归并 7 个 slot；`age_fit` 9 次（25%）、`durability` 9 次、`compatibility` 与 `material_safety` 各 6 次、`size_fit` 与 `washing` 各 4 次（已在 Listing 覆盖故排除）、`assembly` 1 次；需补答/复核的 4 个 slot 合计占问题量 83%，据此线性外推得 99,692 问题/年与 20,769 工单/年，工单单价与咨询转化率是②声明的参数假设，其余数字均由脚本打印可复算
