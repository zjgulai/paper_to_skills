---
title: Skill-Competitive-VOC-Benchmarking — 竞品VOC横向对标（评论主题差异分析）
doc_type: knowledge
module: 07-NLP-VOC
topic: competitive-voc-benchmarking
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-006
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Skill-Competitive-VOC-Benchmarking — 竞品VOC横向对标（评论主题差异分析）

> **依据**：以「品牌内主题占比 + 主题好评率」为基准的竞品评论对标口径，取法自 VOC 主题建模与竞争差异分析的通行做法（主题聚类 + 情感分组 + 差异矩阵）。本卡不引用具体论文，判定阈值 `MIN_N=200` 与 `GAP=0.15` 是自定参数，须按自家类目实测校准。
> **桥梁**: 07-NLP-VOC ↔ IO-02 客户声音洞察 ↔ C-018 消费者需求洞察 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：评论量差 4 倍时，「比绝对条数」与「比占比」会给出**相反**结论——自有品牌差评 1,200 条看起来比竞品的 950 条更糟，但换成占比是 6.00% 对 19.00%，真正糟的是竞品；平均每 5 个竞品差评里就有 1 个指向同一个维度。而且「竞品某主题好评多」本身不是该抄的理由，得先看我方在同主题上是不是也已经高满意。
> ③ 实测：自有 20,000 条 / 竞品 5,000 条语料上判出 `ADVANTAGE 3 / PARITY 3 / OPPORTUNITY 1 / INSUFFICIENT_N 1`；NOISE 主题绝对条数 1,200 vs 950（朴素结论 `OWN_WORSE`）而占比 6.00% vs 19.00%（真实结论 `COMP_WORSE`）；SUCTION 竞品好评率 0.90 高于我方 0.88，仍被判 `PARITY`（无改进必要）；SERVICE 因自有样本 n=100 < 200 被标 `INSUFFICIENT_N` 并剔出对比。

## ① 算法原理

竞品 VOC 横向对标的本质不是「把两边的评论放到一起聚类」，而是**在一个统一主题轴上，用各自品牌内部的口径（占比与好评率）去比较，并且先判数据够不够、再判该不该动**。它是一条定序流水线，换一个顺序就会得出不同结论：

**第一步：主题归类必须用同一张主题表。** 本卡用确定性关键词主题表（8 个主题，每主题分正向词与负向词，如 NOISE 的正向「静音」与负向「噪音 / 太吵」）替代 BERTopic 聚类与嵌入模型。这一步是一个刻意的降级：真实 BERTopic 需要嵌入模型与随机 UMAP/HDBSCAN，既不可离线复现也会让「同一个主题在两边对不上」——而对标恰恰最怕两边主题轴不一致。关键词表还有一个实现细节：情感判定**先负后正**，因为「不好携带」里含正向子串「好携带」，顺序反了整个 PORTABILITY 主题的极性就翻。

**第二步：比占比，不比绝对条数——这是本卡最重要的一条。** 自有品牌评论量通常是竞品的数倍（实测口径 20,000 vs 5,000，差 4 倍），所以绝对条数天然偏向「我方什么都更多」。实测 NOISE 主题：自有差评 1,200 条、竞品 950 条，**朴素按条数读会得出 `OWN_WORSE`（我方更差）**；但自有差评只占本方 20,000 条的 **6.00%**，竞品却占本方 5,000 条的 **19.00%**，真实结论是 `COMP_WORSE`。这两个结论方向相反，而运营会上被拿来拍板的往往是前者。占比还要落在「本方全部评论」这个分母上（含无主题的评论），不能拿「该主题提及数」当分母，否则占比会被主题自身的量级稀释掉。

**第三步：样本量下限优先于一切业务判断。** 任一品牌在某主题上的样本低于 `MIN_N=200`，该主题一律判 `INSUFFICIENT_N` 并**剔出对比**，不参与机会/优势排名。实测 SERVICE 主题自有样本 n=100，好评率 0.40 看着还不错，但这是 40/100 的小样本，系统不给任何结论。这里的陷阱是把「样本少」当成「没问题」：小样本主题最容易被随机波动推成极端好评率，然后被当成优势或劣势写进结论。

**第四步：只有「竞品显著更高」才叫改进机会，且门槛是双向的。** 判据是竞品好评率减我方好评率 `≥ GAP=0.15`。实测 CLEAN 主题竞品 0.625 对自有 0.30，差值 **0.325**，判 `OPPORTUNITY`；反向 MATERIAL 自有 0.90 对竞品 0.60，差值 **−0.30**，判 `ADVANTAGE`（这可直接变成主打卖点）。

**第五步：「竞品好评多」不等于「我方该抄」。** 这是本卡刻意写进规则的负例。实测 SUCTION 主题竞品好评率 **0.90**，确实高于我方的 **0.88**——按「谁高抄谁」的直觉就该立项改进，但两者差值只有 0.02，远低于 GAP，且我方 0.88 已是高位，判 `PARITY`（无改进必要）。同理 PORTABILITY 差值 0.083、PRICE 差值 0.045，都是 `PARITY`。**把这类判成机会，等于用研发预算去追一个我方已经做得不错的维度，而真正拉开差距的 CLEAN（0.325）反而被淹没。**

**第六步：输出必须可复现且有序。** 语料洗牌用 `np.random.default_rng(42)`（禁 `hash(str)`——str 的 hash 逐进程加盐，排序会漂），判定结果按主题名升序输出。关键假设：两品牌售卖的是可比品类且评论时间窗口一致；主题表覆盖了双方差评的主要维度；好评率口径按「提及该主题的评论」为分母。这些前提一旦不成立，结论失效，应回到 `INSUFFICIENT_N` 或重建主题表。

## ② 母婴出海应用案例

### 场景 A：吸奶器类目评论量差 4 倍，占比口径救回一个被误判的优势维度

- **业务问题**：某母婴品牌吸奶器在 Amazon US 自营，主要竞品是两款同价位机型。运营用第三方工具拉评论做「差评数」对比，发现自家差评 1,200 条、竞品 950 条，于是把结论写成「我们质量不如竞品」，准备给水泵降噪立项。实际上自家评论总量 20,000 条（是竞品的 4 倍），竞品只有 5,000 条——绝对条数根本不可比。
- **数据要求**：自有与竞品的**全量**评论（而非只拉差评），含星级与文本；主题表 8 个维度；两品牌评论时间窗口对齐（如同为近 180 天）。
- **预期产出（量化）**：占比口径下 NOISE 主题自有差评占比 **6.00%**、竞品 **19.00%**，结论从 `OWN_WORSE` 翻转为 `COMP_WORSE`，降噪立项被撤销；同时 MATERIAL（材质安全 / 无异味）判 `ADVANTAGE`（好评率 0.90 对 0.60，差 0.30），被提上主图卖点。真正需要立项的是 CLEAN（清洗便利），竞品好评率 0.625 而我方仅 0.30。
- **业务价值**：把一次凭绝对条数拍出来的误判拦在研发立项之前。按该品牌单 SKU 一次降噪改模的机会成本口径，避免一次无效改模即可覆盖系统开发成本；但这笔账依赖改模成本与降价窗口的具体数字，本卡不做承诺（见 ⑤ 未验证项）。

### 场景 B：竞品好评率 0.90 的维度，系统判「无改进必要」

- **业务问题**：同一批对标里，SUCTION（吸力）主题竞品好评率 **0.90**，看起来是竞品的强项、自家的短板，运营想直接照抄竞品的吸力档位设计。系统读了双方口径后发现：我方 SUCTION 好评率 **0.88**，只差 0.02，且我方样本 2,000 条充足——这不是差距，是噪声。
- **数据要求**：双方该主题的样本量与好评率（本卡取提及该主题的评论为分母）；样本量下限 `MIN_N=200`；领先阈值 `GAP=0.15`。SERVICE（客服）主题因自有样本仅 100 条，判 `INSUFFICIENT_N`，不进排名。
- **预期产出（量化）**：SUCTION 判 `PARITY`（gap 0.02 < 0.15），不立项；SERVICE 判 `INSUFFICIENT_N` 并剔出对比，输出「补样本再判」而不是一个好评率数字；同批 8 个主题汇总为 `ADVANTAGE 3 / PARITY 3 / OPPORTUNITY 1 / INSUFFICIENT_N 1`——**即人工只需处理 1 条改进机会，另有 1 条被显式标为数据不足**，其余 6 条都不该动。
- **业务价值**：母婴类目的研发预算通常只够同时追 1–2 个维度。系统把「竞品哪里高」与「我方哪里该动」拆成两步，避免预算被 6 个本来就不差的维度稀释；同时用 `INSUFFICIENT_N` 挡住小样本误判，不让「客服好评率 0.40」这种 40/100 的数字进决策会。

## ③ 代码模板

```python
"""竞品 VOC 横向对标 —— 自有品牌 vs 竞品 的评论主题差异检测。

业务规则型（非论文萃取）：用确定性关键词主题表替代 BERTopic 聚类与嵌入模型。
判定顺序（顺序本身是规则的一部分，换序会得出不同结论）：
  1) 主题归类：关键词表（非嵌入聚类）
  2) 每条评论给出「主题 + 情感」
  3) 比的是品牌内「主题占比」与「好评率」，不是跨品牌的绝对条数
  4) 样本量下限：任一品牌该主题 < MIN_N 一律 INSUFFICIENT_N 并剔出对比
  5) 只有「竞品好评率显著更高」且「双方样本充足」才叫改进机会
  6) 「竞品好评多」不构成抄的理由：我方同主题也高满意时判 PARITY
确定性：np.random.default_rng(42) 洗牌；不使用 hash(str)；输出按主题名排序。
"""

import numpy as np

MIN_N = 200          # 主题样本量下限：低于此不下结论
GAP = 0.15           # 好评率领先阈值
OWN_TOTAL = 20000    # 自有品牌评论总量
COMP_TOTAL = 5000    # 竞品评论总量（与自有差 4 倍）

TOPIC_KEYWORDS = {
    "NOISE": {"pos": ["静音", "安静"], "neg": ["噪音", "太吵", "noisy"]},
    "CLEAN": {"pos": ["好清洗", "易清洗"], "neg": ["难清洗", "洗不干净"]},
    "SUCTION": {"pos": ["吸力强", "吸得干净"], "neg": ["吸力弱", "吸不动"]},
    "MATERIAL": {"pos": ["材质安全", "无异味"], "neg": ["材质差", "有异味"]},
    "SERVICE": {"pos": ["客服耐心"], "neg": ["客服差", "售后慢"]},
    "PRICE": {"pos": ["价格实惠", "性价比高"], "neg": ["价格贵", "不太划算"]},
    "PORTABILITY": {"pos": ["轻便", "好携带"], "neg": ["太重", "不好携带"]},
    "BATTERY": {"pos": ["续航久", "电池耐用"], "neg": ["续航短", "电池不耐用"]},
}

POS_PHRASES = ["很好用", "很满意", "值得推荐", "非常不错"]
NEG_PHRASES = ["很差劲", "很失望", "不推荐", "太糟糕"]

# 情感词表：先判负向后判正向（「不好携带」含正向子串「好携带」，顺序决定归属）
NEG_TOKENS = {t for v in TOPIC_KEYWORDS.values() for t in v["neg"]} | set(NEG_PHRASES)
POS_TOKENS = {t for v in TOPIC_KEYWORDS.values() for t in v["pos"]} | set(POS_PHRASES)

TOPICS = sorted(TOPIC_KEYWORDS)

# (正向条数, 负向条数) —— 显式配置，好评率因此精确可控
OWN_SPEC = {"NOISE": (800, 1200), "CLEAN": (600, 1400), "SUCTION": (1760, 240),
            "MATERIAL": (1440, 160), "SERVICE": (40, 60), "PRICE": (700, 700),
            "PORTABILITY": (750, 250), "BATTERY": (680, 120)}
COMP_SPEC = {"NOISE": (250, 950), "CLEAN": (500, 300), "SUCTION": (720, 80),
             "MATERIAL": (300, 200), "SERVICE": (60, 180), "PRICE": (300, 250),
             "PORTABILITY": (300, 150), "BATTERY": (280, 130)}

FILLERS = ["开箱体验一般", "物流速度普通", "包装完整", "说明书清晰"]


def classify_review(text):
    """→ (topic, sentiment)；无主题命中返回 (None, None)。"""
    topic = None
    for t in TOPICS:
        kws = TOPIC_KEYWORDS[t]["pos"] + TOPIC_KEYWORDS[t]["neg"]
        if any(k in text for k in kws):
            topic = t
            break
    if topic is None:
        return None, None
    if any(tok in text for tok in NEG_TOKENS):
        return topic, "neg"
    if any(tok in text for tok in POS_TOKENS):
        return topic, "pos"
    return topic, None


def make_corpus(spec, total, rng):
    """按配置生成确定性评论语料并打乱顺序（顺序不影响聚合结果）。"""
    texts = []
    for t in TOPICS:
        n_pos, n_neg = spec[t]
        kpos = TOPIC_KEYWORDS[t]["pos"]
        kneg = TOPIC_KEYWORDS[t]["neg"]
        for i in range(n_pos):
            texts.append(f"{kpos[i % len(kpos)]}，{POS_PHRASES[i % len(POS_PHRASES)]}")
        for i in range(n_neg):
            texts.append(f"{kneg[i % len(kneg)]}，{NEG_PHRASES[i % len(NEG_PHRASES)]}")
    for i in range(total - len(texts)):          # 补齐到品牌总量，这些是「无主题」评论
        texts.append(FILLERS[i % len(FILLERS)])
    order = rng.permutation(len(texts))
    return [texts[i] for i in order]


def brand_topic_table(texts, brand_total):
    """→ {topic: {n, pos, neg, pos_rate, neg_share}}，只用品牌内口径。"""
    tbl = {t: {"n": 0, "pos": 0, "neg": 0} for t in TOPICS}
    for txt in texts:
        topic, sent = classify_review(txt)
        if topic is None:
            continue
        tbl[topic]["n"] += 1
        if sent in ("pos", "neg"):
            tbl[topic][sent] += 1
    full = {}
    for t in TOPICS:
        n, p, g = tbl[t]["n"], tbl[t]["pos"], tbl[t]["neg"]
        full[t] = {"n": n, "pos": p, "neg": g,
                   "pos_rate": (p / n if n else 0.0),
                   "neg_share": g / brand_total}     # 差评占「本方全部评论」的比重
    return full


def resolve(own, comp, gap=GAP, min_n=MIN_N):
    """逐主题判定；顺序即规则：先样本量、再好评率领先、最后才谈改不改。"""
    rows, excluded = [], []
    for t in TOPICS:
        o, c = own[t], comp[t]
        if o["n"] < min_n or c["n"] < min_n:        # 4) 样本量下限优先于一切业务判断
            excluded.append(t)
            rows.append({"topic": t, "verdict": "INSUFFICIENT_N",
                         "own_n": o["n"], "comp_n": c["n"],
                         "own_pos_rate": round(o["pos_rate"], 4),
                         "comp_pos_rate": round(c["pos_rate"], 4),
                         "gap": None, "own_neg_share": round(o["neg_share"], 4),
                         "comp_neg_share": round(c["neg_share"], 4)})
            continue
        diff = c["pos_rate"] - o["pos_rate"]
        if diff >= gap:
            verdict = "OPPORTUNITY"                  # 5) 竞品好评明显更高 → 改进机会
        elif -diff >= gap:
            verdict = "ADVANTAGE"                    # 我方好评明显更高 → 竞争优势
        else:
            verdict = "PARITY"                       # 6) 势均力敌 → 无改进必要
        rows.append({"topic": t, "verdict": verdict,
                     "own_n": o["n"], "comp_n": c["n"],
                     "own_pos_rate": round(o["pos_rate"], 4),
                     "comp_pos_rate": round(c["pos_rate"], 4),
                     "gap": round(diff, 4),
                     "own_neg_share": round(o["neg_share"], 4),
                     "comp_neg_share": round(c["neg_share"], 4)})
    return rows, excluded


def volume_trap(own, comp):
    """评论量差异造成的「主题占比」假象：绝对条数 与 占比 给出相反结论。"""
    n, c = own["NOISE"], comp["NOISE"]
    naive_by_count = "OWN_WORSE" if n["neg"] > c["neg"] else "COMP_WORSE"
    share_by_ratio = "OWN_WORSE" if n["neg_share"] > c["neg_share"] else "COMP_WORSE"
    return {"topic": "NOISE",
            "own_neg": n["neg"], "comp_neg": c["neg"],
            "own_neg_share_pct": round(n["neg_share"] * 100, 2),
            "comp_neg_share_pct": round(c["neg_share"] * 100, 2),
            "naive_by_count": naive_by_count,
            "share_by_ratio": share_by_ratio}


def main():
    rng = np.random.default_rng(42)
    own_texts = make_corpus(OWN_SPEC, OWN_TOTAL, rng)
    comp_texts = make_corpus(COMP_SPEC, COMP_TOTAL, rng)

    own = brand_topic_table(own_texts, OWN_TOTAL)
    comp = brand_topic_table(comp_texts, COMP_TOTAL)

    print("=== 竞品 VOC 横向对标（主题占比口径）===")
    print(f"语料规模: 自有 {len(own_texts)} / 竞品 {len(comp_texts)}")
    rows, excluded = resolve(own, comp)
    for r in rows:
        print(f"[{r['verdict']:14s}] {r['topic']:12s} "
              f"n={r['own_n']:>5}/{r['comp_n']:<5} "
              f"好评率={r['own_pos_rate']:.2f}/{r['comp_pos_rate']:.2f} "
              f"差评占比={r['own_neg_share'] * 100:.2f}%/{r['comp_neg_share'] * 100:.2f}%")

    verdicts = {}
    for r in rows:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    print(f"汇总: {dict(sorted(verdicts.items()))}")
    print(f"剔出对比（样本不足）: {excluded}")

    trap = volume_trap(own, comp)
    print("=== 评论量差异造成的占比假象（NOISE）===")
    print(f"绝对差评条数: 自有 {trap['own_neg']} vs 竞品 {trap['comp_neg']} "
          f"→ 朴素结论 {trap['naive_by_count']}")
    print(f"差评占比:     自有 {trap['own_neg_share_pct']}% vs 竞品 "
          f"{trap['comp_neg_share_pct']}% → 占比结论 {trap['share_by_ratio']}")

    by_topic = {r["topic"]: r for r in rows}

    # —— 断言（全部针对本卡规则，能失败）——
    # 1) 语料规模差异本身是设定：自有 20000 vs 竞品 5000（4 倍）
    assert len(own_texts) == 20000 and len(comp_texts) == 5000
    # 2) 评论量差异造成的占比假象：绝对条数与占比给出**相反**结论
    assert trap["own_neg"] == 1200 and trap["comp_neg"] == 950, trap
    assert trap["own_neg"] > trap["comp_neg"], trap
    assert trap["naive_by_count"] == "OWN_WORSE", trap
    assert trap["own_neg_share_pct"] == 6.00 and trap["comp_neg_share_pct"] == 19.00, trap
    assert trap["share_by_ratio"] == "COMP_WORSE", trap
    assert trap["naive_by_count"] != trap["share_by_ratio"], trap
    # 3) 样本量下限：SERVICE 自有 n=100 < MIN_N，必须判 INSUFFICIENT_N 并剔出对比
    svc = by_topic["SERVICE"]
    assert svc["verdict"] == "INSUFFICIENT_N" and svc["own_n"] == 100, svc
    assert "SERVICE" in excluded and "SERVICE" not in [
        r["topic"] for r in rows if r["verdict"] != "INSUFFICIENT_N"]
    # 4) 「竞品好评多」不等于该抄：SUCTION 竞品好评率 0.90 高于我方 0.88，
    #    但我方同主题同样高满意 → 必须判 PARITY，而不是 OPPORTUNITY
    suc = by_topic["SUCTION"]
    assert suc["comp_pos_rate"] == 0.90 and suc["own_pos_rate"] == 0.88, suc
    assert suc["comp_pos_rate"] > suc["own_pos_rate"], suc
    assert suc["verdict"] == "PARITY", suc
    # 5) 真改进机会：CLEAN 竞品好评率 0.625 领先我方 0.30 达 0.325 ≥ GAP
    cln = by_topic["CLEAN"]
    assert cln["verdict"] == "OPPORTUNITY" and cln["gap"] == 0.325, cln
    # 6) 我方优势：MATERIAL 我方 0.90 领先竞品 0.60 达 0.30 → ADVANTAGE
    mat = by_topic["MATERIAL"]
    assert mat["verdict"] == "ADVANTAGE" and mat["gap"] == -0.30, mat
    # 7) 主体不改：PORTABILITY 双方差距 0.083 < GAP → PARITY（不误报为机会）
    por = by_topic["PORTABILITY"]
    assert por["verdict"] == "PARITY" and abs(por["gap"]) < GAP, por
    # 8) 汇总口径：8 个主题，1 个样本不足，且 OPPORTUNITY 只有 1 个（不滥报）
    assert verdicts["INSUFFICIENT_N"] == 1 and verdicts["OPPORTUNITY"] == 1, verdicts
    assert sum(verdicts.values()) == len(TOPICS) == 8, verdicts
    # 9) 归类结果按主题名排序输出（可复现，无集合顺序依赖）
    assert [r["topic"] for r in rows] == TOPICS

    print("[✓] Skill-Competitive-VOC-Benchmarking 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置**：`[[Skill-BERTopic-Neural-Topic-Modeling]]` —— 提供真实的主题聚类能力。本卡用关键词表替代它以保证离线可复现；当主题轴需要从数据里长出来（而非人工给定）时，应先由这张卡产出主题，再交给本卡做对比。
- **前置**：`[[Skill-VOC-Aspect-Sentiment-Extraction]]` —— 提供属性级情感抽取，是本卡「主题好评率」这一列的上游口径来源；两边必须用同一套属性体系，否则主题轴对不上。
- **延伸**：`[[Skill-VOC-Competitive-Positioning-Map]]` —— 承接本卡的主题差异结果，把「我方 vs 竞品」的好评率投到二维定位矩阵上，输出差异化锚点与四象限解读。
- **可组合**：`[[Skill-Negative-Review-Root-Cause-Analyzer]]` —— 本卡判出 `OPPORTUNITY` 的主题（如 CLEAN），由它下钻到具体差评语句找根因，回答「为什么难清洗」，而不只停在「差 0.325」。
- **可组合**：`[[Skill-VOC-New-Product-Gap-Scoring]]` + `[[Skill-Multi-Market-VOC-Cross-Analysis]]` —— 前者把主题缺口打分排序进新品定义，后者把同一套对标口径复制到各站点，识别「差距是类目通病还是本地化问题」。

## ⑤ 商业价值评估

- **ROI 预估**：按「单品牌 × 单类目 × 季度一次对标」口径估算——年化收益 ≈ `Σ(被拦下的无效改进立项 × 单次改模/改版成本)` + `Σ(被采纳的机会主题 × 该主题差评率下降 Δr × 类目月评论触达 × 转化提升系数 × AOV)`。本批 8 个主题的实测判定是 `ADVANTAGE 3 / PARITY 3 / OPPORTUNITY 1 / INSUFFICIENT_N 1`，即**人工只需处理 1 条改进机会 + 补 1 条数据，其余 6 条不动**；对照「按竞品好评率高就改」的朴素做法会把 SUCTION（gap 仅 0.02）也算成立项，多出的 5 个无效立项即为被拦下的部分。口径限定：只算自有品牌的研发/内容改版预算，不含竞品侧投入与自然波动。
- **未验证项**：① `MIN_N=200` 与 `GAP=0.15` 是自定参数，**不是从数据里估计出来的**，上线前须按自家类目的评论量与主题方差实测校准（评论量少的细分类目 MIN_N 应下调，同时 GAP 需上调以补偿噪声）；② 「单次改模成本」与「主题差评率下降 Δr」两个量都没有真实 AB 对照，需要接入改版前后的评论监控才能闭环；③ 本卡的主题表是人工给定的 8 个维度，**若真实差评的主维度不在表内，会被整条流水线静默漏掉**（表现为「无主题」评论占比偏高），上线前应先跑一次未归类占比检查；④ 好评率以「提及该主题的评论」为分母，无法区分「没提到」与「提到了但中性」，这一层需要配合属性级抽取才能补齐。
- **实施难度**：⭐⭐⭐（评论采集与清洗、主题表按类目调优、好评率口径打通是关键工作量；判定逻辑本身很轻）
- **优先级**：⭐⭐⭐⭐（母婴跨境类目评论量差异极大，绝对条数对比几乎必然产生误判；且该误判的代价直接落在研发立项上，主动纠偏的边际收益高）
- **评估依据**：本卡所有关键数字均来自 ③ 代码实跑——语料规模 20,000/5,000、NOISE 绝对条数 1,200 vs 950 与占比 6.00% vs 19.00%（两口径结论相反）、SERVICE 样本 n=100 判 `INSUFFICIENT_N`、SUCTION 好评率 0.90 vs 0.88 判 `PARITY`、CLEAN 差值 0.325 判 `OPPORTUNITY`、MATERIAL 差值 0.30 判 `ADVANTAGE`、汇总 `ADVANTAGE 3 / PARITY 3 / OPPORTUNITY 1 / INSUFFICIENT_N 1`，九条断言全部托着上述数值。商业口径部分来自规则本身与行业惯例，未做企业数据核验。
