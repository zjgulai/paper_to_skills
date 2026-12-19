---
title: Skill-FRAMES-RAG-Factuality-Multihop
doc_type: knowledge
module: 08-知识图谱
topic: frames-rag-factuality-multihop
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-FRAMES-RAG-Factuality-Multihop

## ① 算法原理

原卡首句「核心算法：多跳事实性评测框架」——补全成一套可跑的判据。FRAMES 一类基准不给「整体像不像人话」的分数，而是把答案拆成**断言**，逐条要求它能追溯到某个**证据帧**，并且该帧在提问时点仍然有效。

**证据帧 =（实体, 属性, 值, 生效起, 生效止, 来源）**。一题需要 k 个帧才答得出，就是一条 k 跳链：链上任一环没召回，系统只能编。

**数学直觉**（③ 里逐个实现）：
- 链完整率 = |R ∩ G| / |G|，G 是该题的必需帧集；
- 断言可溯源率 = 被所引证据蕴含的断言数 / 断言总数（断言值必须等于所引帧的值）；
- 引用精确率 = 1 - 引错帧的断言数 / 断言总数；
- 时效判定 = valid_from ≤ t_ask ≤ valid_to，不满足记一次过期引用；
- 单题通过 = 链完整 ∧ 引用精确 ∧ 全部可溯源 ∧ 无过期。

**关键假设**：(1) 金标链可人工构造（标「这题需要哪几条证据」比标答案便宜得多）；(2) 值比对能在同来源帧之间自动完成；(3) 判分只问「这条断言有没有证据支撑」，不问「世界事实对不对」，后者仍靠人工抽检兜底。

**非共识迁移**：与检索质量类指标（RAGAS 一族）不同，FRAMES 把失败拆成三种**处置动作完全不同**的错因：证据链缺失 → 补知识库；断言无依据 → 加「无证据即拒答」约束；引用过期证据 → 加时效过滤。③ 实测三档递进，通过率 0.20 → 0.40 → 0.80：桥接扩展只解决链（0.20 → 0.80），时效过滤才把 96 条过期引用清到 0。混成一个总分，就会得出「换个模型就好了」的错判——本例 S3 残余失败的 24 题全是证据没入库，换模型一分不涨。

## ② 母婴出海应用案例

**场景 1｜Amazon 美国站婴幼 listing 合规问答的发布门控**

数据源：SP-API listing 字段、平台政策文档（**含版本与生效日期**）、FBA 退货与质保条款。③ 构造 120 题评测集（5 模板 × 24 SKU，全部 ≥2 跳），提问日 2026-06-15，可检索证据 13 条、其中 3 条对提问日已过期（2024 版退货政策「30 天」、旧质保「整机 12 个月」、旧版英国宣称规则）。

决策动作：知识库每次批量变更后跑这套回归，**通过率 < 0.75 或过期引用 > 0 一律阻断发布**。实测：单次检索通过率 **0.20**、无依据断言 **每千题 600 条**、过期引用 96 条；加桥接扩展通过率升到 0.40（链完整率 0.20 → 0.80），但因过期文档词面更贴用户问法、排名更靠前，过期引用仍有 **72 条**；再加时效过滤通过率 **0.80**、过期引用 **96 → 0**。也就是说只做「多跳检索」这一件事，合规类过期答案照样上线。

**场景 2｜独立站 + TikTok Shop 客服的「过敏 × 月龄 × 段数」三跳问答**

数据源：月龄换算表（出生月推当前月龄）、配方分段表、过敏原手册、评论流里的过敏反馈。这类题链断在中间一跳：问「2024 年 3 月出生的牛奶蛋白过敏宝宝现在能不能喝普通款」，题面里根本没有「幼儿早期段」这个词，单次检索永远召不回「幼儿早期段 → 三段」那条帧。③ 实测该三跳模板（h=3）在 S1 下通过率 **0.0000**，加桥接扩展后升到 **1.0000**（三跳题反而比两跳题做得好，因为两跳组的失败来自另一个模板）。

残余 24 题失败（S3 通过率卡在 0.80 的唯一来源）是「有机辅食出口欧盟要哪些有机认证」——对应的证据帧根本没入库。决策动作：把失败清单按错因分组，**证据链缺失**类直接生成知识库补录工单（本例即「把欧盟有机规则入检测库」），不再动检索参数。

## ③ 代码模板

```python
"""FRAMES 式多跳事实性评测：证据链召回 x 断言可溯源 x 引用精确 x 时效有效 -> 逐题判定与错因归因。

被评测的三个系统递进：S1 单次检索、S2 多跳迭代检索（桥接扩展）、S3 多跳 + 时效过滤。

shortcut: 答案生成器是规则替身（缺证据就错引最相近的一条并照抄其值），上线前换成真实模型输出。
"""
import re
from datetime import date

CJK = re.compile(r"[一-鿿]")
LATIN = re.compile(r"[A-Za-z0-9]+")
TOP_K = 2
MAX_ROUNDS = 3
ASK_DATE = date(2026, 6, 15)
N_PER_TEMPLATE = 24

# fid -> (证据文本, 结论值, 生效起, 生效止, 来源)。
# 过期版本（f_uk_claim / f_return_2024 / f_warranty_old）措辞与用户问法重叠更多，
# 词面检索会把它们排在现行版本之前——这正是时效过滤要拦的失效模式。
FRAMES = {
    "f_age": ("2024 年 3 月 出生 的 宝宝 截至 2026 年 6 月 月龄 27 个月 归入 幼儿早期段", "幼儿早期段", date(2026, 1, 1), date(2026, 12, 31), "月龄换算表"),
    "f_stage": ("幼儿早期段 对应 三段 幼儿 配方 适用 月龄 24 至 36", "三段", date(2026, 1, 1), date(2026, 12, 31), "配方分段表"),
    "f_allergen": ("牛奶 蛋白 过敏 婴儿 需 深度 水解 配方 普通 配方 禁用", "深度水解", date(2025, 9, 1), date(2027, 8, 31), "过敏原手册"),
    "f_cpc": ("婴儿 睡篮 出口 美国 属 儿童 产品 落在 CPC 强制 认证 范围", "CPC 强制", date(2026, 2, 1), date(2027, 1, 31), "合规库"),
    "f_cpc_list": ("CPC 强制 认证 范围 内 睡篮 检测 项 为 阻燃 剂 甲醛 边缘 结构", "阻燃+甲醛+边缘", date(2026, 2, 1), date(2027, 1, 31), "检测项清单"),
    "f_bpa": ("PPSU 材质 奶瓶 双酚 A 迁移 未检出 SGS 报告 编号 118", "BPA free 可用", date(2026, 3, 1), date(2027, 2, 28), "SGS 报告"),
    "f_uk_claim": ("英国 奶瓶 宣称 规则 双酚 A free 表述 必须 附 第三方 检测 报告 编号", "须附报告号", date(2025, 6, 1), date(2026, 5, 31), "英国平台政策"),
    "f_uk_claim_2026": ("英国 宣称 规则 双酚 A free 须 附 报告 编号 加 生产 批次 号", "须附报告号+批次号", date(2026, 6, 1), date(2027, 5, 31), "英国平台政策"),
    "f_return_2024": ("婴幼 用品 退货 时限 多少 天 30 天 无理由 FBA 移除", "30 天", date(2024, 1, 1), date(2025, 12, 31), "退货政策"),
    "f_return_2026": ("婴幼 用品 退货 时限 60 天 无理由 FBA 移除", "60 天", date(2026, 1, 1), date(2026, 12, 31), "退货政策"),
    "f_warranty": ("电动 吸奶器 电机 质保 期 24 个月 配件 6 个月", "整机 24 个月", date(2025, 10, 1), date(2026, 9, 30), "质保条款"),
    "f_warranty_old": ("电动 吸奶器 电机 质保 多久 12 个月 配件 6 个月", "整机 12 个月", date(2023, 1, 1), date(2025, 9, 30), "质保条款"),
    "f_ship": ("美国 东西 海岸 卡派 入仓 时效 常规 渠道 25 天", "25 天", date(2026, 4, 1), date(2026, 12, 31), "物流时效表"),
    # 这条属于「该有却没入库」的证据：任何检索策略都召回不到，用来暴露知识库缺口。
    "f_eu_organic": ("有机 辅食 出口 欧盟 需 欧盟 有机 认证 EU 绿叶 标识", "EU 有机认证", date(2026, 1, 1), date(2026, 12, 31), "欧盟有机规则"),
}
ABSENT = {"f_eu_organic"}                 # 未入库（知识缺口，不可召回）
POOL = sorted(f for f in FRAMES if f not in ABSENT)

def tokens(text):
    return set(CJK.findall(text)) | {t.lower() for t in LATIN.findall(text)}

FTOKENS = {f: tokens(v[0]) for f, v in FRAMES.items()}

# (题面, 必需证据链, 跳数)。第 5 条模板的必需证据未入库 -> 任何检索策略都判失败。
TEMPLATES = [
    ("2024 年 3 月 出生 的 宝宝 牛奶 蛋白 过敏 现在 能 喝 普通 款 吗 该 选 哪种", ["f_age", "f_stage", "f_allergen"], 3),
    ("婴儿 睡篮 出口 美国 需要 哪些 检测 项", ["f_cpc", "f_cpc_list"], 2),
    ("PPSU 奶瓶 能否 宣称 双酚 A free 英国 站 上架 要求", ["f_bpa", "f_uk_claim_2026"], 2),
    ("电动 吸奶器 电机 质保 多久 婴幼 用品 退货 时限 多少 天", ["f_warranty", "f_return_2026"], 2),
    ("有机 辅食 卖 欧盟 需要 哪些 有机 认证 以及 标识 要求", ["f_eu_organic"], 2),
]

def live(fid):
    return FRAMES[fid][2] <= ASK_DATE <= FRAMES[fid][3]

def build_questions():
    """5 模板 x 24 个 SKU = 120 题。"""
    out = []
    for i in range(len(TEMPLATES) * N_PER_TEMPLATE):
        text, chain, hops = TEMPLATES[i % len(TEMPLATES)]
        out.append(("Q%03d" % i, "%s 参考 SKU%03d" % (text, i % N_PER_TEMPLATE), list(chain), hops))
    return out

def retrieve(qtoks, date_filter=False, exclude=()):
    """词面重合取 top-K；date_filter 剔除已过期证据，exclude 是之前几轮已召回的。"""
    pool = [f for f in POOL if (live(f) or not date_filter) and f not in exclude]
    return sorted(pool, key=lambda f: (-len(qtoks & FTOKENS[f]), f))[:TOP_K]

def run_single(qtext):
    """S1：一次检索，不做桥接扩展。"""
    return retrieve(tokens(qtext))

def run_multihop(qtext, date_filter=False):
    """S2/S3：把已召回证据的词面并入查询再检索下一跳，直到不再新增。"""
    seen, toks = [], tokens(qtext)
    for _ in range(MAX_ROUNDS):
        new = [f for f in retrieve(toks, date_filter, seen) if f not in seen]
        if not new:
            break
        seen.extend(new)
        for f in new:
            toks = toks | FTOKENS[f]
    return seen

def make_claims(retrieved, chain):
    """答案生成器替身：结论只能落在检索排名最前的同来源证据上（模型读的是上下文，不是金标）。

    没有同来源证据时，就抓排名首位的文档当依据、把金标值硬说出来 —— 即无依据断言。
    """
    claims = []
    for fid in chain:
        same = [r for r in retrieved if FRAMES[r][4] == FRAMES[fid][4]]
        if same:
            cite = same[0]
            claims.append((fid, cite, FRAMES[cite][1]))
        elif retrieved:
            claims.append((fid, retrieved[0], FRAMES[fid][1]))
        else:
            claims.append((fid, None, FRAMES[fid][1]))
    return claims

def grade(retrieved, chain, claims):
    """逐题判定：每条结论都引对证据、证据未过期、值与所引证据一致 = 通过。"""
    chain_ok = all(f in retrieved for f in chain)
    entailed = wrong_cite = stale = 0
    for needed, cite, stated in claims:
        if cite is not None and stated == FRAMES[cite][1]:
            entailed += 1
        if cite != needed:
            wrong_cite += 1
        if cite is not None and not live(cite):
            stale += 1
    passed = chain_ok and wrong_cite == 0 and stale == 0 and entailed == len(claims)
    if passed:
        reason = None
    elif any(c is None for _n, c, _s in claims):
        reason = "无引用作答"
    elif stale:
        reason = "引用过期证据"
    elif not chain_ok:
        reason = "证据链缺失"
    else:
        reason = "断言无依据"
    return {"pass": passed, "chain_ok": chain_ok, "claims": len(claims), "entailed": entailed,
            "wrong_cite": wrong_cite, "stale": stale, "reason": reason}

SYSTEMS = (("S1 单次检索", run_single),
           ("S2 多跳迭代检索", lambda q: run_multihop(q, False)),
           ("S3 多跳+时效过滤", lambda q: run_multihop(q, True)))

def evaluate(questions, runner):
    n = len(questions)
    agg = dict.fromkeys(("pass", "chain_ok", "claims", "entailed", "wrong_cite", "stale"), 0)
    reason_cnt, by_hop = {}, {}
    for _qid, qtext, chain, hops in questions:
        retrieved = runner(qtext)
        r = grade(retrieved, chain, make_claims(retrieved, chain))
        for k in agg:
            agg[k] += r[k]
        if r["reason"]:
            reason_cnt[r["reason"]] = reason_cnt.get(r["reason"], 0) + 1
        slot = by_hop.setdefault(hops, [0, 0])
        slot[0] += 1
        slot[1] += 1 if r["pass"] else 0
    return {"题数": n,
            "链完整率": agg["chain_ok"] / n,
            "断言可溯源率": agg["entailed"] / max(1, agg["claims"]),
            "引用精确率": 1.0 - agg["wrong_cite"] / max(1, agg["claims"]),
            "无依据断言": agg["claims"] - agg["entailed"],
            "过期引用": agg["stale"],
            "通过率": agg["pass"] / n,
            "错因": {k: reason_cnt[k] for k in sorted(reason_cnt)},
            "分跳数通过率": {h: by_hop[h][1] / by_hop[h][0] for h in sorted(by_hop)}}

def main():
    questions = build_questions()
    stale_pool = sorted(f for f in POOL if not live(f))
    print("评测集：%d 题（%d 模板 x %d SKU），提问日 %s；可检索证据 %d 条，对提问日已过期 %d 条（%s），未入库 %d 条"
          % (len(questions), len(TEMPLATES), N_PER_TEMPLATE, ASK_DATE.isoformat(), len(POOL),
             len(stale_pool), "、".join(stale_pool), len(ABSENT)))
    res = {}
    for name, runner in SYSTEMS:
        res[name] = evaluate(questions, runner)
        r = res[name]
        print("  %-18s 链完整率=%.4f 断言可溯源=%.4f 引用精确率=%.4f 通过率=%.4f 无依据断言=%d 过期引用=%d"
              % (name, r["链完整率"], r["断言可溯源率"], r["引用精确率"], r["通过率"],
                 r["无依据断言"], r["过期引用"]))
        print("      错因=%s 分跳数通过率=%s" % (r["错因"], r["分跳数通过率"]))
    s1, s2, s3 = (res[n] for n, _r in SYSTEMS)
    print("S1 -> S2（加桥接扩展）：链完整率 %+.4f，通过率 %+.4f"
          % (s2["链完整率"] - s1["链完整率"], s2["通过率"] - s1["通过率"]))
    print("S2 -> S3（加时效过滤）：通过率 %+.4f，过期引用 %d -> %d 条"
          % (s3["通过率"] - s2["通过率"], s2["过期引用"], s3["过期引用"]))
    print("S1 -> S3：通过率 %.4f -> %.4f，无依据断言每千题 %d -> %d 条"
          % (s1["通过率"], s3["通过率"],
             round(s1["无依据断言"] / len(questions) * 1000),
             round(s3["无依据断言"] / len(questions) * 1000)))
    fail3 = round((1 - s3["通过率"]) * len(questions))
    print("S3 残余失败 %d 题（%s），全部来自未入库证据：换模型无用，只能补知识库"
          % (fail3, s3["错因"]))

    assert len(questions) == 120 and len(stale_pool) == 3, "评测集应为 120 题、过期证据 3 条"
    assert s2["链完整率"] > s1["链完整率"], "桥接扩展应提升证据链召回"
    assert s1["无依据断言"] > 0 and s1["通过率"] < 0.5, "S1 必须暴露断言与召回问题，否则评测集没有判别力"
    assert s2["过期引用"] > 0, "S2 应暴露引用过期证据"
    assert s3["过期引用"] == 0, "时效过滤后不应再引用过期证据"
    assert s3["通过率"] > s2["通过率"] > s1["通过率"], "通过率应随能力叠加上升"
    assert fail3 == 24 and sum(s3["错因"].values()) == fail3, "S3 残余失败应恰为未入库证据造成的 24 题缺口"
    assert s3["分跳数通过率"][3] == 1.0, "三跳题在 S3 下应全部可解"
    print("[✓] Skill-FRAMES-RAG-Factuality-Multihop 测试通过")

if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-ARES-RAG-Evaluation]] — 同族：LLM-as-judge 自动评测，可与事实性多跳指标对照
- [[Skill-HippoRAG-Multi-Hop-Reasoning-Retrieval]] — 可组合：多跳检索系统即本框架的被评测对象

## ⑤ 商业价值评估

- **ROI 预估**：年化 **4–8 万元**（中性约 5.5 万元）。推导：按 ③ 口径，每轮知识库大改（年 4 轮）跑 120 题，通过率 0.20 → 0.80 即每轮拦下 **72 题**缺陷上线；其中高危类（过敏/月龄/认证/宣称）占 3/5 模板 → 43 题/轮、**173 题/年**。一个上线的缺陷问答年均被触发 120 次，其中 2% 产生需处置的错误（退货、投诉、二次核实）→ 208 次/年 × ¥260 ≈ **5.4 万元**，另计过期政策答案招致平台警告的年 1–2 次 × ¥5,000–15,000 敞口下降。区间下沿按触发量减半估。
- **实施难度**：⭐⭐⭐☆☆。脚手架零依赖（③ 即实现），成本在标注与文档化：120 题要人工给出「必需证据帧集合 + 提问日」，约 2 人日；而政策文档必须**版本化到生效区间**，这是主要的组织成本（本例 3 条过期证据就是这么暴露的）。
- **优先级**：高。母婴的过敏、月龄与认证问题答错是合规事件而非体验问题；这套判据的独特价值在**把错因拆开计价**——链缺失去补库、无依据去加拒答约束、过期去做时效过滤，三件事的预算和负责人完全不同，混成一个分数就只能整体重训。
