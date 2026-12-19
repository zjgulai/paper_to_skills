---
title: Skill-MultiTurn-RAG-Context-Management
doc_type: knowledge
module: 08-知识图谱
topic: multiturn-rag-context-management
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-MultiTurn-RAG-Context-Management

## ① 算法原理

多轮 RAG 的失效点通常不在检索模型，而在**上下文管理**：窗口被历史轮次吃满，检索 query 又全是代词。三个动作按顺序做：

1. **指代消解改写**：query 命中代词（它/这款/那个）时，回看历史取最近提及的实体，替换并把实体补进检索串，生成一条**自包含**的 query。
2. **预算分配**：系统提示、检索文档、历史轮次抢同一个 token 窗口，按固定优先级供给——系统提示不动，检索文档按相关性取 top-k，历史用剩余预算。
3. **最旧轮压缩**：超预算时先把最旧的轮次压成首句摘要（**轮数不减**，避免丢失"用户已经说过宝宝刚满一岁"这类事实的槽位），最近 N 轮永不压缩；压到底仍超预算才减检索文档数。

评测就量三件事：改写后目标文档的检索分数、组装后的 token 占用、被裁剪的检索文档数。③ 用一个 6 轮奶粉咨询会话把这三条全部跑出来。

## ② 母婴出海应用案例

**场景 1｜独立站 + TikTok Shop 私信客服的多轮追问**

母婴客服天然连环追问：先问段数、再问一罐喝多久、第三轮问"**它**适合牛奶蛋白过敏的宝宝吗"。③ 示例：消解成"3段奶粉适合牛奶蛋白过敏的宝宝吗 3段奶粉"后，过敏文档的检索分数 **0.5833 → 0.6923**，Top1 稳定锁定 kb_allergen（未改写时第 2、3 名与它只差 0.5 分，换一批文档就会翻车）；同时上下文从 **543 token 压到 479（预算 480）**，压掉 4 轮最旧历史（字符 236 → 157），**3 篇检索文档一篇没砍**。决策动作：机器人据此回答"牛奶蛋白过敏应转深度水解配方，3 段奶粉不适用"，而不是顺着 kb_stage 的月龄表继续答非所问。

**场景 2｜Amazon 品牌分析的多轮下钻**

分析师先问"美国站暖奶器退货率"，再问"那它主要退在哪几个原因"。改写把实体与站点带进第二轮，SQL 与评论两路都限定在同一 SKU 集上，避免下钻时口径漂到别的品类。

## ③ 代码模板

```python
"""多轮 RAG 上下文管理：指代消解改写 -> 检索 -> token 预算分配 -> 最旧轮压缩。"""
import re

CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z0-9]+")
PRONOUNS = ("它", "这个", "那个", "这款", "那款")
ENTITIES = ("3段奶粉", "1段奶粉", "暖奶器", "婴儿推车", "宽口奶瓶", "维生素D滴剂")
BUDGET = 480          # 整轮可注入上下文的 token 预算（示例口径，含系统提示+检索文档+历史）
SYSTEM_TOKENS = 120   # 系统提示固定占用
DOC_TOKENS = 90       # 单篇检索文档平均占用
KEEP_RECENT = 2       # 最近 N 轮永不压缩

DOCS = {
    "kb_allergen": "3段 奶粉 牛奶 蛋白 过敏 婴幼儿 适用 性 提示 换 深度 水解 配方",
    "kb_stage": "1段 2段 3段 奶粉 月龄 对照 表 6 个月 12 个月 36 个月",
    "kb_warmer": "暖奶器 恒温 40 度 母乳 冷藏 加热 时间 使用 方法",
    "kb_bottle": "奶瓶 口径 宽口 标准口 奶嘴 尺码 对照 漏水",
    "kb_return": "退货 政策 30 天 无理由 美国站 FBA 移除 地址",
    "kb_cert": "CPC 认证 儿童 产品 证书 美国 亚马逊 婴幼 要求",
}
HISTORY = [
    ("user", "3段奶粉适合多大宝宝喝，我们家宝宝刚满一岁"),
    ("assistant", "3段奶粉一般对应 12 到 36 个月幼儿，您家宝宝刚满一岁正好可以开始转 3 段，建议循序渐进替换"),
    ("user", "一罐能喝多久"),
    ("assistant", "按每天 3 次、每次 180 毫升估算，一罐 800 克大约可以喝 12 天左右，具体看宝宝奶量"),
    ("user", "转奶期间要注意什么"),
    ("assistant", "转奶期间建议观察大便和皮疹，出现腹泻或红疹应暂停并咨询医生，整体过渡期控制在 1 到 2 周"),
    ("user", "它适合牛奶蛋白过敏的宝宝吗"),
]


def tokens(text):
    """token 估算：中文按字、英文数字按词（shortcut: 生产中换成模型自带 tokenizer）。"""
    return len(CJK.findall(text)) + len(LATIN.findall(text))


def detect_entity(turns):
    for role, text in reversed(turns):
        for ent in ENTITIES:
            if ent in text:
                return ent
    return None


def rewrite(query, history):
    """指代消解：代词命中时替换成历史中最近提及的实体，并把实体补进检索串。"""
    if not any(p in query for p in PRONOUNS):
        return query, False
    ent = detect_entity(history)
    if ent is None:
        return query, False
    for p in PRONOUNS:
        query = query.replace(p, ent)
    return f"{query} {ent}", True


def score(query, name):
    qt = set(CJK.findall(query))
    dt = set(CJK.findall(DOCS[name]))
    return len(qt & dt) / len(qt) if qt else 0.0


def retrieve(query, k=3):
    return sorted(((score(query, n), n) for n in DOCS), key=lambda s: (-s[0], s[1]))[:k]


def render(turns):
    return "\n".join(f"{r}: {t}" for r, t in turns)


def compress(turns, upto):
    """把最早的 upto 轮压成首句摘要，轮数不减，最近 KEEP_RECENT 轮永不压缩。"""
    cut = min(upto, len(turns) - KEEP_RECENT)
    return [(role, text[:12] + "…" if i < cut else text) for i, (role, text) in enumerate(turns)]


def assemble(query, history, budget=BUDGET):
    """预算分配：先压最旧历史，仍超预算才丢检索文档，系统提示不动。"""
    raw_q, changed = rewrite(query, history)
    hits = retrieve(raw_q)
    hist, compressed = list(history), 0
    for upto in range(1, len(history) - KEEP_RECENT + 2):
        cand = compress(history, upto)
        cost = SYSTEM_TOKENS + tokens(render(cand)) + DOC_TOKENS * len(hits)
        if cost <= budget:
            hist, compressed = cand, upto
            break
        hist, compressed = cand, min(upto, len(history) - KEEP_RECENT)
    naive_tokens = SYSTEM_TOKENS + tokens(render(history)) + DOC_TOKENS * len(hits)
    used = SYSTEM_TOKENS + tokens(render(hist)) + DOC_TOKENS * len(hits)
    dropped = 0
    while used > budget and len(hits) > 1:
        hits = hits[:-1]
        dropped += 1
        used -= DOC_TOKENS
    return {"query": raw_q, "rewritten": changed, "hits": hits, "history": hist,
            "tokens": used, "naive_tokens": naive_tokens,
            "compressed": compressed, "dropped_docs": dropped}


def main():
    last = HISTORY[-1][1]
    naive = retrieve(last)
    ctx = assemble(last, HISTORY[:-1])
    ent = detect_entity(HISTORY[:-1])

    print(f"原始轮次 query={last}")
    print(f"最近实体={ent} 改写后 query={ctx['query']}")
    print(f"未改写检索={[(round(s, 4), n) for s, n in naive]}")
    print(f"改写后检索={[(round(s, 4), n) for s, n in ctx['hits']]}")
    print(f"目标文档分数：未改写={score(last, 'kb_allergen'):.4f} -> 改写后={score(ctx['query'], 'kb_allergen'):.4f}")
    print(f"token：未管理={ctx['naive_tokens']} -> 压缩 {ctx['compressed']} 轮后={ctx['tokens']} / 预算 {BUDGET}"
          f"，裁剪文档数={ctx['dropped_docs']}")
    print(f"历史字符数 {len(render(HISTORY[:-1]))} -> {len(render(ctx['history']))}，轮数保持 {len(ctx['history'])}")

    assert ctx["rewritten"] and "它" not in ctx["query"], "代词必须被消解掉"
    assert ent in ctx["query"], "改写后的 query 应补进历史实体"
    assert score(ctx["query"], "kb_allergen") > score(last, "kb_allergen"), "改写应提升目标文档分数"
    assert ctx["hits"][0][1] == "kb_allergen", "改写后过敏文档应排到 Top1"
    assert ctx["tokens"] <= BUDGET and ctx["dropped_docs"] == 0, "超预算应先压历史而不是砍检索文档"
    assert ctx["naive_tokens"] > BUDGET and ctx["compressed"] >= 3, "示例应真的超预算并压缩多轮历史"
    assert len(ctx["history"]) == len(HISTORY) - 1, "压缩保留轮数，不丢上下文条目"
    assert ctx["history"][-1][1] == HISTORY[-2][1], "最近轮次必须保留原文"
    print("[✓] Skill-MultiTurn-RAG-Context-Management 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- 前置技能：[[Skill-Context-Compression]] — 历史轮次压缩是上下文预算的前置手段
- 可组合：[[Skill-Adaptive-RAG-Query-Routing]] — 多轮中按当前意图动态路由检索强度

## ⑤ 商业价值评估

- **ROI 预估**：年化 **3.6–5.5 万元**（中性约 4.4 万元）。推导：月 6,000 轮客服会话中含指代追问约 22% = 1,320 轮/月 = 15,840 轮/年；③ 口径下改写把目标文档分数抬 +0.109，保守假设其中 5% 原本会抓到错误文档 → 792 轮/年，每轮避免一次退货或复处理成本 45 元 ≈ 3.6 万元；再加预算受控后不再砍检索文档（③ 中未管理 543 > 预算 480，不压缩就必须砍掉 1 篇文档）带来的人工复核节省约 0.8 万元。
- **实施难度**：⭐⭐⭐☆☆。改写与压缩都是纯规则可上线（③ 即最小实现），接 LLM 做摘要只是替换 compress 函数；需要一份实体词表（段数/品类）和一次预算标定，约 1 周。
- **优先级**：高。单轮 RAG 上线后最先暴露的就是连环追问，而母婴场景里"它"背后往往是过敏原、月龄这类不能答错的事实。
