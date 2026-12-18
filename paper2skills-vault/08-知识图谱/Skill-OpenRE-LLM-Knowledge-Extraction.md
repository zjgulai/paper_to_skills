---
title: Skill-OpenRE-LLM-Knowledge-Extraction
doc_type: knowledge
module: 08-知识图谱
topic: openre-llm-knowledge-extraction
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-OpenRE-LLM-Knowledge-Extraction

## ① 算法原理

开放关系抽取（Open Relation Extraction, OpenRE）在无预定义关系类型前提下，从文本中自动发现实体对间的关系。2025年最新进展转向LLM驱动的范式：
一是**窗口/模式抽取**：同句或同依存窗口内的实体对，把中间片段直接当候选关系短语，不预设类型表，新缺陷（口径不匹配、密封垫歪）才有机会冒出来；二是**候选归一**：对表面形式做字面或语义聚类，把"不匹配"与"口径不匹配"并成一个候选类型；三是**受控落地**：高频簇再由人工或 LLM 命名、写进 schema，避免自动命名污染图谱。

工程要点是抽取窗口的上界与表面形式长度上界——窗口太宽会把两个无关子句连成假关系，太窄则漏掉"奶瓶口径不匹配，盖子拧不紧"这类跨逗号的关系。③ 用中文评论示例把这三步跑通：抽三元组 → 去标点与连接词得表面形式 → 按字符二元组 Jaccard（阈值 0.5）贪心聚类并计频。

## ② 母婴出海应用案例

**场景 1｜Amazon 评论流里的未入库质量缺陷**

产品属性 schema 由运营手工维护，长期停在"材质/容量/适用月龄"这 20 个标签，而"奶嘴与宽口奶瓶不匹配"这类缺陷没有任何字段承载。③ 示例：11 条母婴评论抽出 **10 个开放三元组**，归并出 **9 个候选关系类型**，最高频簇把「不匹配 / 口径不匹配」合成一个（覆盖 2 条抽取），直接给出 `奶瓶 -[口径不匹配]-> 盖子`、`盖子 -[拧不紧漏水把]-> 妈咪包` 这条链。决策动作：把"口径兼容性"提为正式属性，对宽口/标准口做兼容标签，退货集中的 3 个 ASIN 停投广告并让供应商换密封垫。

**场景 2｜多语言评论的候选关系合并（美国站 + 日本站）**

日/德语文本先翻成中文再进同一抽取器，聚类阶段跨语言表面形式合并，可发现"同一缺陷在不同语言里被写成 3 种说法"，避免按语言各建一套属性。抽取出的三元组按 ④ 的链路直接进 schema-free 构图。

## ③ 代码模板

```python
"""开放关系抽取：中文窗口模式抽 (实体, 关系短语, 实体)，再按字符二元组 Jaccard 聚成候选关系类型。"""
import re

ENTITIES = ("暖奶器", "奶瓶", "奶嘴", "婴儿推车", "3段奶粉", "有机辅食", "妈咪包", "电池",
            "口径", "盖子", "底座", "过敏", "温度", "噪音", "续航", "月龄", "保质期")
CONNECTORS = re.compile(r"[，。、；！？：,.!?;:（）()\"'\s]+|而且|但是|因为|所以|的|了|就|都|也|很|有点|比较")
MIN_OVERLAP = 0.5   # 关系短语聚类的字符二元组 Jaccard 阈值


def split_surface(raw):
    """实体之间的原文去掉标点与连接词，得到候选关系短语。"""
    return CONNECTORS.sub("", raw)


def extract(text):
    """窗口式开放抽取：同句内按出现顺序取实体对，中间原文即候选关系短语。"""
    hits = []
    for ent in ENTITIES:
        start = 0
        while True:
            pos = text.find(ent, start)
            if pos < 0:
                break
            hits.append((pos, ent))
            start = pos + len(ent)
    hits.sort()
    triples = []
    for i in range(len(hits)):
        for j in range(i + 1, len(hits)):
            (p1, e1), (p2, e2) = hits[i], hits[j]
            if p2 - (p1 + len(e1)) > 12:      # 窗口上限，超过则不视为同一关系
                continue
            surface = split_surface(text[p1 + len(e1):p2])
            if 1 <= len(surface) <= 8:
                triples.append((e1, surface, e2))
    return triples


def bigrams(text):
    return {text[i:i + 2] for i in range(len(text) - 1)} or {text}


def jaccard(a, b):
    sa, sb = bigrams(a), bigrams(b)
    inter = len(sa & sb)
    return inter / len(sa | sb) if sa | sb else 0.0


def cluster(triples, threshold=MIN_OVERLAP):
    """贪心聚类：短语并入第一个足够相似的簇，簇名取出现最多且字典序最小的表面形式。"""
    surfaces = sorted({t[1] for t in triples})
    clusters = []  # [(代表短语, [成员])]
    for surf in surfaces:
        placed = False
        for members in clusters:
            if max(jaccard(surf, m) for m in members) >= threshold:
                members.append(surf)
                placed = True
                break
        if not placed:
            clusters.append([surf])
    count = {}
    for e1, surf, e2 in triples:
        count[surf] = count.get(surf, 0) + 1
    out = []
    for members in clusters:
        rep = sorted(members, key=lambda s: (-count.get(s, 0), s))[0]
        out.append((rep, sorted(members), sum(count.get(s, 0) for s in members)))
    return sorted(out, key=lambda c: (-c[2], c[0]))


def make_reviews():
    """示例评论/工单文本：母婴出海真实语料为 Amazon 评论流与 TikTok Shop 咨询。"""
    return [
        "这款暖奶器加热很快，但是底座容易积水，很难清洗",
        "奶瓶口径不匹配，盖子拧不紧，漏水把妈咪包都弄湿了",
        "暖奶器配标准口奶瓶可用，换宽口奶嘴就不行",
        "3段奶粉冲调不结块，宝宝喝了没有过敏",
        "婴儿推车的电池续航太短，出门要带充电宝",
        "有机辅食保质期短，到手只剩两个月",
        "奶嘴太软，宝宝一咬就变形，需要经常更换",
        "暖奶器的温度比较准，噪音小不影响宝宝睡觉",
        "有机辅食的保质期太短，仓库周转跟不上",
        "婴儿推车收起来太大，放不进妈咪包",
        "3段奶粉的月龄标注不清楚，容易买错段数",
    ]


def main():
    reviews = make_reviews()
    all_triples = []
    for text in reviews:
        for tri in extract(text):
            if tri not in all_triples:
                all_triples.append(tri)
    clusters = cluster(all_triples)

    print(f"评论条数={len(reviews)} 开放三元组={len(all_triples)} 候选关系类型={len(clusters)}")
    for tri in sorted(all_triples)[:6]:
        print(f"三元组 {tri[0]} -[{tri[1]}]-> {tri[2]}")
    for rep, members, cnt in clusters[:5]:
        print(f"关系簇 代表={rep} 频次={cnt} 成员={members}")
    top = clusters[0]
    print(f"最高频候选关系={top[0]} 覆盖 {top[2]} 条抽取，归并表面形式 {len(top[1])} 种")

    assert len(all_triples) >= 10, "示例语料应抽出足量开放三元组"
    assert ("奶瓶", "口径不匹配", "盖子") in all_triples, "口径不匹配应被抽成奶瓶-盖子三元组"
    assert len(clusters) < len(set(t[1] for t in all_triples)), "聚类应把同义关系短语归并"
    assert all(cnt > 0 for _, _, cnt in clusters), "每个候选关系类型都要有非零频次"
    assert top[2] >= clusters[-1][2], "输出应按频次降序"
    assert any(len(m) >= 2 for _, m, _ in clusters), "至少有一组同义关系短语被归并"
    assert len({c[0] for c in clusters}) == len(clusters), "簇代表必须唯一，避免同义关系重复建型"
    print("[✓] Skill-OpenRE-LLM-Knowledge-Extraction 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- 对照技能：[[Skill-DocRE-Document-Level-Relation-Extraction]] — 同抽关系，DocRE 限预定义类型
- 延伸技能：[[Skill-iText2KG-Schema-Free-KG-Induction]] — 抽取出的三元组直接进 schema-free 构图

## ⑤ 商业价值评估

- **ROI 预估**：年化 **3.5–6.0 万元**（中性约 4.9 万元）。推导（按 ③ 密度：11 条评论 → 10 个三元组）：月新增评论 5,000 条 → 约 4,500 个三元组/月，其中约 3%（150 条/月）指向 schema 未覆盖的缺陷表达，每季度 2 条能转成一次包装或 Listing 说明整改；单次整改使该 ASIN 退货率降 0.5pp，按月销 1,200 件、退货处理成本 40 元/件计省 240 元/月 ≈ 0.29 万元/年，一年 8 次 ≈ 2.3 万元；再加属性标注从"人工读评论"改为"给人工只命名候选簇"，月省 7 小时 × 300 元 ≈ 2.6 万元/年。上界取整改退货弹性 1.0pp 的 6.0 万元。
- **实施难度**：⭐⭐⭐☆☆。③ 的窗口抽取 + Jaccard 聚类零依赖可跑，接 LLM 只是把表面形式生成器换成模型输出；难点在实体词表维护与簇命名的业务评审节奏。
- **优先级**：高。关系类型表不会自己长出新类型，开放抽取是 08-知识图谱 域属性覆盖率的唯一增量来源，也是 Skill-iText2KG-Schema-Free-KG-Induction 的上游进料。
