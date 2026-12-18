---
title: Skill-CodeXEmbed-Code-Semantic-Embedding
doc_type: knowledge
module: 08-知识图谱
topic: codexembed-code-semantic-embedding
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-CodeXEmbed-Code-Semantic-Embedding

## ① 算法原理

代码语义嵌入将代码片段编码为语义向量，支持自然语言→代码、代码→代码的检索，突破关键词匹配的局限。

## ② 母婴出海应用案例

**场景 1｜内部分析脚本复用（SP-API 报表 + FBA 费用 + 评论清洗脚本仓）**

某母婴出海品牌数据组 4 人维护一个约 120 个 .py 的分析脚本仓（补货点、FBA 配送费核对、评论属性情感拆解、多站点汇率毛利换算、SP-API 报表拉取），标识符与文件名是英文，业务语义只写在中文注释和 docstring 里。运营用中文提"缺货之前多久要下单补货""FBA 费用被多收了怎么核对"，工程师按标识符 grep——③ 的示例集上 6 条中文提问 Top-1 命中 **0/6**（零命中后退化成字典序第一个文件），把注释一起分词做 L2 归一化 TF 余弦后 **6/6** 命中，可检索词表从 45 个标识符扩到 **241** 个。决策动作：直接复用已有脚本改参数，单次取数从 35 分钟压到 12 分钟。

**场景 2｜三仓脚本去重（Amazon / TikTok Shop / 独立站各自一份副本）**

同一套"按 ASIN 归并重复 Listing""按 SKU 匹配达人订单"的逻辑在 3 个仓各有一份，改一处漏两处。用 ③ 的 `rank()` 对合并后的语料逐个脚本做 Top-3 召回，工程据此确认互为重复实现的脚本对并合并成公共包，消除三份副本之间的口径漂移（示例仓 8 个文件即可跑通检索底座）。

## ③ 代码模板

```python
"""代码语义嵌入最小可运行版：标识符 + 中文注释分词 -> TF 向量 -> L2 归一化 -> 余弦 Top-1。

对照基线口径：只索引英文标识符与数字字面量（不索引注释），等价于对英文命名仓库做
grep / 符号检索。生产中分析师用中文提问，这类基线抓不到只写在注释里的业务语义。
"""
import math
import re

CJK = re.compile(r"[\u4e00-\u9fff]+")
LATIN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")


def cjk_grams(run):
    grams = list(run)
    grams += [run[i:i + 2] for i in range(len(run) - 1)]
    return grams


def tokenize(text, with_comments=True):
    """代码文本 -> token 列表：标识符小写，中文切单字与相邻二元组。"""
    body = text
    if not with_comments:
        body = "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("#"))
    toks = [t.lower() for t in LATIN.findall(body)]
    if with_comments:
        for run in CJK.findall(body):
            toks.extend(cjk_grams(run))
    return toks


def make_corpus():
    """示例脚本仓：8 个母婴跨境电商分析脚本（生产中对应 120+ 个 .py）。"""
    return [
        ("asin_dedup.py", "# 查找重复 listing：同标题不同 ASIN\ndef find_dupes(rows):\n    groups = {}\n    for r in rows:\n        groups.setdefault(r['title'], []).append(r['asin'])\n    return groups"),
        ("batch_expiry_risk.py", "# 临期商品与保质期风险预警\ndef days_left(now, best_before):\n    return (best_before - now).days"),
        ("demand_forecast.py", "# 未来 28 天销量预测，近 8 周加权移动平均\ndef forecast(weekly, weights):\n    return sum(w * f for w, f in zip(weekly, weights))"),
        ("fba_fee_audit.py", "# 核对 FBA 配送费：实际收费高于按尺寸预估的条目\ndef fee_gap(report):\n    return [r for r in report if r['charged'] > r['expected']]"),
        ("margin_fx.py", "# 多站点汇率换算后重算毛利率\ndef gross_margin(price_usd, cost_cny, fx):\n    return (price_usd - cost_cny / fx) / price_usd"),
        ("moq_rounding.py", "# 按整箱与最小起订量向上取整下单量\ndef round_moq(qty, case_pack, moq):\n    return max(moq, -(-qty // case_pack) * case_pack)"),
        ("reorder_point.py", "# 计算补货点：日均销量乘以提前期再加安全库存\ndef reorder_point(daily, lead, safety):\n    return daily * lead + safety"),
        ("review_absa.py", "# 评论按属性拆解情感极性\ndef aspect_sentiment(pairs):\n    return {a: s for a, s in pairs}"),
    ]


QUERY_GOLD = [
    ("缺货之前多久要下单补货", "reorder_point.py"),
    ("FBA 费用被多收了怎么核对", "fba_fee_audit.py"),
    ("评论里拆出属性和情感", "review_absa.py"),
    ("美元售价换算人民币算毛利", "margin_fx.py"),
    ("预测未来四周销量", "demand_forecast.py"),
    ("整箱和最小起订量怎么取整", "moq_rounding.py"),
]


def build_index(corpus, with_comments=True):
    doc_toks = [tokenize(text, with_comments) for _, text in corpus]
    vocab = sorted({tok for toks in doc_toks for tok in toks})
    slot = {tok: i for i, tok in enumerate(vocab)}
    vectors = []
    for toks in doc_toks:
        vec = [0.0] * len(vocab)
        for tok in toks:
            vec[slot[tok]] += 1.0
        vectors.append(l2_normalize(vec))
    return vocab, slot, vectors


def l2_normalize(vec):
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def query_vector(query, vocab, slot, with_comments=True):
    vec = [0.0] * len(vocab)
    for tok in tokenize(query, with_comments):
        idx = slot.get(tok)
        if idx is not None:
            vec[idx] += 1.0
    return l2_normalize(vec)


def rank(query, corpus, vocab, slot, vectors, with_comments=True):
    """分数降序、同分按文件名升序，排序结果与 PYTHONHASHSEED 无关。"""
    qv = query_vector(query, vocab, slot, with_comments)
    pairs = [(sum(a * b for a, b in zip(qv, vectors[i])), corpus[i][0]) for i in range(len(corpus))]
    return sorted(pairs, key=lambda s: (-s[0], s[1]))


def main():
    corpus = make_corpus()
    vocab, slot, vectors = build_index(corpus, True)
    kw_vocab, kw_slot, kw_vectors = build_index(corpus, False)
    sem_hits = kw_hits = 0
    for query, gold in QUERY_GOLD:
        sem_top = rank(query, corpus, vocab, slot, vectors, True)[0][1]
        kw_top = rank(query, corpus, kw_vocab, kw_slot, kw_vectors, False)[0][1]
        sem_hits += sem_top == gold
        kw_hits += kw_top == gold
        print(f"查询={query} 标注={gold} 关键词Top1={kw_top} 语义Top1={sem_top}")
    total = len(QUERY_GOLD)
    print(f"Top1 命中：关键词基线 {kw_hits}/{total}，代码语义嵌入 {sem_hits}/{total}")
    print(f"语料文件数={len(corpus)} 语义词表={len(vocab)} 基线索引词表={len(kw_vocab)}")

    assert sem_hits == total, "语义嵌入应在全部中文查询上 Top-1 命中"
    assert kw_hits == 0, "纯英文标识符基线在中文口语化查询上应全部落空"
    assert len(vocab) > len(kw_vocab), "注释分词应显著扩大可检索词表"
    assert abs(sum(v * v for v in vectors[0]) - 1.0) < 1e-9, "嵌入必须 L2 归一化"
    assert rank("qqqzzz", corpus, vocab, slot, vectors)[0][0] == 0.0, "零重叠查询应得 0 分且不报错"
    print("[✓] Skill-CodeXEmbed-Code-Semantic-Embedding 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-CodeRAG-Repository-Level-Retrieval]] — 可组合：代码语义嵌入正是仓库级检索的召回底座
- [[Skill-MTEB-Embedding-Benchmark-Selection]] — 前置：按任务维度选型嵌入模型，别只看总分

## ⑤ 商业价值评估

- **ROI 预估**：年化 **3.5–4.5 万元**。推导（与 ②③ 同口径）：4 人 × 每周约 3 小时耗在"找有没有现成脚本" = 624 小时/年；其中 45% 属可在脚本仓内找到答案的检索（其余是新需求），按 ② 的 35 → 12 分钟即 66% 单次节省计，624 × 0.45 × 0.66 ≈ 185 小时/年 × 180 元/小时 ≈ 3.3 万元，再加避免重复实现（每季度 3 次 × 2 小时 × 4 人 ≈ 0.4 万元）→ 中性 3.7 万元；上界取可寻址比例 55% 的 4.5 万元。
- **实施难度**：⭐⭐⭐☆☆。③ 是零依赖可跑的最小版（分词 + TF 余弦 + Top-k），接真实代码嵌入模型只需替换 encoder 与向量存储；主要工作量是把 120 个脚本入索引并做增量重建，约 1 周。
- **优先级**：中。不直接抬 GMV，但它是 Skill-CodeRAG-Repository-Level-Retrieval 的召回底座，也决定团队脚本复用率，适合随 CodeRAG 一并排期。
