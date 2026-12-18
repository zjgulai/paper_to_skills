---
title: "Skill: Skill-Hybrid-SQL-Vector-RAG | 母婴跨境电商知识图谱"
doc_type: knowledge
module: 08-知识图谱
topic: hybrid-sql-vector-rag
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Hybrid-SQL-Vector-RAG

## ① 算法原理

混合检索把一个问题拆成两路，再融合成一份答案：

- **结构化一路走 SQL**：库存件数、可售天数、站点、价格、订单归属这类需要精确阈值和可审计 WHERE 条件的字段，交给 Text-to-SQL 打在数仓表上。
- **非结构化一路走向量召回**：评论、客服工单、Listing 文本表达同义多样（"漏水""拧不紧""密封垫歪了"是同一个缺陷），SQL LIKE 会漏召回。
- **融合用 RRF（Reciprocal Rank Fusion）**：`score(d) = Σ_lists 1 / (k + rank(d))`，k 取 60。它**只吃名次不吃原始分数**，绕开两路分数不可比、量纲不同的问题；一条候选在越靠前的位置出现，累加得越多。

关键假设：两路的候选集有交集才有意义（交集项就是"既满足硬条件又踩中语义"的高优先级对象），因此 k 不宜太小，否则 Top-1 之间名次差异被放大、盖过"双路命中"这个信号。③ 用 5 条库存记录 + 5 条评论代表文本，把 SQL 过滤、TF 余弦召回、RRF 融合三段全跑通。

## ② 母婴出海应用案例

**场景 1｜美国站"低库存 × 差评缺陷"复合问答**

运营在 BI 里问："哪些 SKU 可售天数低于 15 天，而且差评集中在漏水/口径？" ③ 示例：SP-API inventoryLedger 口径的 5 条库存记录里 SQL 命中 **3 条**（B0W3 bottle-wide 可售 **2.67 天**、B0W1 warmer-std 3.46 天、B0W5 spoon-soft 6.67 天；B0W4 虽只 7.5 天但站点是 EU 被正确排除），评论向量一路 Top1 = **B0W3（余弦 0.8018）**，RRF 融合后 **Top1 = B0W3（0.03279，双路都进前三）**，次高 B0W1 仅 0.03200。决策动作：B0W3 转空运补货 + 暂停其 SP 广告 + 向供应商换奶嘴密封垫，并把宽口/标准口兼容性写进 Listing。

**场景 2｜TikTok Shop 达人带货问答**

达人问"这条裤子适合多大月龄、有没有人反馈起球"：月龄与尺码走 SQL（商品属性表），起球反馈走向量（短视频评论聚类）。两路融合后一次回答既给数据又给口碑，避免机器人只答一半。

## ③ 代码模板

```python
"""混合检索：结构化库存 SQL 过滤 + 评论文本向量召回，RRF 倒数排名融合成单一答案列表。"""
import math
import re

CJK = re.compile(r"[\u4e00-\u9fff]")
LATIN = re.compile(r"[A-Za-z0-9]+")
RRF_K = 60

# SP-API inventoryLedger 口径示例：units=可售库存, daily=近 28 天日均销量
INVENTORY = [
    {"asin": "B0W1", "sku": "warmer-std", "site": "US", "units": 180, "daily": 52.0},
    {"asin": "B0W2", "sku": "formula-s3", "site": "US", "units": 900, "daily": 60.0},
    {"asin": "B0W3", "sku": "bottle-wide", "site": "US", "units": 120, "daily": 45.0},
    {"asin": "B0W4", "sku": "stroller-lt", "site": "EU", "units": 60, "daily": 8.0},
    {"asin": "B0W5", "sku": "spoon-soft", "site": "US", "units": 40, "daily": 6.0},
]
# 评论流聚类后的代表文本（每 ASIN 一条）
REVIEW_TEXT = {
    "B0W1": "恒温稳定 加热快 但 底座 容易 积水 清洁 麻烦",
    "B0W2": "奶粉 段数 标注 清楚 冲调 不 结块 宝宝 接受 度 高",
    "B0W3": "奶嘴 口径 不匹配 奶瓶 盖子 拧不紧 漏水 弄湿 妈咪包",
    "B0W4": "推车 折叠 顺畅 登机 没问题 避震 偏硬",
    "B0W5": "勺子 硅胶 太 软 宝宝 咬 变形 需要 更换",
}


def tokenize(text):
    return [t.lower() for t in LATIN.findall(text)] + list(CJK.findall(text))


def days_cover(row):
    return row["units"] / row["daily"]


def sql_filter(site, max_cover, limit):
    """结构化一路：等价 WHERE site=? AND days_cover<? ORDER BY days_cover ASC LIMIT ?"""
    rows = [r for r in INVENTORY if r["site"] == site and days_cover(r) < max_cover]
    rows.sort(key=lambda r: (round(days_cover(r), 4), r["asin"]))
    return rows[:limit]


def vector_rank(query):
    """非结构化一路：查询与评论代表文本的 TF 余弦，同分按 asin 升序。"""
    qv = l2_normalize(counts(tokenize(query)))
    scored = []
    for asin in sorted(REVIEW_TEXT):
        dv = l2_normalize(counts(tokenize(REVIEW_TEXT[asin])))
        scored.append((dot(qv, dv), asin))
    return sorted(scored, key=lambda s: (-s[0], s[1]))


def counts(toks):
    out = {}
    for t in toks:
        out[t] = out.get(t, 0.0) + 1.0
    return out


def l2_normalize(vec):
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm == 0.0:
        return {}
    return {t: v / norm for t, v in vec.items()}


def dot(a, b):
    shared = sorted(set(a) & set(b))
    return sum(a[t] * b[t] for t in shared)


def rrf(lists, k=RRF_K):
    """Reciprocal Rank Fusion：score(d) = sum 1/(k + rank)，只按名次不按原始分数。"""
    fused = {}
    for name, ranked in sorted(lists.items()):
        for rank, item in enumerate(ranked, start=1):
            key = item if isinstance(item, str) else item["asin"]
            fused[key] = fused.get(key, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda s: (-round(s[1], 12), s[0]))


def main():
    query = "奶嘴 口径 不匹配 漏水 拧不紧"
    sql_rows = sql_filter("US", 15.0, 5)
    vec_rows = vector_rank(query)
    vec_list = [a for _, a in vec_rows]
    fused = rrf({"sql": sql_rows, "vector": vec_list})

    for r in sql_rows:
        print(f"SQL 命中 {r['asin']} {r['sku']} 可售天数={days_cover(r):.2f}")
    for sc, asin in vec_rows[:3]:
        print(f"向量 Top asin={asin} 余弦={sc:.4f}")
    for asin, sc in fused[:5]:
        in_sql = asin in {r["asin"] for r in sql_rows}
        in_vec = asin in set(vec_list[:3])
        print(f"融合排名 asin={asin} RRF={sc:.5f} 双路={in_sql and in_vec}")
    both = sorted({r["asin"] for r in sql_rows} & set(vec_list))
    print(f"SQL 命中数={len(sql_rows)} 向量列表长度={len(vec_rows)} 双路重叠={len(both)} {both}")
    print(f"融合 Top1={fused[0][0]} 分数={fused[0][1]:.5f} 次高={fused[1][1]:.5f}")

    assert [r["asin"] for r in sql_rows] == ["B0W3", "B0W1", "B0W5"], "低库存过滤应按可售天数升序命中这 3 个 US SKU"
    assert vec_rows[0][1] == "B0W3", "评论语义 Top1 应为口径漏水的那条"
    assert fused[0][0] == "B0W3", "双路都靠前的 SKU 必须融合为 Top1"
    assert all(fused[i][1] >= fused[i + 1][1] - 1e-12 for i in range(len(fused) - 1)), "融合分数应非增"
    assert len(fused) == 5, "融合列表应为两路并集，长度等于全部候选数"
    assert fused[0][1] > 2 * fused[-1][1], "双路命中的分数应显著高于单路垫底"
    assert all(dot(l2_normalize(counts(tokenize(t))), l2_normalize(counts(tokenize(t)))) < 1.0 + 1e-9 for t in REVIEW_TEXT.values()), "归一化向量自积为 1"
    print("[✓] Skill-Hybrid-SQL-Vector-RAG 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- 可组合：[[Skill-SQL-Agent-Text-to-SQL]]
- 可组合：[[Skill-TableRAG-Structured-Data-Retrieval]] — 同走结构化数据召回，可互为入口

## ⑤ 商业价值评估

- **ROI 预估**：年化 **3.0–5.0 万元**。推导（按 ③ 示例量级）：融合 Top1 的 B0W3 日均 45 件、客单 22 美元、毛利率 25%，断货 10 天的毛利损失 = 45 × 10 × 22 × 25% ≈ 2,475 美元 ≈ 1.8 万元/次（汇率 7.2），一年出现 2 次这类"低库存 + 高差评"复合信号而漏检 1 次 → 1.8 万元；再加对融合 Top1 及时停投省下的无效广告：60 美元/天 × 15 天 × 6 次 × 35% 无效占比 ≈ 1,890 美元 ≈ 1.4 万元 → 中性 3.2 万元，上界取漏检损失按 2 次计的 5.0 万元。
- **实施难度**：⭐⭐⭐☆☆。Text-to-SQL 与向量库通常已就位，③ 说明融合本身只有 30 行；难点在数仓表口径对齐（可售天数是否扣在途）与评论聚类质量。
- **优先级**：高。它一次性接住"断货"和"广告浪费在差评 SKU 上"两个止血动作，且可直接挂在 Skill-SQL-Agent-Text-to-SQL 与 Skill-TableRAG-Structured-Data-Retrieval 现有链路上。
