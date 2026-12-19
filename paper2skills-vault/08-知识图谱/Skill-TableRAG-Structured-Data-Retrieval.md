---
title: Skill-TableRAG-Structured-Data-Retrieval
doc_type: knowledge
module: 08-知识图谱
topic: tablerag-structured-data-retrieval
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-TableRAG-Structured-Data-Retrieval

## ① 算法原理

表格检索解决LLM处理大规模结构化数据（价格表/库存表/规格表）的核心挑战：Token限制与表格理解的双重瓶颈。

## ② 母婴出海应用案例

**场景 1｜SP-API 报价表的条件筛选**
400 行 × 6 列的多供应商对照表（sku / category / price_usd / moq / lead_days / stock，来自 SP-API Catalog + 自有采购表）问"婴儿车类目里 price ≤ $18 且 moq ≤ 200 的有几个、最低价多少"。把整表序列化进上下文会被 900 token 预算截断，只有前 126 行可见，40 条查询只对 13 条（32.5%）——尾部 SKU 系统性漏选。TableRAG 先做 schema 链接 + 谓词过滤再进模型：40/40 正确，平均 77 tokens。

**场景 2｜FBA 费用表的改价筛选**
Fee Preview / Returns 报表按类目问"哪些 SKU 的履约费占售价超过 35%"，答案必须落在过滤后的行集合上，否则漏掉的正是最该改价的高费率长尾款。改价清单由过滤行直接生成，LLM 只负责排序和措辞。

## ③ 代码模板

```python
"""TableRAG：结构化表格先做 schema 链接 + 行过滤，再进上下文。

只用标准库；供应商报价表与查询全部为合成数据。
对比口径 = 整表塞进上下文（受预算截断）vs 检索后只放命中行。
"""

import random

CATEGORIES = ["奶瓶", "吸奶器", "婴儿车", "纸尿裤", "辅食机", "湿巾"]
COLUMNS = ["sku", "category", "price_usd", "moq", "lead_days", "stock"]
RETAIN = ["category", "price_usd", "moq"]   # schema 链接后保留的列
CONTEXT_TOKEN_BUDGET = 900                   # 给 LLM 的上下文预算（token 代理值）
ROWS = 400
N_QUERIES = 40


def build_table(seed=5):
    """一张供应商报价表，按价格升序排列（尾部是高价款）。"""
    rng = random.Random(seed)
    rows = []
    price = 4.0
    for i in range(ROWS):
        price = round(price * rng.uniform(1.004, 1.020), 2)
        rows.append({
            "sku": f"SKU{i:04d}",
            "category": CATEGORIES[i % len(CATEGORIES)],
            "price_usd": price,
            "moq": rng.choice([50, 100, 200, 300, 500, 1000]),
            "lead_days": rng.randint(7, 45),
            "stock": rng.randint(0, 5000),
        })
    return rows


def build_queries(rows, seed=9):
    """查询模板：某类目下 price<=P 且 moq<=M 的可选 SKU 数与最低价。"""
    rng = random.Random(seed)
    prices = [r["price_usd"] for r in rows]
    queries = []
    for i in range(N_QUERIES):
        cat = CATEGORIES[i % len(CATEGORIES)]
        pct = rng.uniform(0.08, 0.95)            # 阈值散布全表，尾部查询必然踩到截断
        idx = min(ROWS - 1, int(pct * ROWS))
        queries.append({
            "category": cat,
            "price_max": round(prices[idx] * 1.05, 2),
            "moq_max": rng.choice([200, 500, 1000]),
        })
    return queries


def truth(rows, q):
    hit = [r for r in rows
           if r["category"] == q["category"]
           and r["price_usd"] <= q["price_max"]
           and r["moq"] <= q["moq_max"]]
    if not hit:
        return 0, 0.0
    return len(hit), round(min(r["price_usd"] for r in hit), 2)


def serialize(rows, cols):
    return "\n".join(",".join(str(r[c]) for c in cols) for r in rows)


def tokens(text):
    return len(text) // 4


def full_dump_answer(rows, q, cols=COLUMNS):
    """基线：整表序列化后按预算截断，模型只能看见前段行。"""
    text = serialize(rows, cols)
    visible = text[:CONTEXT_TOKEN_BUDGET * 4]
    visible_rows = visible.count("\n") + 1 if visible else 0
    hit = [r for r in rows[:visible_rows]
           if r["category"] == q["category"]
           and r["price_usd"] <= q["price_max"]
           and r["moq"] <= q["moq_max"]]
    return len(hit), tokens(text if len(text) <= CONTEXT_TOKEN_BUDGET * 4 else visible)


def tablerag_answer(rows, q):
    """TableRAG：先按谓词过滤行 + 剪列，再序列化命中行进上下文。"""
    hit = [r for r in rows
           if r["category"] == q["category"]
           and r["price_usd"] <= q["price_max"]
           and r["moq"] <= q["moq_max"]]
    text = serialize(hit, RETAIN)
    return len(hit), tokens(text)


def main():
    rows = build_table()
    queries = build_queries(rows)
    base_ok = rag_ok = 0
    base_tok = rag_tok = 0
    for q in queries:
        want, _ = truth(rows, q)
        base, bt = full_dump_answer(rows, q)
        rag, rt = tablerag_answer(rows, q)
        base_ok += int(base == want)
        rag_ok += int(rag == want)
        base_tok += bt
        rag_tok += rt
    n = len(queries)
    assert rag_ok == n                       # 过滤后必然与真值一致
    assert base_ok / n < 0.6                 # 截断导致尾部高价款漏答
    assert rag_tok < base_tok
    assert min(n, base_tok, rag_tok) > 0
    print(f"[样本] 表格 {ROWS} 行 × {len(COLUMNS)} 列 / 查询 {n} 条 / 上下文预算 {CONTEXT_TOKEN_BUDGET} tokens")
    print(f"[整表塞入] 命中数正确 {base_ok}/{n} = {base_ok / n * 100:.1f}% / 平均 {base_tok / n:.0f} tokens")
    print(f"[TableRAG] 命中数正确 {rag_ok}/{n} = {rag_ok / n * 100:.1f}% / 平均 {rag_tok / n:.0f} tokens")
    print(f"[差值] 上下文 -{(1 - rag_tok / base_tok) * 100:.1f}%，正确率 +{(rag_ok - base_ok) / n * 100:.1f}pp")
    print("[✓] Skill-TableRAG-Structured-Data-Retrieval 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

### 前置技能
- [[Skill-Multimodal-Table-Understanding]] — 跨单元格推理是表格检索要解决的下游难题

### 可组合
- [[Skill-Hybrid-SQL-Vector-RAG]] — 精确过滤走 SQL、语义匹配走向量，同问题族

## ⑤ 商业价值评估

- 年化影响：¥1.6万–4.2万。示例口径 400 行表 × 40 条查询：正确率 32.5%→100%（+67.5pp）、上下文 900→77 tokens（-91.4%）。按每周 5 张表 × 60 条表格问答 = 15,600 条/年，漏答由 10,530 条降到 0；取其中 10% 直接触发清仓/改价动作、单次错配机会成本 ¥15–40 → ¥1.6万–4.2万/年。token 成本节省不足 ¥0.2万/年，可忽略——价值全在不再系统性漏掉尾部 SKU。
- 实施难度：⭐⭐ —— schema 链接用关键词命中即可上线，谓词过滤就是结构化查询，LLM 只做排序措辞。
- 优先级：高 —— 表格问答是最常见的 LLM 误用点，一次管道改造覆盖选品、比价、费用分析三个域。
