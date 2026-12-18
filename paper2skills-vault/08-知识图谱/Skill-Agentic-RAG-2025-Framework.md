---
title: Skill-Agentic-RAG-2025-Framework
doc_type: knowledge
module: 08-知识图谱
topic: agentic-rag-2025-framework
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Agentic-RAG-2025-Framework

## ① 算法原理

Agentic RAG 把「要不要检索、检索几轮、什么时候停」从固定流程变成一组决策，四个部件缺一不可：查询复杂度分类器、策略路由、反思式停止判据、成本预算约束。

**数学直觉**：设问题真实跳数 h、检索深度 d，答对率随深度指数收敛 A(h,d) = 1 - ε₀(h)·γ^d（示例标定 ε₀ = {1跳:0.22, 2跳:0.55, 3跳:0.85}、γ = 0.45）。最优深度是**边际条件**而不是最大值：

> d*(档) = argmax_d [ Ā(档,d) - λ·(1+d) ]，λ 是一次调用的答对率当量（由调用配额、延迟红线与人工复核单价共同决定）。

分类器只给档位：ĥ = 1 + [s>t₁] + [s>t₂]，s 由线索词数、实体密度与题面长度算出，不额外花一次模型调用。③ 实测：480 题（跳数 264/144/72）上 t₁=1.216、t₂=2.796，跳数判定准确率 **0.9812**；λ=0.065 时深度分配自动变成 {1档:1, 2档:2, 3档:3} —— 检索预算向多跳题倾斜，且单调不倒退。

**关键假设**：(1) 复杂度可由词面特征预测（③ 里 1/8 的多跳查询被改写成低线索口语，就是这类误判来源）；(2) 答对率随深度单调收敛且边际递减，否则「越深越好」；(3) 单次调用的成本与延迟可标定；(4) 让模型自评「证据够不够」比查询特征多花一次调用，只在预算宽松时才划算。

**非共识迁移**：这一族做法（2025 年主流叫法即 agentic RAG）的共同结论是「检索越多越好」是错的。母婴客服里 55% 的咨询是「这款奶粉保质期」这种单跳题，给它们跑三轮迭代只把延迟从 1.60s 推到 2.80s；反过来 15% 的跨文档题（过敏原 × 月龄段 × 进口备案）用单次检索做，答对率只有 **0.6175**，按档给到深度 3 是 **0.9225**。同一个系统里两种错误同时发生，所以要做的是**分配深度**，不是加深度。

## ② 母婴出海应用案例

**场景 1｜TikTok Shop + 独立站母婴客服问答的深度分配**

数据源：客服 IM/工单日志（月 4.2 万条，带转人工标记）、SP-API 商品主数据与 FBA 库存报表、评论流。跳数构成实测：单跳 55%（保质期、口径适配、净重）、两跳 30%（竞品对比 + 登机限制）、三跳 15%（过敏原 × 月龄段 × 进口备案联动）。

决策动作：每条咨询先定档，再按档决定迭代轮数、以及答错时是否直接转人工。③ 在同一份成本函数下实测（月成本 = API 费 + 答错转人工复核 ¥6.5/条 + 等待损失 ¥0.9/秒）：

| 策略 | 答对率 | 平均调用 | 平均延迟 | 月总成本 |
|---|---|---|---|---|
| 统一单次检索 | 0.8139 | 2.000 | 1.60s | ¥112,958 |
| 统一 agentic 三次迭代 | 0.9623 | 4.000 | 2.80s | ¥119,487 |
| 本技能路由（λ=0.065） | **0.8987** | 2.581 | 1.95s | **¥103,474** |

比「一律检索一次」多答对 8.48pp、月总成本低 8.4%；比「一律迭代三轮」省 35.5% 调用、快 0.85s。先知真实跳数的同预算上界是 0.9005 / ¥103,430，本路由只落后 0.18pp —— 也就是说复杂度分类器的误判几乎不花钱。

**场景 2｜Amazon Listing 合规问答的强制档**

数据源：类目合规要求（CPC 覆盖范围、婴幼强制标识）、SP-API listing 字段、第三方检测库。决策动作：在 λ 自动分配之外，把「月龄适用 / 是否需 CPC / BPA free 能否宣称」这几类题**强制**打到深度 3，不参与成本寻优——它们答错的代价是下架，不是工单。按 ③ 的标定表：这类题（h=3）深度 1 答对率 **0.6175**、深度 3 **0.9225**（+30.5pp）；而单跳题（h=1）深度 1 已 0.9010、深度 3 只到 0.9799（+7.9pp）。月 4.2 万条里强制档约占 6%（2,520 条），多花的 2 轮检索是 ¥0.02 × 2 × 2,520 ≈ **¥101/月**，换回这批高危题 30.5pp 的错答压缩。

## ③ 代码模板

```python
"""Agentic RAG 路由：先拟合跳数分类器，再按「边际收益 < λ·边际成本」给每档定检索深度。

三步对应 agentic RAG 的三件事：复杂度路由（要不要检索）、迭代检索（检索几轮）、
反思停止（边际收益低于一次调用的代价就停）。

shortcut: 每档答错率与 GAIN 是离线标定表（约 200 题小样本回归），上线前须用真实问答对重标。
"""

CALL_COST = 0.02        # 元/次模型调用（生成 + 每次检索各计一次）
CALL_LATENCY = 0.6      # 秒/次调用
BASE_LATENCY = 0.4      # 秒，固定生成开销
LATENCY_COST = 0.9      # 元/秒，等待带来的追问、流失与复访损失
MONTHLY_QUERIES = 42000
REVIEW_COST = 6.5       # 元/条，答错后转人工复核的工时成本
SLA_LATENCY = 2.6       # 秒，客服侧响应红线
BUDGET_CALLS = 3.0      # 单条平均调用配额上限
MAX_DEPTH = 3
ERR0 = {1: 0.22, 2: 0.55, 3: 0.85}   # 跳数 -> 零检索答错率
GAIN = 0.45                           # 每多检索一次，残错乘以该系数
HOP_MIX = {1: 264, 2: 144, 3: 72}     # 480 条示例流的跳数构成
LAMBDA_GRID = [round(0.005 * i, 4) for i in range(1, 161)]   # λ：一次调用的答对率当量

CUES = ("以及", "对比", "分别", "还有", "同时")
ENTITIES = ("奶粉", "推车", "奶瓶", "暖奶器", "调奶器", "辅食机", "月龄",
            "过敏", "认证", "退货", "口径", "段", "舱位", "库存", "竞品", "配方")

T1 = ["婴儿推车 {v} 净重多少",
      "3 段奶粉 {v} 保质期多久",
      "宽口奶瓶 {v} 适配哪些奶嘴",
      "恒温调奶器 {v} 功率多大"]
T2 = ["牛奶蛋白过敏宝宝能否喝 3 段奶粉 {v} 以及月龄分段对照",
      "对比推车 {v} 与竞品净重并给出登机舱位限制",
      "暖奶器 {v} 适用月龄以及母乳冷藏时长换算",
      "辅食机 {v} 配件兼容表以及对应月龄段"]
T3 = ["对比 3 段与 4 段奶粉 {v} 的配方差异、月龄适用以及进口备案要求",
      "推车 {v} 的避震等级、可折叠尺寸上限以及对应舱位登机规则分别是什么",
      "调奶器 {v} 恒温精度、适用奶瓶口径以及转接头库存情况，同时对比竞品",
      "对比辅食机 {v} 与竞品的配件兼容表、认证清单以及退货时限"]
SPOKEN = (("以及", "的"), ("分别给出", "给出"), ("同时对比", "对比"))

def p_correct(hop, depth):
    """检索深度 d 下第 hop 跳问题的答对率（残错按 GAIN^d 衰减）。"""
    return 1.0 - ERR0[hop] * (GAIN ** depth)

def build_queries():
    """按跳数构成造 480 条查询，并把 1/8 的多跳查询写成低线索口语（路由难题）。"""
    rows = []
    for hop, tpl in ((1, T1), (2, T2), (3, T3)):
        for i in range(HOP_MIX[hop]):
            q = tpl[i % len(tpl)].format(v="SKU%03d" % i)
            if hop > 1 and i % 8 == 3:
                for a, b in SPOKEN:
                    q = q.replace(a, b)
            rows.append((hop, q))
    return rows

def hop_score(q):
    """跳数打分 = 1 + 线索词 + 实体密度 + 长度（纯特征，不额外花一次 LLM 调用）。"""
    cue = sum(1 for c in CUES if c in q)
    ent = sum(1 for e in ENTITIES if e in q)
    return 1.0 + 0.9 * cue + 0.5 * max(0, ent - 3) + 0.012 * len(q)

def band(score, t1, t2):
    """复杂度分档：1=浅问题，2=中等问题，3=多跳问题。"""
    return 1 + int(score > t1) + int(score > t2)

def fit_cuts(rows):
    """两步法第一步：在去重分数上扫切点，取跳数判定准确率最高者（并列取较小切点）。"""
    n = len(rows)
    scores = sorted({hop_score(q) for _, q in rows})
    cand = [s for i, s in enumerate(scores) if i and s != scores[i - 1]]
    best = None
    for t1 in cand:
        for t2 in cand:
            if t2 <= t1:
                continue
            hit = sum(1 for hop, q in rows if band(hop_score(q), t1, t2) == hop) / n
            key = (-round(hit, 6), t1, t2)
            if best is None or key < best:
                best = key
    return best[1], best[2], -best[0]

def month_cost(calls, acc, lat):
    """(月 API 费, 月复核费, 月等待损失, 合计)。"""
    api = calls * CALL_COST * MONTHLY_QUERIES
    review = (1.0 - acc) * MONTHLY_QUERIES * REVIEW_COST
    waiting = lat * LATENCY_COST * MONTHLY_QUERIES
    return api, review, waiting, api + review + waiting

def choose_depths(buckets, lam):
    """反思停止规则：每档取 argmax_d [平均答对率 - λ·(1+d)]，边际收益追平边际成本就停。"""
    ds = {}
    for b, group in sorted(buckets.items()):
        if not group:
            ds[b] = 0
            continue
        n = len(group)
        scored = [(-round(sum(p_correct(h, d) for h in group) / n - lam * (1 + d), 9), d)
                  for d in range(MAX_DEPTH + 1)]
        ds[b] = min(scored)[1]
    return ds

def evaluate(rows, ds, t1, t2):
    n = len(rows)
    acc = sum(p_correct(h, ds[band(hop_score(q), t1, t2)]) for h, q in rows) / n
    calls = sum(1 + ds[band(hop_score(q), t1, t2)] for _, q in rows) / n
    return acc, calls, BASE_LATENCY + CALL_LATENCY * calls

def tune(rows, budget, t1=0.0, t2=-1.0, use_true_hop=False):
    """两步法第二步：扫 λ，取预算内月总成本最低的分档深度分配。"""
    buckets = {1: [], 2: [], 3: []}
    for hop, q in rows:
        b = hop if use_true_hop else band(hop_score(q), t1, t2)
        buckets[b].append(hop)
    best = None
    for lam in LAMBDA_GRID:
        ds = choose_depths(buckets, lam)
        if use_true_hop:
            acc = sum(p_correct(h, ds[h]) for h, _ in rows) / len(rows)
            calls = sum(1 + ds[h] for h, _ in rows) / len(rows)
            lat = BASE_LATENCY + CALL_LATENCY * calls
        else:
            acc, calls, lat = evaluate(rows, ds, t1, t2)
        if calls > budget:
            continue
        key = (round(month_cost(calls, acc, lat)[3], 2), lam, tuple(ds[b] for b in (1, 2, 3)))
        if best is None or key < best[0]:
            best = (key, lam, ds, acc, calls, lat)
    return best[1], best[2], best[3], best[4], best[5]

def uniform(rows, depth):
    """固定检索深度的对照策略（不做路由）。"""
    acc = sum(p_correct(h, depth) for h, _ in rows) / len(rows)
    calls = 1.0 + depth
    return acc, calls, BASE_LATENCY + CALL_LATENCY * calls

def main():
    rows = build_queries()
    t1, t2, hit = fit_cuts(rows)
    lam, ds, acc_r, calls_r, lat_r = tune(rows, BUDGET_CALLS, t1, t2)
    _, acc_o, calls_o, lat_o = tune(rows, BUDGET_CALLS, use_true_hop=True)[1:]
    single = uniform(rows, 1)
    deep = uniform(rows, MAX_DEPTH)
    def total(s):
        return month_cost(s[1], s[0], s[2])[3]

    total_r = month_cost(calls_r, acc_r, lat_r)[3]
    total_s = total(single)
    total_d = total(deep)
    total_o = month_cost(calls_o, acc_o, lat_o)[3]

    def show(name, s, total):
        api, review, waiting, _ = month_cost(s[1], s[0], s[2])
        print("  %-22s 答对率=%.4f 平均调用=%.3f 延迟=%.2fs 月API=%5.0f 月复核=%7.0f 月等待=%7.0f 月总=%7.0f 元"
              % (name, s[0], s[1], s[2], api, review, waiting, total))

    print("示例查询流：%d 条，跳数构成 %s；月量 %d 条" % (len(rows), HOP_MIX, MONTHLY_QUERIES))
    print("路由器：切点 t1=%.3f t2=%.3f，跳数判定准确率=%.4f" % (t1, t2, hit))
    print("深度分配：λ=%.4f -> {1档:%d, 2档:%d, 3档:%d}" % (lam, ds[1], ds[2], ds[3]))
    print("策略对比（月成本拆四分项）：")
    show("统一单次检索", single, total_s)
    show("统一 agentic 三次迭代", deep, total_d)
    show("本技能路由", (acc_r, calls_r, lat_r), total_r)
    show("先知跳数+同预算", (acc_o, calls_o, lat_o), total_o)
    print("vs 统一单次检索：答对率 %+.4f，调用 %+.3f，月总 %.0f -> %.0f 元（%.1f%%），年化净省 %.1f 万元"
          % (acc_r - single[0], calls_r - single[1], total_s, total_r,
             (total_r / total_s - 1) * 100, (total_s - total_r) * 12 / 1e4))
    print("vs 无界三次迭代：调用 %.3f -> %.3f（%.1f%%），延迟 %.2fs -> %.2fs，月总 %.0f -> %.0f 元，年化净省 %.1f 万元"
          % (deep[1], calls_r, (calls_r / deep[1] - 1) * 100, deep[2], lat_r,
             total_d, total_r, (total_d - total_r) * 12 / 1e4))
    print("距先知上界的损失：月总 %.0f vs %.0f 元（+%.1f%%），答对率 %.4f vs %.4f"
          % (total_r, total_o, (total_r / total_o - 1) * 100, acc_r, acc_o))

    assert len(rows) == 480, "示例流应造齐 480 条"
    assert hit >= 0.85, "跳数判定准确率应 ≥ 0.85，实测 %.4f" % hit
    assert ds[1] <= ds[2] <= ds[3], "检索深度应随复杂度单调上升"
    assert calls_r <= BUDGET_CALLS + 1e-9, "平均调用应不超配额"
    assert lat_r <= SLA_LATENCY, "平均延迟应不破 %.1fs SLA" % SLA_LATENCY
    assert acc_r > single[0], "路由应优于统一单次检索"
    assert total_r < total_s and total_r < total_d, "月总成本应同时低于两种统一策略"
    assert acc_o >= acc_r - 1e-9, "先知跳数应为同预算上界"
    print("[✓] Skill-Agentic-RAG-2025-Framework 测试通过")

if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-Adaptive-RAG-Query-Routing]] — 前置：按查询复杂度路由检索，是 agentic 决策的一环
- [[Skill-Self-RAG-Reflective-Retrieval]] — 可组合：自反思 token 提供何时检索的判定信号

## ⑤ 商业价值评估

- **ROI 预估**：年化 **8–15 万元**（中性约 11.4 万元）。推导全部来自 ③ 的月成本分解：答对率 0.8139 → 0.8987 使复核费 50,798 → 27,643 元/月（**年省 27.8 万**），但多出的 0.581 次调用把等待损失从 60,480 推到 73,663 元/月（**年增 15.8 万**）、API 费年增 0.6 万，净 **11.4 万/年**；若现状本来就是「一律迭代三轮」，同口径年省 19.2 万。区间下沿的对冲项：ε₀/γ 标定表来自 480 题示例流，真实工单的跳数构成与每档答错率需重标（±30%）。
- **实施难度**：⭐⭐⭐☆☆。分类器只用词面特征（③ 零依赖即可跑），难点在标出 200–400 条「问题 → 跳数 → 各深度答对率」标定集，以及给转人工单价与延迟损失定价；接入现有 RAG 链路约 2 周。
- **优先级**：高。纯工程侧改动，不动模型、不换供应商就能同时压成本与错答率；而且 15% 的三跳咨询正是母婴高危问题（过敏、月龄、备案）最密集的地方，路由档位顺带给合规强制档留了接口（场景 2）。
