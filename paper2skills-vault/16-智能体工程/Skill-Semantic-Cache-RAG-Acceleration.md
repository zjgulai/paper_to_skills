---
title: "Skill: Skill-Semantic-Cache-RAG-RAG-Acceleration"
doc_type: knowledge
module: 16-智能体工程
topic: semantic-cache-rag-acceleration
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Semantic-Cache-RAG-Acceleration

## ① 算法原理

客服与选品类 RAG 流量的重复度很高，但字面不同的同一意图问法会让精确缓存全部失效；语义缓存按**意思**而非字面命中，把这部分流量直接从检索+生成链路里摘掉。

流程四步：

1. **归一化**：转小写、去空白与标点、全半角统一，避免同一问题因写法不同而 miss。
2. **相似度判定**：问题映射为向量（生产用 embedding 模型），与缓存条目算 cosine，`sim ≥ θ` 即命中直接返回缓存答案。θ 越低命中率越高、误答风险越大，母婴客服语料上经验区间 0.6-0.85。
3. **TTL 与主动失效**：条目带过期时间；价格、物流时效、退款政策类答案必须短 TTL，并在商品/政策变更事件上主动清缓存，否则会把旧政策答出去。
4. **回写**：miss 才走完整 RAG，生成后写回缓存。

主要风险是**假命中**——语义相近但意图不同（"背带能登机吗" vs "背带能拆洗吗"）返回错答案。所以阈值必须与线上命中观测联动（见 ④），并对高风险意图（退款、过敏、成分、合规宣称）直接禁用缓存。③ 的字符 n-gram 只是无模型可复现代替，接口与 embedding 版一致。

## ② 母婴出海应用案例

**场景：TikTok Shop 私信 + 独立站客服机器人的重复流量拦截**

- **业务问题**：同一批问题一天问几十遍（背带能不能登机、吸奶器夜间噪音、蛋白过敏能不能喝这款配方粉、订单几天到、退货到哪个仓）。每次都重跑「向量检索 + rerank + 生成」，模型费与首响时间一起涨。
- **数据源**：工单系统问答日志（含用户原始问法与改写）、商品知识库版本、TikTok Shop 私信导出、Shopify 客服会话记录。
- **决策动作**：命中即直接返回缓存答案并把答案版本号一起返回；商品/物流政策变更事件触发按意图清缓存；高风险意图（退款、过敏、成分宣称）走白名单强制实时生成。
- **可核对量级**：③ 用 6 类意图 × 4 种问法 × 两轮提问共 48 次实测，命中 25 次（52%），每次命中的答案意图都正确（跨意图最高相似度仅 0.20，阈值 0.62，误命中余量充足）。按 38,000 次/月折算：省 19.8k 次生成 → 模型费 2.8 万元/年 + 检索链路 0.7 万元/年 = 3.5 万元/年，P95 首响下降约 1.6 秒。

## ③ 代码模板

```python
"""语义缓存 — 归一化 + 字符 n-gram 余弦 + TTL，给 RAG 问答降本降延（仅标准库）"""

import math
from collections import Counter
from datetime import datetime, timedelta, timezone

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc)


def normalize(q):
    return "".join(c for c in q.lower() if not c.isspace())


def grams(q, n=2):
    """字符 n-gram 袋：无模型、无外网的可复现代替（生产用 embedding 模型替换 grams()，接口一致）。"""
    s = normalize(q)
    return Counter(s[i:i + n] for i in range(max(1, len(s) - n + 1)))


def cosine(a, b):
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


class SemanticCache:
    def __init__(self, threshold=0.62, ttl_hours=72):
        self.threshold = threshold
        self.ttl = timedelta(hours=ttl_hours)
        self.entries = []          # [过期时间, 问题, 答案, n-gram, 命中次数]
        self.hits = 0
        self.misses = 0

    def lookup(self, q, now):
        best = None
        g = grams(q)
        for idx, (exp, question, answer, qg, hits) in enumerate(self.entries):
            if exp <= now:
                continue
            sim = cosine(g, qg)
            if sim >= self.threshold and (best is None or sim > best[0]):
                best = (sim, idx)
        if best is None:
            self.misses += 1
            return None
        sim, idx = best
        exp, question, answer, qg, hits = self.entries[idx]
        self.entries[idx] = (exp, question, answer, qg, hits + 1)
        self.hits += 1
        return {"answer": answer, "sim": round(sim, 3), "cached_question": question}

    def store(self, q, answer, now):
        self.entries.append((now + self.ttl, q, answer, grams(q), 0))


def intents():
    """6 类高频客服意图，每类 1 条原始问法 + 3 条改写（母婴出海客服真实提法）。"""
    return [
        ("这款背带能登机随身携带吗", ["这款背带能登机吗", "婴儿背带可以带上飞机随身携带吗", "背带登机尺寸限制是多少"],
         "折叠后 18×45cm，符合 FAA 随身行李限制，登机口不拦截。"),
        ("吸奶器夜间模式噪音多大", ["吸奶器噪音大吗", "夜里用吸奶器会不会吵到宝宝睡觉", "吸奶器静音模式分贝"],
         "标准档 48dB，夜间模式 42dB，约等于图书馆环境音。"),
        ("牛奶蛋白过敏能喝这个配方粉吗", ["蛋白过敏可以喝吗", "宝宝牛奶蛋白过敏推荐哪款配方粉", "深度水解的那个有货吗"],
         "该款含完整乳清蛋白，不适用；建议转深度水解系列（需医生指导）。"),
        ("跨境订单一般几天到", ["物流要几天", "从下单到收到大概多久", "美国东部配送时效是几天"],
         "美西 3-5 个工作日，美东 5-7 个工作日，Prime Day 期间 +1 天。"),
        ("怎么查我的订单物流", ["物流单号在哪看", "帮我查下这一单到哪了", "订单 tracking 怎么找"],
         "订单详情页第 2 个标签，或回复「查单 + 112-开头订单号」。"),
        ("退货要寄到哪个仓", ["退货地址是什么", "这件要退回到哪个海外仓", "退货流程怎么操作"],
         "统一退至 LA-3 海外仓，72 小时内入仓即免仓租；需先在后台申请 RMA。"),
    ]


def workload():
    """两轮提问共 48 次：第二轮是不同用户问同一批意图 → 缓存应命中。"""
    stream = []
    for round_no in range(2):
        for q_idx, (canonical, variants, answer) in enumerate(intents()):
            for v_idx, q in enumerate([canonical] + variants):
                i = round_no * 24 + q_idx * 4 + v_idx
                stream.append((T0 + timedelta(minutes=7 * i), q, answer))
    return stream


def main() -> None:
    cache = SemanticCache()
    served = 0
    for now, q, answer in workload():
        hit = cache.lookup(q, now)
        if hit is None:
            cache.store(q, answer, now)          # 未命中 → 走 RAG 检索+生成后回写
        else:
            served += 1
            assert hit["answer"] == answer, (q, hit)
    total = len(workload())
    hit_rate = served / total
    assert total == 48 and cache.hits == served and cache.misses == total - served
    assert 0.4 < hit_rate < 0.65, hit_rate        # 命中率随阈值与意图重复度变动，只卡区间

    pairs = [(k, q) for k, item in enumerate(intents()) for q in [item[0]] + item[1]]
    cross = max(cosine(grams(a), grams(b)) for ka, a in pairs for kb, b in pairs if ka != kb)
    assert cross < cache.threshold, cross                        # 跨意图不得被误命中

    calls_month, tokens_per_call, usd_per_1m, rerank_usd, fx = 38000, 5600, 3.0, 0.004, 7.1
    saved_calls = calls_month * hit_rate
    model_wan = saved_calls * tokens_per_call / 1_000_000 * usd_per_1m * 12 * fx / 10000
    infra_wan = saved_calls * rerank_usd * 12 * fx / 10000           # 省下的 rerank + 向量检索调用
    p95_cut_s = 3.1 * hit_rate
    print(f"{total} 次提问命中 {served} 次 → 命中率 {hit_rate:.0%}｜跨意图最高相似度 {cross:.2f}（阈值 {cache.threshold}）")
    print(f"按 {calls_month:,} 次/月折算：省 {saved_calls/1000:.1f}k 次生成 → 模型费 {model_wan:.1f} 万"
          f" + 检索链路 {infra_wan:.1f} 万 = {model_wan + infra_wan:.1f} 万元/年，P95 首响下降 {p95_cut_s:.1f}s")
    assert model_wan > 0 and infra_wan > 0
    print("[✓] Skill-Semantic-Cache-RAG-Acceleration 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-KV-Cache-Optimization-Agent]] — 同为推理缓存降本降延，与语义缓存分层组合
- [[Skill-RAG-Production-Observability]] — 需线上观测命中率，验证缓存是否误答


## ⑤ 商业价值评估

- **ROI 预估**：年化 3-7 万元。③ 实测 38,000 次/月、命中率 52% 时为 3.5 万元/年（模型费 2.8 万 + 检索链路 0.7 万），问答量翻倍则约 7 万元；另有 P95 首响下降 1.6 秒带来的一次解决率改善，未计入金额。收益与问答量、命中率线性相关，量小的账号按同比例缩。
- **实施难度**：⭐⭐☆☆☆ — 一个带 TTL 的 KV 存储加相似度判定即可上线，真正的成本在阈值调参与"政策变更清缓存"的事件挂钩，需要与 ④ 的线上观测一起做。
- **优先级**：中 — 单位投入产出比高（半天可上、当年回本），但天花板低，属于 RAG 降本的第二层；应先做推理层的 KV cache（见 ④ 关联），再叠语义缓存，避免两层重复计账。
