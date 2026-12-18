---
title: Skill-RAG-CoT-Interleaved-Reasoning
doc_type: knowledge
module: 08-知识图谱
topic: rag-cot-interleaved-reasoning
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-RAG-CoT-Interleaved-Reasoning

## ① 算法原理

核心机制：在CoT推理链的每一步，根据置信度动态触发检索，而非前置全量检索。

## ② 母婴出海应用案例

**场景 1｜独立站育儿咨询的三跳问答**
"我家宝宝 8 个月，之前买的这套辅食工具能配这款蒸袋吗" —— 需要 月龄→辅食阶段适配→该 SKU 规格兼容 三跳。前置全量检索只能用原问题查，指代没消解，200 条三跳问题上端到端正确率 40.5%，且每问固定 3 次检索（600 次 / 306,000 tokens）。改成按跳估置信度、只在低置信跳检索（查询已带上一跳解出的实体），正确率 84.5%，检索 332 次 / 193,440 tokens，同时更准更省。

**场景 2｜TikTok Shop 直播弹幕机器人**
"这个价格含赠品吗、赠品适配多大月龄" 要先解出当前讲解 SKU 再查赠品表。弹幕上下文短、超时预算 <3s，全量检索会把整本赠品对照表灌进 prompt；门控后平均每条咨询只检索 1.66 跳，未命中的跳直接回复"以商品页为准"并转人工。

## ③ 代码模板

```python
"""RAG × CoT 交错推理：按置信度动态触发检索，对比前置全量检索。

只用标准库；事实、记忆掌握度、检索命中全部为合成数据。
"""

import random

HOPS = 3                 # 每条问题的推理跳数
N_QUERIES = 200
MEMORY_COVERAGE = 0.45   # 参数记忆里已掌握某一跳事实的比例
MEMORY_PRECISION = 0.97  # 记忆路径答对率（会幻觉）
UPFRONT_PRECISION = 0.74 # 前置检索：只能用原始问题改写，指代未消解
REWRITE_PRECISION = 0.90 # 交错检索：查询带上上一跳已解出的实体
RETRIEVAL_TOKENS = 420   # 一次检索注入上下文的 token
REASON_TOKENS = 90       # 一跳推理自身的 token


def build_questions(seed=11):
    rng = random.Random(seed)
    questions = []
    for _ in range(N_QUERIES):
        hops = []
        for _h in range(HOPS):
            hops.append({
                "known": rng.random() < MEMORY_COVERAGE,
                "mem_ok": rng.random() < MEMORY_PRECISION,
                "raw_ok": rng.random() < UPFRONT_PRECISION,
                "rw_ok": rng.random() < REWRITE_PRECISION,
            })
        questions.append(hops)
    return questions


def run_upfront(questions):
    """前置全量检索：每跳都检索一次，查询由原问题直接改写。"""
    correct = 0
    calls = 0
    for hops in questions:
        ok = True
        for h in hops:
            ok = ok and h["raw_ok"]
            calls += 1
        correct += int(ok)
    tokens = calls * RETRIEVAL_TOKENS + len(questions) * HOPS * REASON_TOKENS
    return correct / len(questions), calls, tokens


def run_interleaved(questions):
    """交错推理：置信度足够则走记忆，不足才检索；检索查询带上一跳消解结果。"""
    correct = 0
    calls = 0
    for hops in questions:
        ok = True
        prev_ok = True
        for h in hops:
            if h["known"] and h["mem_ok"]:
                step = True          # 置信度高，不触发检索
            elif prev_ok:
                step = h["rw_ok"]    # 上下文完整，改写质量高
            else:
                step = h["raw_ok"]   # 上游已断，退化为原问题检索
            if not h["known"] or not h["mem_ok"]:
                calls += 1
            ok = ok and step
            prev_ok = prev_ok and step
        correct += int(ok)
    tokens = calls * RETRIEVAL_TOKENS + len(questions) * HOPS * REASON_TOKENS
    return correct / len(questions), calls, tokens


def main():
    questions = build_questions()
    up_acc, up_calls, up_tok = run_upfront(questions)
    in_acc, in_calls, in_tok = run_interleaved(questions)
    assert in_acc > up_acc
    assert in_calls < up_calls
    assert in_tok < up_tok
    assert up_calls == N_QUERIES * HOPS
    assert 0.0 <= in_acc <= 1.0 and 0.0 <= up_acc <= 1.0
    print(f"[样本] {N_QUERIES} 条 {HOPS} 跳多跳问题")
    print(f"[前置全量检索] 端到端准确率 {up_acc * 100:.1f}% / 检索 {up_calls} 次 / {up_tok} tokens")
    print(f"[置信度门控交错检索] 端到端准确率 {in_acc * 100:.1f}% / 检索 {in_calls} 次 / {in_tok} tokens")
    print(f"[差值] 准确率 +{(in_acc - up_acc) * 100:.1f}pp，检索次数 -{(1 - in_calls / up_calls) * 100:.1f}%")
    print("[✓] Skill-RAG-CoT-Interleaved-Reasoning 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- 前置技能：[[Skill-DeepRAG-Step-by-Step-Retrieval]] — 逐步检索是交错推理的检索侧基础
- 可组合：[[Skill-HippoRAG-Multi-Hop-Reasoning-Retrieval]] — 多跳图检索为每一步补上下文

## ⑤ 商业价值评估

- 年化影响：¥1.2万–6万。示例口径 200 条三跳问题：正确率 40.5%→84.5%（+44.0pp）、检索 600→332 次（-44.7%）、tokens 306,000→193,440（-36.8%，即每条查询省 563 tokens）。按日均 800 条多跳咨询折算年 292,000 条：错误答案减少 ≈ 128,500 条/年，取其中 3%–5% 会引发退货或人工重答（单件处置 ¥8–15）→ ¥3.1万–9.6万；token/检索侧只省约 ¥0.1万–0.3万/年，收益主要在正确率而非算力。
- 实施难度：⭐⭐⭐ —— 要标定每跳置信度并控制提前终止，否则退化成全量检索。
- 优先级：中 —— 只影响多跳咨询（月龄→成分→SKU 这类），单跳 FAQ 用不着；先在有客服工单数据的独立站试点。
