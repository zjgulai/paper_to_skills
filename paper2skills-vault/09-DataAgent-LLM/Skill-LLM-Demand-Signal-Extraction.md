---
title: LLM 从非结构化数据抽取需求信号 — 评论/社媒挖掘
doc_type: knowledge
module: 09-DataAgent-LLM
topic: llm-demand-signal-extraction
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
expert_seats:
  - AGT-006
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill Card: LLM 从非结构化数据抽取需求信号 — "提到的人多"不等于"需求大"

> **桥梁**: 09-DataAgent-LLM ↔ 07-NLP-VOC ↔ CO-08 需求与机会识别 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：从评论里抽"需求信号"，最容易被一个直觉带偏——**按提及次数排序**。
> 但同一句抱怨被复制刷屏、一条"不想要这个颜色"、一句单纯的陈述，
> 都会污染"提及次数"。真正的信号要先**去重、辨否定、分形态（请求/意见/事实）、落到具体方面**，
> 才轮得到计数。

---

## ① 算法原理

### 抽取的四道工序（先清洗，后计数）

```
1) 落方面：每条只归到允许的方面集合中的一项；落不到 → 丢弃（不硬塞进"其他"）
2) 去重：同文本（同模板刷屏）只计一次 —— 去重前的提及数不是需求强度
3) 辨否定：出现"不想/不要/不需要"等否定 → 不计入该方面需求
4) 分形态：request（希望/如果能…） > opinion（我觉得/似乎…） > fact（陈述）
```

### 三条规则

1. **提及量 ≠ 需求强度**。去重前的计数会被刷屏、模板评论放大，必须先按文本去重再计数。
2. **否定不计入需求**。"不想要蓝色"与"想要蓝色"在计数上相反；
   只用关键词命中会把两者合并，得出相反的结论。
3. **请求形态权重更高**。"希望能折叠"比"它是黑色的"更接近真实需求，
   排序时应让 `requests` 优先于原始 `count`。

### 输出必须落到方面

给一个全局情感分（好评率 4.6 星）对产品决策几乎无用；
把信号落到"容量/便携/质量/价格"等具体方面，才能回答"下一步改哪里"。

---

## ② 母婴出海应用案例

### 场景 A：从刷屏评论里识别真需求

**痛点**：某婴儿背带的一星评论里，同一句"带子太短"在短时间内出现几十次
（疑似有组织的差评或模板复制）。一个按提及次数排序的 Agent 把它列为头号问题，
团队据此改短带子；实际上真实的高频请求是"希望能单手调节"。

**做法**：先按文本去重，再去否定、分形态；排序以 `requests` 优先。
"带子太短"去重后只剩 1 条 `fact`，"能单手调节"是 `request`，排序后后者胜出。

**量化产出**：把"刷屏量=需求量"换成"去重后的请求优先"；避免把改款预算花在被放大的伪信号上。

### 场景 B：否定表达导致的相反结论

**痛点**：客服系统把"不想要赠品奶嘴"和"想要赠品奶嘴"都当作"奶嘴"相关提及，
汇总出"奶嘴需求旺盛"，运营据此给所有 SKU 加赠奶嘴，反而推高了退货。

**做法**：否定词命中即从该方面需求中剔除；同时把"赠品"与"奶嘴规格"分成不同方面，
避免把不同诉求混在一个计数里。

**量化产出**：把"关键词命中"换成"语义方向可辨"；因否定误判导致的错误加赠/退货下降。

---

## ③ 代码模板

```python
"""需求信号抽取：区分事实/意见/请求；否定不计入需求；近重复评论先去重再计数；
提及量不等于需求强度；信号必须落到具体方面，未知方面不硬塞。"""

NEGATIONS = ("不想", "不要", "不需要", "no longer", "don't")
REQUEST_MARKERS = ("希望", "要是", "如果能", "wish", "would love")
OPINION_MARKERS = ("我觉得", "感觉", "seems", "似乎")


def classify(text):
    low = text.lower()
    if any(m in low for m in REQUEST_MARKERS):
        return "request"                              # 请求比单纯提及更强的需求信号
    if any(m in low for m in OPINION_MARKERS):
        return "opinion"
    return "fact"


def is_negated(text):
    low = text.lower()
    return any(n in low for n in NEGATIONS)


def extract(reviews, aspects):
    seen_sig, signals = set(), {}
    for r in reviews:
        aspect = r.get("aspect")
        if aspect not in aspects:
            continue                                  # 未知方面丢弃，不硬塞
        sig = r["text"].strip().lower()               # 近重复去重（同模板刷屏不放大）
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        if is_negated(r["text"]):
            continue                                  # 明确"不想要"不计需求
        bucket = signals.setdefault(aspect, {"count": 0, "requests": 0, "opinions": 0, "facts": 0})
        bucket["count"] += 1
        bucket[classify(r["text"]) + "s"] += 1
    return signals


def rank(signals):
    """请求优先、其次去重后的提及数——真实需求更常以请求形态出现，而非刷屏式提及。"""
    return sorted(signals.items(), key=lambda kv: (-kv[1]["requests"], -kv[1]["count"], kv[0]))


def run_demo():
    reviews = [
        {"id": 1, "text": "希望有更大的容量", "aspect": "容量"},
        {"id": 2, "text": "希望有更大的容量", "aspect": "容量"},      # 与 id1 完全重复
        {"id": 3, "text": "我觉得价格有点贵", "aspect": "价格"},
        {"id": 4, "text": "不想要蓝色", "aspect": "颜色"},            # 否定 → 不计
        {"id": 5, "text": "如果能折叠就好了", "aspect": "便携"},
        {"id": 6, "text": "底部容易开裂", "aspect": "质量"},
        {"id": 7, "text": "赠品很合适", "aspect": "未定义方面"},      # 未知方面 → 丢弃
    ]
    sig = extract(reviews, aspects={"容量", "价格", "颜色", "便携", "质量"})

    assert sig["容量"]["count"] == 1, "近重复评论必须先去重再计数（原始提及 2，去重后 1）"
    assert "颜色" not in sig, "否定表达（不想要）不得计入需求"
    assert "未定义方面" not in sig, "未知方面不得硬塞"
    assert sig["便携"]["requests"] == 1 and sig["价格"]["opinions"] == 1 and sig["质量"]["facts"] == 1

    order = [a for a, _ in rank(sig)]
    assert order[0] in ("便携", "容量") and order[1] in ("便携", "容量"), "请求型信号应排在前面"

    raw_mentions = sum(1 for r in reviews if r["aspect"] == "容量")
    assert raw_mentions == 2 and sig["容量"]["count"] == 1, "提及量 ≠ 需求强度（去重前后不同）"

    print("[✓] 需求信号抽取测试通过（近重复去重；否定不计需求；未知方面丢弃；请求/意见/事实分开；"
          "排序请求优先；提及量与去重后计数不同）")


if __name__ == "__main__":
    run_demo()
```

**接真实语料时**：`aspect` 由分类模型或词表给出，允许集合来自产品维度定义；
否定与请求识别可换成 LLM 判定，但**去重与"请求优先"这两条必须保留**；
输出按方面汇总（count/requests/opinions/facts），供产品与运营定改款优先级。

---

## ④ 技能关联

- **前置**：[[Skill-LLM-Review-Structured-Extraction]]（先做结构化抽取，本卡在结构上抽需求信号）
- **可组合**：[[Skill-Causal-Sentiment-Attribution]]（把情感/信号归因到具体方面，与本卡的"落方面"互补）
- **可组合**：[[Skill-LLM-Review-Manipulation-Detection]]（刷屏/操纵评论识别与本卡的去重规则同源）
- **延伸**：[[Skill-Demand-Signal-Nowcasting]]（本卡给方面级需求信号，交给预测卡做趋势/领先判断）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 改款方向选错：一次改款失误常达数万元，去重+请求优先把它挡在立项前；
  - VOC 人工阅读：按每月 3000 条评论、人工 2 小时计，**年省约 ¥1.5~3 万人力**；
  - 否定误判导致的错误加赠/退货：`is_negated` 直接消除该类反向结论；
  - **年化综合 ROI：¥4~8 万**（主要是把"提到多"换成"请求强"）。
- **实施难度**：⭐⭐☆☆☆（四道工序 + 一个排序；难在维护好"允许方面"集合）
- **优先级**：⭐⭐⭐☆☆（有稳定评论/社媒语料的品类收益明显）
