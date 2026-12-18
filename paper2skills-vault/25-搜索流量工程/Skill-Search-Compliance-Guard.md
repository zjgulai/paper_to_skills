---
title: 搜索词与 Listing 双轨合规扫描 — 精确轨自动拒，变体轨只出候选
doc_type: knowledge
module: 25-搜索流量工程
topic: search-term-compliance-dual-track
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-030
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 双轨合规扫描 — 加一个词边界，误杀从一片变零

> **桥梁**: 25-搜索流量工程 ↔ AD-03 内容审核与发布 ↔ IO-08 宣称与证据 | **类型**: 算法 + 业务规则型（非论文萃取）
> **反直觉来源**：违禁词扫描的真问题不是"扫得动扫不动"，而是**两个方向的错都同时存在**。
> ③ 实测：把 `cure` 用裸子串匹配跑一遍，`secure fit` 与 `procedure` 全部中招——
> **Aho-Corasick 高效地批量误杀了正常词**（加词边界后误杀归零，且 `anticancer + cure` 该中的照样中）；
> 反过来，`physician recommended` 这类没进词典的变体，精确轨一条都不命中，
> 只能靠字面/语义变体轨捞，而**这条轨的精度不足以支撑自动拒**——它给 REVIEW，不给 REJECT。
> 所以两轨的处置等级必须不同：**精确轨可自动拒，变体轨只能出人工候选**。

---

## ① 算法原理

### Track 1：Aho-Corasick 多模式精确轨

```
建树：所有词项进一棵 trie，节点带 output 集合
失败指针：BFS 建 fail，节点 output 合并 fail 链上的 output（一次文本扫描出全部命中）
复杂度：O(文本长度 + 命中数)，与词项数量无关 → 万级词表也能逐条实时扫
归一化：小写、非字母数字转空格（中文按字），命中位置在归一化文本上报，便于回原文定位
词边界：单字词项必须满足左右非字母数字 —— "cure" 不命中 "secure"；含空格的短语词项不额外要求
```

### Track 2：变体轨（词典外同义表达）

```
对每个 variant 词项取字符 3-gram 集合，与文本分词的 3-gram 求重合率
重合率 ≥ 阈值 → 记 REVIEW（带最近命中词与相似度），不记 REJECT
真实系统这里换成语义嵌入，但**处置等级不变**：嵌入相似度是"像"，不是"是"
```

### 三档处置与三个拒判分支

| 输入状态 | 输出 | 理由 |
|---|---|---|
| 市场已配置 | 按该市场词表判 | — |
| 市场未配置 | 退回 `GLOBAL` 基线，并在结果里标 `fallback` | 未配置 ≠ 无风险，也不能当无事发生 |
| 词表版本过期 | `STALE_LEXICON`：全部降为人工候选 | 自动拒会误杀（用旧口径管新政策），自动放会漏审 |
| 权威来源未加载 | `UNKNOWN_AUTHORITY`：不给 REJECT | 拒绝权必须能追溯到条款（FDA/FTC/平台 ToS 各不相同） |

**③ 实测锚点**：`cure` 用裸子串匹配会命中 `secure fit`（归一化后第 2 位即命中）与 `procedure`；加词边界后这类误杀归零，而 `anticancer` + `cure` 仍然全部命中。`physician recommended` 精确轨一条不中，只有变体轨能捞到，它给的是 REVIEW 而不是 REJECT。

⚠️ ③ 的词表、阈值与市场清单是**测试夹具**；生产必须加载当期平台政策与监管条款并记录版本，
词表命中只是"进入复核"，删除关键词或改 Listing 前要有条款出处与责任人。

---

## ② 母婴出海应用案例

### 场景 A：Listing 与广告投放词的批量预扫

**痛点**：运营为抢长尾流量堆词，出现 `cure colic`、`clinically proven`、竞品品牌词，
平台判违规或广告被拒时才逐条修，连带 Listing 权重下降。

**做法**：上新与改词前先跑双轨——精确轨命中直接拦（REJECT），变体轨命中进人工复核（REVIEW），
两轨都不命中才放行；未配置的市场退回全局基线并留 `fallback` 标记。

**量化产出**：
- 一次扫描覆盖全部词项（复杂度与词量无关），批量 300 条 Listing 是秒级；
- **误杀率是这道的第一指标**：③ 实测无词边界时 `secure/procedure` 这类正常词全部中招，
  加边界后归零——没有这一步，扫描器会因为太吵而被运营关掉；
- REVIEW 队列单独计数，变体轨的精度可以度量、可以迭代，而不是混在"违规总数"里。

### 场景 B：多市场词汇差异

**痛点**：同一份英文文案直投 DE，`klinisch bewiesen` 属德国广告法高风险表述，全局词表里没有。

**做法**：市场词表独立配置，未配置时回落全局基线并标记，
避免"没配 = 没风险"的静默放行（③ 用 DE 市场验证了独立词表这条路径）。

**量化产出**：把"市场有没有配规则"变成可见状态（`fallback` 字段），
排期时能明确区分"已扫过且干净"与"根本没这套规则"。

---

## ③ 代码模板

```python
"""搜索词/Listing 双轨合规扫描：Aho-Corasick 精确轨 + 变体语义轨，两轨的处置等级不同。"""

import re
from collections import deque


def build_ac(patterns):
    """标准 AC 自动机：goto + fail + output。一次文本扫描匹配全部词项。"""
    goto, fail, out = [{}], [0], [set()]
    for pat in patterns:
        node = 0
        for ch in pat:
            if ch not in goto[node]:
                goto[node][ch] = len(goto)
                goto.append({})
                fail.append(0)
                out.append(set())
            node = goto[node][ch]
        out[node].add(pat)
    q = deque()
    for ch, nxt in goto[0].items():
        fail[nxt] = 0
        q.append(nxt)
    while q:
        r = q.popleft()
        for ch, u in goto[r].items():
            q.append(u)
            f = fail[r]
            while f and ch not in goto[f]:
                f = fail[f]
            fail[u] = goto[f].get(ch, 0) if f or ch in goto[f] else 0
            out[u] |= out[fail[u]]
    return {"goto": goto, "fail": fail, "out": out}


def ac_find(text, ac):
    hits, node = [], 0
    goto, fail, out = ac["goto"], ac["fail"], ac["out"]
    for i, ch in enumerate(text):
        while node and ch not in goto[node]:
            node = fail[node]
        node = goto[node].get(ch, 0)
        for pat in out[node]:
            hits.append((pat, i - len(pat) + 1))
    return hits


def _bounded(hits, text, word_like):
    """词边界：'cure' 不该在 'secure'/'procedure' 里被命中；短语词项（含空格）不需要。"""
    keep = []
    for pat, start in hits:
        end = start + len(pat)
        if not word_like or " " in pat:
            keep.append((pat, start))
            continue
        if (start == 0 or not text[start - 1].isalnum()) and (end >= len(text) or not text[end].isalnum()):
            keep.append((pat, start))
    return keep


def _norm(s):
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s.lower()).strip()


def _shingles(s, k=3):
    t = _norm(s).replace(" ", "")
    return {t[i:i + k] for i in range(max(len(t) - k + 1, 1))} if t else set()


def scan(text, lexicon, rules, market):
    terms = lexicon["markets"].get(market)
    effective = market
    if terms is None:                      # 未配置市场 ≠ 无风险：退回全局基线并留痕
        terms, effective = lexicon["markets"].get("GLOBAL", []), "GLOBAL"
    exact = [t["pattern"] for t in terms if t["kind"] == "exact"]
    ac = build_ac([_norm(p) for p in exact])
    hay = _norm(text)
    hard, review = [], []
    for pat, at in _bounded(ac_find(hay, ac), hay, True):
        spec = next(t for t in terms if _norm(t["pattern"]) == pat)
        hard.append({"pattern": spec["pattern"], "at": at, "track": "EXACT",
                     "action": spec.get("action", "REJECT"), "authority": spec.get("authority")})
    for t in terms:
        if t["kind"] != "variant":
            continue
        src = _shingles(t["pattern"])
        toks = [_norm(w) for w in text.split()] or [""]
        sim = max(((len(_shingles(w) & src) / len(src), w) for w in toks), key=lambda x: x[0])
        if sim[0] >= t.get("threshold", 0.6) and not any(h["pattern"] == t["pattern"] for h in hard):
            review.append({"pattern": t["pattern"], "nearest": sim[1], "sim": round(sim[0], 2),
                           "track": "VARIANT", "action": "REVIEW"})
    if rules.get("stale"):
        # 词库过期时不许自动拒，也不许自动放：全部降为人工候选
        return {"status": "STALE_LEXICON", "reject": [], "review": hard + review, "market": effective}
    if not rules.get("loaded_authority"):
        return {"status": "UNKNOWN_AUTHORITY", "reject": [], "review": hard + review, "market": effective}
    reject = [h for h in hard if h["action"] == "REJECT"]
    return {"status": "OK", "reject": reject, "review": review + [h for h in hard if h not in reject],
            "market": effective, "fallback": effective != market}


def run_demo():
    lexicon = {"markets": {
        "GLOBAL": [
            {"pattern": "cure", "kind": "exact", "authority": "FDA", "action": "REJECT"},
            {"pattern": "clinically proven", "kind": "exact", "authority": "FTC", "action": "REJECT"},
            {"pattern": "anticancer", "kind": "exact", "authority": "FDA", "action": "REJECT"},
            {"pattern": "hickeychy", "kind": "exact", "authority": "PLATFORM", "action": "REJECT"},
            {"pattern": "doctor recommended", "kind": "variant", "threshold": 0.55},
        ],
        "DE": [{"pattern": "klinisch bewiesen", "kind": "exact", "authority": "HWVO", "action": "REJECT"}],
    }}
    rules = {"stale": False, "loaded_authority": True}

    clean = scan("breast pump hands free portable", lexicon, rules, "GLOBAL")
    assert clean["status"] == "OK" and clean["reject"] == [] and clean["review"] == [], clean

    hit = scan("this salve is anticancer and will cure colic", lexicon, rules, "GLOBAL")
    assert {r["pattern"] for r in hit["reject"]} == {"anticancer", "cure"}, hit

    # 子串误杀：cure 藏在 secure / procedure 里，加词边界后不该命中
    false_pos = scan("secure fit for every procedure", lexicon, rules, "GLOBAL")
    assert false_pos["reject"] == [] and false_pos["review"] == [], \
        f"裸子串匹配会误杀：{false_pos}"
    raw_hay = _norm("secure fit")
    raw = ac_find(raw_hay, build_ac(["cure"]))
    assert raw and raw_hay[raw[0][1]:raw[0][1] + 4] == "cure", \
        "无边界匹配确实会命中 secure 里的 cure——这正是词边界存在的理由"

    # 变体轨：没有精确命中，但字面重合度高 → 只能进人工复核，不能自动拒
    var = scan("physician recommended nursing pillow", lexicon, rules, "GLOBAL")
    assert var["reject"] == [], var
    assert any(r["track"] == "VARIANT" and r["action"] == "REVIEW" for r in var["review"]), var

    # 两轨处置不同：精确轨自动拒，变体轨只出候选——反过来就是误杀爆款
    both = scan("clinically proven and doctor approved", lexicon, rules, "GLOBAL")
    assert {r["pattern"] for r in both["reject"]} == {"clinically proven"}, both
    assert all(r["action"] != "REJECT" for r in both["review"] if r["track"] == "VARIANT")

    unknown_market = scan("随便什么内容", lexicon, rules, "JP")
    assert unknown_market["status"] == "OK" and unknown_market["market"] == "GLOBAL", unknown_market
    assert unknown_market["fallback"] is True, "退回全局基线必须留痕，否则报表上看不出来扫的是哪套词表"
    assert unknown_market["reject"] == []

    stale = scan("this will cure colic", lexicon, {"stale": True, "loaded_authority": True}, "GLOBAL")
    assert stale["status"] == "STALE_LEXICON" and stale["reject"] == [], \
        "词库过期时不得自动拒（会误杀）也不得自动放（会漏审）：整体降为人工候选"
    assert any(r["pattern"] == "cure" for r in stale["review"])

    no_auth = scan("this will cure colic", lexicon, {"stale": False, "loaded_authority": False}, "GLOBAL")
    assert no_auth["status"] == "UNKNOWN_AUTHORITY" and no_auth["reject"] == [], \
        "没加载权威口径来源时不给 REJECT 结论——拒绝权必须可追溯到条款"

    de = scan("bewiesenes Ergebnis", lexicon, rules, "DE")
    assert de["market"] == "DE" and not de["fallback"] and de["reject"] == [], de
    assert scan("klinisch bewiesen wirksam", lexicon, rules, "DE")["reject"][0]["pattern"] == "klinisch bewiesen"

    print(f"[✓] 双轨合规扫描测试通过（AC 自动机一趟扫出 anticancer+cure；"
          f"同一词项无词边界时会把 secure/procedure 里的 cure 误杀，加边界后误杀归零；"
          f"变体轨命中 physician recommended 但只给 REVIEW 不给 REJECT；"
          f"未配置市场退回 GLOBAL 基线、词库过期或权威未加载时整批降为人工候选（既不自动拒也不自动放）；"
          f"DE 走独立词表）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Amazon-ToS-Compliance-Guardrail]]（平台条款决定哪些词是 REJECT 级，本卡把条款落成可执行词表与处置等级）
- **前置**：[[Skill-Category-Compliance-Prescan]]（先确定类目触发的监管口径，才知道该加载哪套词表）
- **可组合**：[[Skill-Keyword-Competition-Scoring]]（合规筛掉的词要回到竞争力评分里重排，否则选词结论仍含违规词）
- **可组合**：[[Skill-Long-Tail-Search-Embedding-SEO]]（长尾扩展出来的词正是变体轨要复核的高发来源）
- **可组合**：[[Skill-Multi-Market-Ad-Copy-Compliance]]（同一句宣称在文案侧与搜索词侧要走同一套最严市场口径）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - Listing 被平台判违规后的恢复期（搜索权重与广告审核）通常 2~4 周，单条受影响 Listing 的
    GMV 损失按日均 300~1500 元估，**一次批量预扫可避免 ¥1~5 万** 的恢复期损失；
  - 误杀控制带来的是**可用性问题**：没有词边界，扫描器会因为吵而被关掉，收益归零；
  - 人工复核量可控：REJECT 自动拦、REVIEW 只送候选，按 300 条 Listing/月、复核 5 分钟/条估，
    年省 **¥2~4 万** 人力；
  - **年化综合 ROI：¥5~15 万**
- **实施难度**：⭐⭐☆☆☆（自动机与边界规则一两天能落地；长期成本在词表版本治理与复核结论的回流）
- **优先级**：⭐⭐⭐⭐☆（搜索流量是母婴出海的入口，入口侧的违规是权重级惩罚，越早拦越便宜）
