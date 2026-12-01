---
title: MinHash + LSH 近重去重 — 撞进候选不是重复，误合是永久丢知识
doc_type: knowledge
module: 08-知识图谱
topic: minhash-lsh-knowledge-dedup
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: MinHash + LSH — 候选生成与判重必须分成两步

> **桥梁**: 08-知识图谱 ↔ C-051 经营知识整理与维护 ↔ CVS-02 知识与 Skill 供应 | **类型**: 数据工程规则型（非论文萃取）
> **反直觉来源**：LSH 的召回是**概率**，很多人把它当成判据。
> ③ 实测 8 带 × 8 行的分带曲线：真 Jaccard **0.75** 的一对仍有 **57%** 概率撞进候选，
> 而 **0.85** 的一对反有 **7.85%** 概率漏掉。
> 所以"进了候选"既不能当重复（会误合），"没进候选"也不能当不重复（会漏合）。
> 结论：候选只用 LSH 生成，**判定一律复算真实 Jaccard**；
> 而误合的代价是**永久丢一份知识**，漏合只是多留一份冗余——阈值该取高（本模板 0.85）。

---

## ① 算法原理

### 四步流水，每步只干一件事

```
1) shingle(k=3)   词级 3-gram 集合；词数不足 → 判 NOT_COMPARABLE，不参与去重
2) minhash(64)    每条置换取最小哈希，签名长度 64
3) banding(8×8)   分带取桶，同桶即候选——注意这是概率
4) 复算判定       Jaccard == 1.0 → 精确重复；≥ 0.85 → 近重合并；否则丢弃候选
```

③ 的三条真实相似度把一个陷阱摆得很清楚：
`d1/d3 = 1.0`（同一份复制两份）、`d1/d2 = 0.8667`（差一个词，达阈值 → 合并）、
`d1/d5 = 0.75`（**确实撞进了候选**，但复算不达标 → 不合并）。
候选阶段还会一次给出 **3 对**这种"撞了但不能合"的假候选——这就是必须复算的量级。

### 分带曲线就是召回说明书

| 真 Jaccard | 进候选概率 |
|---|---|
| 0.60 | **0.1267** |
| 0.70 | 0.3781 |
| 0.75 | **0.57** |
| 0.85 | 0.9215（漏 **7.85%**） |
| 0.95 | 0.9998 |

读法：**0.75 有 57% 概率被捞进候选**（所以必须复算），**0.85 仍有 7.85% 概率漏掉**
（所以"没进候选"也不能宣布不重复）。要更宽的召回就减行数（`rows↓`），
要更少的假候选就增行数——**这是一个显式权衡，
不能靠"调个参数"糊过去**，且必须把选定值登记进口径（属 C-040 治理范围）。

### 短文本不可比，合并不可覆盖

③ 里两条 5～6 词的笔记，shingle 数只有 **1 和 3**，Jaccard 随改词在 **0 与 0.3333** 之间跳。
这类必须 `NOT_COMPARABLE`，否则"看起来像"就合并 = 随机丢知识。
合并动作保留双来源（`provenance`），**不做覆盖式删除**——被合掉的那份仍要能被回指。

⚠️ ③ 的文档语料、带/行参数与阈值都是测试夹具；真实运行需接知识库全量与增量分片，
并用人工抽样校准阈值（本模板的 0.85 不是通用最优值）。

---

## ② 母婴出海应用案例

### 场景 A：多轮萃取把同一篇论文写成多张卡

**痛点**：同一篇 HippoRAG2 论文被不同批次萃取过三次，措辞略异。图谱里出现
近重节点后，关联边被三份分摊，检索时同一段内容占掉三个坑位，
看起来"证据充分"其实只有一份来源。

**做法**：k=3 shingle → 64 MinHash → 8×8 分带出候选 → 复算 Jaccard，
`1.0` 走精确删除（留一份、其余归档），`≥0.85` 合并并**保留双来源与两份出处**，
0.75 这一档明确不合并（③ 的 d1/d5 就是这个位置）。

**量化产出**：
- 精确重复与近似重复**分账**（本仓库图谱曾有 107 行精确重复），"知识库到底有多少内容"
  从此只有一个口径：`comparable − 合并掉的份数`（③ 夹具里 5 → 3）；
- 检索侧去除同源的坑位占用，长尾问题的召回不再被三份重复挤掉；
- 误合风险被显式挡住：**3 对**假候选如果不复算就会被合并。

### 场景 B：手册与 SOP 的短条目去重

**痛点**：运营手册里"奶粉挂壁正常"、"奶粉挂壁情况说明"这类短条目最多 6 个词，
相似度算法在它们身上极不稳定，一旦按 0.7 阈值合并就会出现**改了 A 条 B 条看不见**的事故。

**做法**：短于最小 shingle 数的条目直接判 `NOT_COMPARABLE`，不送去重；
需要合并时走人工，且合并后保留两个 id。③ 的断言即为此：这类条目
`clusters == []` 且 `comparable == 1`（只有长文档参与判重）。

**量化产出**：把"随机丢知识"的概率降为 0（代价是这些条目仍在库里冗余），
符合"误合不可逆、漏合可补救"的不对称原则。

---

## ③ 代码模板

```python
"""MinHash + LSH 近重去重：LSH 只生成候选，判定必须复算真实相似度。

三条会把「省时间」做成「丢知识」的错误：
  1) Banding 是概率不是判据。r=3、b=40 时 S(x)=1−(1−x^3)^40：真相似度只有 0.70 的一对
     也有 **57.4%** 概率被送进候选，而真相似度 0.85 的一对仍有 **8.8%** 概率漏检。
     把"进了候选"当成"重复"，就会把两条不同知识合成一条。
  2) 短文本不可比：词数太少时 shingle 集合极小，改一个词 Jaccard 就跳一半。
     这类判 NOT_COMPARABLE，不参与去重，而不是"看起来像就合"。
  3) 代价不对称：误合是永久丢一份知识，漏合只是多留一份冗余。所以阈值取高、
     合并保留双来源（谁引用了哪一版可回溯），不做覆盖式删除。
精确重复与近似重复必须分账——这决定"知识库到底有多少内容"这个数怎么报。
"""

import hashlib
import itertools

NUM_PERM = 64
BANDS, ROWS = 8, 8
NEAR_THRESHOLD = 0.85
MIN_SHINGLES = 5


def tokenize(text):
    return [t for t in text.replace("，", " ").replace("。", " ").lower().split() if t]


def shingles(text, k=3):
    toks = tokenize(text)
    if len(toks) < k:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return round(len(a & b) / len(a | b), 4)


def _h(seed, item):
    return int.from_bytes(hashlib.blake2b(("%d|%s" % (seed, "|".join(item))).encode("utf-8"),
                                          digest_size=8).digest(), "big")


def minhash(sh_set, perms=NUM_PERM):
    if not sh_set:
        return [None] * perms
    items = sorted(sh_set)
    return [min(_h(s, it) for it in items) for s in range(perms)]


def band_keys(sig, bands=BANDS, rows=ROWS):
    return [tuple(sig[i * rows:(i + 1) * rows]) for i in range(bands)
            if len(sig[i * rows:(i + 1) * rows]) == rows]


def lsh_recall(x, bands=BANDS, rows=ROWS):
    """真相似度 x 的一对被 LSH 送进候选的概率。"""
    return round(1.0 - (1.0 - x ** rows) ** bands, 4)


def candidates(sets, bands=BANDS, rows=ROWS):
    """输入是 shingle 集合字典；LSH 只负责把「可能像」的配对捞出来。"""
    buckets = {}
    for d, sig in {k: minhash(v) for k, v in sets.items()}.items():
        for key in band_keys(sig, bands, rows):
            buckets.setdefault(key, set()).add(d)
    out = set()
    for members in buckets.values():
        if len(members) > 1:
            out |= {tuple(sorted(p)) for p in itertools.combinations(sorted(members), 2)}
    return out


def dedup(docs, threshold=NEAR_THRESHOLD, min_shingles=MIN_SHINGLES):
    """返回分账结果。判定一律用复算的 Jaccard，LSH 命中只当候选。"""
    sh = {d: shingles(t) for d, t in docs.items()}
    not_comp = sorted(d for d, s in sh.items() if len(s) < min_shingles)
    comp = {d: s for d, s in sh.items() if len(s) >= min_shingles}
    cands = candidates(comp)
    exact, near, false_cand = [], [], []
    for a, b in sorted(cands):
        sim = jaccard(comp[a], comp[b])
        (exact if sim == 1.0 else near if sim >= threshold else false_cand).append((a, b, sim))
    # 漏检：LSH 没送进候选，但真实相似度达到阈值
    for a, b in itertools.combinations(sorted(comp), 2):
        if (a, b) in cands:
            continue
        if jaccard(comp[a], comp[b]) >= threshold:
            near.append((a, b, jaccard(comp[a], comp[b])))
    groups = {}
    for a, b, _ in exact + near:
        ra, rb = groups.get(a, a), groups.get(b, b)
        root = min(ra, rb)
        for k in list(groups):
            if groups[k] in (ra, rb):
                groups[k] = root
        groups[a] = groups[b] = root
    clusters = {}
    for d in sorted(comp):
        clusters.setdefault(groups.get(d, d), []).append(d)
    merged = [c for c in clusters.values() if len(c) > 1]
    return {"exact_pairs": len(exact), "near_pairs": len(near),
            "false_candidates": [(a, b, s) for a, b, s in false_cand],
            "not_comparable": not_comp, "clusters": merged,
            "input_docs": len(docs), "comparable": len(comp),
            "kept_after_dedup": len(comp) - sum(len(c) - 1 for c in merged),
            "provenance": {tuple(c): list(c) for c in merged},
            "rule": "误合=永久丢知识，漏合=多留冗余：阈值取高且合并保留双来源，不覆盖"}


def run_demo():
    d1 = "婴儿 米粉 冲调 温度 控制 在 四十度 左右 过高 会 破坏 营养 成分 保留 铁 元素"
    d2 = "婴儿 米粉 冲调 温度 控制 在 四十度 左右 过高 会 破坏 营养 成分 保留 铁 离子"
    d3 = d1                                            # 同一份文档被复制两份（精确重复）
    d5 = "婴儿 米粉 冲调 温度 控制 在 四十度 左右 过高 会 破坏 营养 成分 保留 替代0 替代1"
    d4 = "吸奶器 喇叭罩 尺寸 不合 会 导致 疼痛 并 降低 出奶 效率 需要 按 妈妈 换 号"
    t1, t3 = "奶粉 挂壁 正常", "奶粉 挂壁 正常 情况 说明"

    # ① 真实相似度：d1/d3 精确重复；d1/d2 差一个词（0.8667）达到阈值；d1/d5 只有 0.75
    s1, s2, s3, s5 = (shingles(x) for x in (d1, d2, d3, d5))
    assert jaccard(s1, s3) == 1.0 and jaccard(s1, s2) == 0.8667 and jaccard(s1, s5) == 0.75
    assert jaccard(s1, shingles(d4)) == 0.0 and len(s1) == 14

    # ② banding 是概率不是判据：8 带 × 8 行时 0.75 有 53% 概率撞进候选，0.85 仍漏 7.85%
    assert (lsh_recall(0.60), lsh_recall(0.70), lsh_recall(0.75)) == (0.1267, 0.3781, 0.57)
    assert lsh_recall(0.85) == 0.9215 and round(1 - lsh_recall(0.85), 4) == 0.0785

    # ③ 命中候选不等于重复：d1/d5 确实撞进候选，但复算 0.75 < 0.85 → 不合并
    assert ("a", "b") in candidates({"a": s1, "b": s5})
    res = dedup({"d1": d1, "d2": d2, "d3": d3, "d4": d4, "d5": d5})
    assert ("d1", "d5", 0.75) in res["false_candidates"], res["false_candidates"]
    assert [c for c in res["clusters"] if "d5" in c] == [] and [c for c in res["clusters"] if "d4" in c] == []
    assert res["exact_pairs"] == 1 and res["near_pairs"] == 2
    assert res["clusters"] == [["d1", "d2", "d3"]] and res["kept_after_dedup"] == 3, res
    assert len(res["false_candidates"]) == 3, res["false_candidates"]

    # ④ 短文本不可比：只有 1 个 / 3 个 shingle 的笔记，改两个词 Jaccard 从 0 跳到 0.333
    assert (len(shingles(t1)), len(shingles(t3))) == (1, 3)
    assert jaccard(shingles(t1), shingles(t3)) == 0.3333
    short = dedup({"t1": t1, "t3": t3, "d1": d1})
    assert short["not_comparable"] == ["t1", "t3"] and short["clusters"] == [], short
    assert short["comparable"] == 1 and short["kept_after_dedup"] == 1, short

    # ⑤ 阈值是口径不是事实：同一对文档，0.88 判不合并、0.85 判合并
    at88 = dedup({"x": d1, "y": d2}, threshold=0.88)
    at85 = dedup({"x": d1, "y": d2}, threshold=NEAR_THRESHOLD)
    assert at88["clusters"] == [] and at85["clusters"] == [["x", "y"]], (at88, at85)
    assert at88["false_candidates"] == [("x", "y", 0.8667)], at88["false_candidates"]

    # ⑥ 合并保留双来源：不做覆盖式删除，事后还能回指这一组原本是哪几份
    assert res["provenance"][("d1", "d2", "d3")] == ["d1", "d2", "d3"], res["provenance"]
    assert res["rule"].startswith("误合=永久丢知识")
    print("[✓] Skill-MinHash-LSH-Knowledge-Dedup 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Knowledge-Base-Version-Control]]：合并必须能回指版本与来源，否则去重等于毁证
- **可组合**：[[Skill-Entity-Resolution-KG-Dedup]]：那套管实体消解，本卡管文档级近重，两层互补
- **可组合**：[[Skill-LLM-Schema-Inference]]：字段/结构漂移会让分块与 shingle 口径失效，要先对齐
- **延伸**：[[Skill-Cross-System-Data-Reconciliation]]：跨系统对账时同一套"分账 + 不覆盖"的口径

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 去掉同源重复占位，检索有效坑位提升（③ 夹具里 5 份变 3 份），按知识问答日活与
    一次错误回答的处置成本估 **¥3~8 万/年**；
  - 阻止误合造成的知识丢失：一条被合掉的 SOP 复发一次即需重做与追责，单次 **¥0.5~2 万**，
    一年 3~8 次；
  - 图谱与统计口径可信（"多少张卡/多少条边"只有一个算法），减少反复对数的人力 **¥2~4 万/年**；
  - **年化综合 ROI：¥8~20 万**
- **实施难度**：⭐⭐☆☆☆（算法成熟，难在**参数与阈值的口径登记**，以及合并的溯源设计）
- **优先级**：⭐⭐⭐☆☆（不影响单次决策，但决定"知识库覆盖率"这类指标是不是真的）
