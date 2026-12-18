---
title: Streaming-RAG — 实时流式知识库动态更新
doc_type: knowledge
module: 08-知识图谱
topic: streamingrag-realtime-knowledge
status: stable
created: 2026-07-17
updated: 2026-10-28
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-StreamingRAG-Realtime-Knowledge

> **依据**：流式索引的通用工程做法（内容寻址的块身份 + 替换即删除 + 时效门）+ 本卡 ③ 的确定性夹具实测。仓库内未检索到对应 paper，本卡为**工程型**，不引用具体文献号；夹具、阈值与数字全部来自 ③，不是论文读数。
> **桥梁**：08-知识图谱 ↔ CVS-03 Tool、MCP与API连接（能力供给件）| **类型**：工程型（非论文萃取）
> **反直觉来源**：把「流式 RAG」理解成「换一个更快的向量库」是错的。③ 跑出来三件事：
> **增量本身不省成本，切块边界才省**——同一次政策编辑，按小节切块只重嵌 **1/6** 块；换成定长滑窗要重嵌 **4/5** 块，因为改动点之后的窗口整体平移、内容键全变。
> **只加不删比全量重建更危险**——全量重建至少不会留下旧条款；只加不删时，同一次查询的 top-2 会同时返回「允许 单次 促销 样品 豁免」与「不得 豁免」，把矛盾直接喂给模型。
> **最像问题的旧政策在裸相似度上排第一**——2025 旧规 `formula-claims-2025` 是 raw_top1；时效门把它排除后才答 2026 新规；而新规未入库时，正确行为是 `NO_FRESH_EVIDENCE` 拒答。
> **③ 实测**：冷启动 5 docs / 12 chunks / 12 embeds；重放同版本 0 embeds；局部编辑 1 embed（定长滑窗 4）；只加不删旧块可检索=True；时效门 raw_top1=旧规、usable=新规；无新证据 → `NO_FRESH_EVIDENCE`；同文重发新有效期 0 embeds 即恢复 `FRESH`；删除文档 3 块后查询拒答。

---

## ① 算法原理

### 核心思想：索引是文档流的物化视图，freshness 是索引的一列

静态 RAG 把索引当一次性快照，更新靠定时全量重建。流式 RAG 换成另一种心智模型：**索引是文档流的物化视图**——每个变更事件到达时，只对「内容真的变了」的块重算向量，只对「已经不存在」的块做删除；检索时同时检查块的年龄，超过时效界就拒答。三件事缺一不可：只做前两件会拿旧政策作答，只做第三件会在没有新证据时硬凑答案。

### 三个操作与一条不变式

```
upsert(doc_id, text, effective_at)   写入/替换一份文档
delete(doc_id)                       整份文档下线
search(query, k, now, Δ, τ)          带时效界的检索
```

不变式：**同一 `doc_id` 下，被替换的块必须删除，而不是留在索引里**。这条不变式比「增量写入」本身更重要——③ 的反面教材证明，只加不删会让同一份文档的两个版本同时可检索。

### 增量代价 = 集合差，不是集合增量

```
C(d)   文档 d 切块后的块集合
K(c)   块 c 的内容键 = blake2b(canonical_text)     # 规范化空白后哈希

upsert(d, d'):
    E = { c ∈ C(d') : K(c) ∉ K(C(d)) }            # 需要嵌入的块
    D = C(d) \ C(d')                              # 必须删除的块
    成本 = |E| 次嵌入 + |D| 次删除
```

如果增量索引只做 `C(d') = C(d) ∪ C(d')`（并集）、把 `D` 留在库里，就会出问题。这时旧条款仍然参与排序；在 ③ 的夹具里，旧文更短、与 query 的词面重合更集中，**裸余弦反而排第一**。

### 切块方式决定 |E|

```
定长滑窗（窗口 s、步长 s-o）：
    在位置 p 插入 δ 字符后，p 之后每个窗口的起点都平移，内容键全变
    |E| ≈ ceil((L - p) / (s - o))        # 与「改动点到文末的距离」成正比

按小节/段落边界切块：
    改动落在单个小节内时，只影响该小节
    |E| = 1                              # 与文档长度无关
```

这就是「增量」的成本不在向量库、而在切块器的原因。生产环境若用滚动哈希的内容定义切块（FastCDC 一类），也能在无文档结构时获得边界稳定性；本卡的夹具用段落边界，因为政策文档天然有小节。

### 时效门：年龄与相关性两个闸，缺一不可

```
A(q, t) = { c : cos(q, c) ≥ τ  ∧  t − c.effective_at ≤ Δ }
answer  = top-k A
A = ∅    →  NO_FRESH_EVIDENCE + must_do（补采/刷新后再答）
```

- **只有相关性闸**：旧政策只要词面像就会被答出。③ 的 `formula-claims-2025` 就是裸相似度的 raw_top1。
- **只有时效闸**：新鲜但与问题无关的块会被强行答出。相关性下限 τ 不能省。
- **`effective_at` 必须是源侧声明的生效日，不是抓取时间**。否则每次重爬都会把旧政策「洗新」，时效门自我欺骗——这是本卡最容易被实现错的一处。

### 「同文重发」为什么是 0 成本

内容键不变 → 向量复用；只更新 `effective_at`。③ 实测 `embeds=0, reused=1`，状态从 `NO_FRESH_EVIDENCE` 翻到 `FRESH`。这合法，因为源侧确实重新发布了同一文本（re-issue）；但若把 crawl time 当 `effective_at`，同一个机制就变成「假刷新」。

### 三种策略的取舍

| 策略 | 每次编辑重嵌 | 旧条款 | 结论 |
|---|---|---|---|
| 全量重建 | 全部块 | 不残留 | 安全但贵，只适合小库/离线 |
| 只加不删 | 仅新增块 | **仍可检索** | 最危险：省下的成本用错误答案偿还 |
| 内容寻址 + 删除 + 时效门 | 仅变更块 | 立即失效 | 本卡 |

### 关键假设（每条都能失效）

1. 变更以**文档级 upsert** 到达，且带源侧 `effective_at`。只发增量补丁、不发全文的事件流，算不出 `D`。
2. 内容键 = 规范化文本哈希。空白/格式变化不产生新块；但「改一个词」仍会重嵌整块——本卡不做语义近似去重。
3. 删除要么是显式事件，要么由全文 diff 推出。没有删除信号的 CDC 管道不满足本卡的不变式。
4. ③ 是单机单线程演示。生产需要**版本化快照 + 原子切换**，否则查询可能看到半应用的更新。
5. **新鲜 ≠ 正确**。时效门只排除「已知旧」的材料，不做事实校验；新文档也可能是错的或不完整的。

### ③ 的向量是什么（诚实边界）

③ 用的是 **128 维哈希词袋**：中文按字符 bigram、ASCII 按词切分，`blake2b` 映射到桶，L2 归一化后取余弦。它衡量的是**词面重合**，不是语义相似度；维度固定 128，哈希碰撞会带来噪声。因此 ③ 的所有数字都是**索引机制读数**（重嵌块数、块年龄、是否命中、是否拒答），**不是检索准确率**——本卡不宣称、也无能力给出任何「回答正确率」。

---

## ② 母婴出海应用案例

### 场景 A：婴儿车上架合规知识库（政策一年多次更新）

- **业务问题**：运营与客服 Agent 每天回答「这款婴儿车在美国站能不能上架、要不要 ASTM F833、促销样品能不能豁免 CPC」。政策会变：③ 的合成夹具模拟了 2026-10-01 的一次收紧——「所有 婴儿车 不得 豁免 认证，促销 样品 同样 需 提交 CPC」。知识库每天增量同步；如果同步只做「写入」不做「删除」，旧条款仍在索引里——③ 的反面教材里，同一次查询的 top-2 同时返回「允许 单次 促销 样品 豁免」与「不得 豁免」，模型看到两条互相矛盾的规则，回答会随检索顺序摆动。业务后果是按旧规放行，listing 进审核或下架。
- **数据要求**：政策文档按小节切块；每块带源侧声明的 `effective_at`；变更事件 = `doc_id + 全文 + effective_at`；检索侧要能按块年龄过滤。不需要买家个人信息，只需要政策原文与生效日期。
- **预期产出（量化，全部取自 ③ stdout）**：冷启动 5 docs / **12 chunks / 12 embeds**；重放同版本事件 **0 embeds**；改一条豁免规则只重嵌 **1/6** 块（同样的编辑换成定长滑窗要重嵌 **4/5** 块）；旧块被删除后全库不再含「允许」，查询 top1 返回「不得 豁免 认证」。
- **业务动作**：知识库更新后，Agent 只答新规；政策尚未同步到新版本时返回 `NO_FRESH_EVIDENCE` 转人工，不让 Agent 用旧规兜底。删除旧块的动作要进审计日志——「哪条旧规在什么时间失效」本身就是合规证据。

### 场景 B：奶粉广告功效宣称（新旧两版并存，旧版更像问题）

- **业务问题**：③ 的合成夹具里，2025 版只要求「真实 依据」，2026 版要求「提交 临床 依据 与 备案 编号」。两篇都在库里时，旧文更短、与 query 的词面重合更集中，**裸余弦排第一**（③：`raw_top1=formula-claims-2025`）。不设时效门，Agent 会引用旧规，给出「只要有真实依据即可投放」的错误结论。更糟的是新规还没入库时：库里只有旧文，任何相似度检索都会返回它，而且看起来「有来源、有条款」。
- **数据要求**：同一主题的多版本政策都要有 `effective_at`；检索必须带 Δ（本夹具 180 天）；新规未入库时不允许用旧规兜底。另需一条「该主题最新版本号」的元数据，用来区分「旧版仍有效」与「新版缺失」。
- **预期产出（量化）**：Δ=180d 下旧文被排除（`excluded_stale=1`），可用结果只剩 `formula-claims-2026`；若只有旧文（③ 的纸尿裤夹具），查询返回 `NO_FRESH_EVIDENCE`（`usable=0`），并附带 `must_do`；源侧重新发布同一文本、只改生效日时，**0 embeds** 即从 `NO_FRESH_EVIDENCE` 恢复到 `FRESH`。
- **业务动作**：旧规不参与回答，只作为历史版本留档审计；新规缺失时，Agent 明确说「政策未同步」，转合规/运营人工确认；同文重发只刷新有效期，不重算向量。

**口径说明**：③ 的政策文本（婴儿车/吸奶器/奶粉/纸尿裤条款）全部是**合成夹具**，不对应任何真实平台条款，不可作为合规依据；阈值（Δ=180 天、τ=0.30、窗口 80/20 字符）同样由合成语料标定，**未在真实平台政策库上校准**；180 天是风险口径，不是任何法规定义的时限。

---

## ③ 代码模板

```python
"""Streaming RAG: chunk-level incremental indexing + freshness-bounded retrieval.

Deterministic fixture, no model, no network. The "embedding" is a hashed bag of
CJK bigrams / ASCII words, so every printed number describes the INDEX, not
answer quality.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import date

import numpy as np

DIM = 128
MIN_SCORE = 0.30
NOW = date(2026, 10, 28)
STALENESS_DAYS = 180
TOKEN_RE = re.compile(r"[a-z0-9]+|[一-鿿]+")


def tokens(text):
    out = []
    for m in TOKEN_RE.finditer(text.lower()):
        chunk = m.group(0)
        if chunk[0].isascii() or len(chunk) == 1:
            out.append(chunk)
        else:
            out.extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return out


def embed(text, dim=DIM):
    v = np.zeros(dim, dtype=np.float64)
    for t in tokens(text):
        h = int.from_bytes(hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest(), "big")
        v[h % dim] += 1.0
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v


def canon(text):
    return " ".join(text.split())


def chunk_sections(text):
    return [p for p in (canon(x) for x in text.strip().split("\n\n")) if p]


def chunk_fixed(text, size=80, overlap=20):
    s = canon(text)
    step = size - overlap
    out, start = [], 0
    while start < len(s):
        out.append(s[start:start + size])
        if start + size >= len(s):
            break
        start += step
    return out


def chunk_key(doc_id, text):
    digest = hashlib.blake2b(canon(text).encode("utf-8"), digest_size=8).hexdigest()
    return "%s#%s" % (doc_id, digest)


@dataclass
class Chunk:
    doc_id: str
    text: str
    effective_at: date
    vector: np.ndarray


class StreamingIndex:
    def __init__(self, chunker):
        self.chunker = chunker
        self.chunks = {}
        self.by_doc = {}

    def upsert(self, doc_id, text, effective_at):
        pieces = self.chunker(text)
        new_text = {chunk_key(doc_id, p): p for p in pieces}
        old_keys = self.by_doc.get(doc_id, set())
        new_keys = set(new_text)
        embeds = reused = 0
        for key in sorted(new_keys):
            if key in self.chunks:
                # same content, source re-declared effective date
                self.chunks[key].effective_at = effective_at
                reused += 1
            else:
                self.chunks[key] = Chunk(doc_id, new_text[key], effective_at,
                                         embed(new_text[key]))
                embeds += 1
        dropped = old_keys - new_keys
        for key in dropped:
            del self.chunks[key]
        self.by_doc[doc_id] = new_keys
        return {"doc_id": doc_id, "chunks": len(new_keys), "embeds": embeds,
                "reused": reused, "dropped": len(dropped)}

    def delete(self, doc_id):
        keys = self.by_doc.pop(doc_id, set())
        for key in keys:
            del self.chunks[key]
        return len(keys)

    def _ranked(self, query):
        q = embed(query)
        rows = [(float(q @ c.vector), key) for key, c in self.chunks.items()]
        rows.sort(key=lambda r: (-r[0], r[1]))
        return rows

    def search(self, query, k=2, now=NOW, max_staleness_days=STALENESS_DAYS,
               min_score=MIN_SCORE):
        rows = self._ranked(query)
        raw_top = rows[:k]
        stale_in_raw = 0
        for _, key in raw_top:
            if (now - self.chunks[key].effective_at).days > max_staleness_days:
                stale_in_raw += 1
        fresh, excluded_stale = [], 0
        for score, key in rows:
            chunk = self.chunks[key]
            age = (now - chunk.effective_at).days
            if age > max_staleness_days:
                if score >= min_score:
                    excluded_stale += 1
                continue
            if score >= min_score:
                fresh.append((score, key, age))
        usable = fresh[:k]
        status = "FRESH" if usable else "NO_FRESH_EVIDENCE"
        return {"status": status, "results": usable, "raw_top": raw_top,
                "stale_in_raw_top": stale_in_raw, "excluded_stale": excluded_stale,
                "must_do": "" if usable else "补采并刷新政策原文后再答，不得用旧版政策作答"}

    def text_of(self, key):
        return self.chunks[key].text


class AppendOnlyIndex(StreamingIndex):
    """反面教材：只增量写入、不删除被替换的块。"""

    def upsert(self, doc_id, text, effective_at):
        pieces = self.chunker(text)
        new_text = {chunk_key(doc_id, p): p for p in pieces}
        embeds = reused = 0
        for key in sorted(new_text):
            if key in self.chunks:
                reused += 1
            else:
                self.chunks[key] = Chunk(doc_id, new_text[key], effective_at,
                                         embed(new_text[key]))
                embeds += 1
        self.by_doc[doc_id] = self.by_doc.get(doc_id, set()) | set(new_text)
        return {"doc_id": doc_id, "chunks": len(new_text), "embeds": embeds,
                "reused": reused, "dropped": 0}


STROLLER = """婴儿车 上架 类目 准入
美国站 婴儿车 需 提供 CPC 证书 与 儿童 产品 测试 报告。

婴儿车 结构 安全 认证
婴儿车 需 符合 ASTM F833 与 CPSIA 铅 含量 要求 方 可 上架。

婴儿车 认证 豁免 规则
旧版 规则 允许 单次 促销 样品 豁免 认证，无需 提交 CPC。

婴儿车 标签 与 说明书
标签 需 含 制造商 名称 与 批次 号，说明书 需 含 英文 与 西班牙文。

婴儿车 包装 与 跌落 测试
包装 需 通过 1.2 米 跌落 测试 并 保留 测试 记录。

婴儿车 售后 与 召回
召回 事件 需 在 24 小时 内 上报 平台。"""

STROLLER_V2 = STROLLER.replace(
    "旧版 规则 允许 单次 促销 样品 豁免 认证，无需 提交 CPC。",
    "自 2026-10-01 起 所有 婴儿车 不得 豁免 认证，促销 样品 同样 需 提交 CPC。",
)

PUMP = """吸奶器 上架 资质
吸奶器 属于 医疗器械 类目，需 提供 FDA 510(k) 编号。

吸奶器 电池 与 充电
吸奶器 内置 锂电池 需 提供 UN38.3 运输 测试 报告。

吸奶器 配件 兼容性
吸奶器 配件 需 标注 与 主机 型号 的 兼容 列表。"""

FORMULA_2025 = """奶粉 广告 功效 宣称
奶粉 广告 功效 宣称 需 真实 依据。"""

FORMULA_2026 = """奶粉 广告 功效 宣称 新规
自 2026 年 9 月 起 奶粉 广告 功效 宣称 需 提交 临床 依据 与 备案 编号 才 可 投放。"""

DIAPER = """纸尿裤 仓储 温湿度
纸尿裤 仓储 需 保持 相对 湿度 低于 60%，避免 受潮 霉变。"""


DOCS = [
    ("stroller-cn-listing", STROLLER, date(2026, 9, 1)),
    ("pump-us-listing", PUMP, date(2026, 9, 15)),
    ("formula-claims-2025", FORMULA_2025, date(2025, 3, 1)),
    ("formula-claims-2026", FORMULA_2026, date(2026, 9, 20)),
    ("diaper-storage", DIAPER, date(2025, 1, 1)),
]


def build_index(chunker):
    idx = StreamingIndex(chunker)
    return idx, [idx.upsert(doc_id, text, eff) for doc_id, text, eff in DOCS]


def run():
    print("=" * 66)
    print("Streaming RAG — 块级增量索引 + 时效门（确定性夹具）")
    print("=" * 66)

    # [1] cold build
    idx, cold = build_index(chunk_sections)
    cold_chunks = sum(s["chunks"] for s in cold)
    cold_embeds = sum(s["embeds"] for s in cold)
    print("[1] 冷启动: docs=%d chunks=%d embeds=%d (每块一次)"
          % (len(cold), cold_chunks, cold_embeds))

    # [2] replay identical event
    replay = idx.upsert("stroller-cn-listing", STROLLER, date(2026, 9, 1))
    print("[2] 重放同版本事件: chunks=%d embeds=%d reused=%d dropped=%d"
          % (replay["chunks"], replay["embeds"], replay["reused"], replay["dropped"]))

    # [4-prep] before edit, old clause is retrievable
    before = idx.search("婴儿车 豁免 认证", k=1, max_staleness_days=3650)
    before_key = before["results"][0][1]
    before_text = idx.text_of(before_key)

    # [3] local edit: section chunker vs fixed-window chunker
    edit = idx.upsert("stroller-cn-listing", STROLLER_V2, date(2026, 10, 1))
    fixed, _ = build_index(chunk_fixed)
    fixed_doc_before = len(fixed.by_doc["stroller-cn-listing"])
    fixed_edit = fixed.upsert("stroller-cn-listing", STROLLER_V2, date(2026, 10, 1))
    print("[3] 局部改一条规则:")
    print("    小节切块: 本文档 %d 块 embeds=%d reused=%d dropped=%d"
          % (edit["chunks"], edit["embeds"], edit["reused"], edit["dropped"]))
    print("    定长滑窗: 本文档 %d->%d 块 embeds=%d reused=%d dropped=%d"
          % (fixed_doc_before, len(fixed.by_doc["stroller-cn-listing"]),
             fixed_edit["embeds"], fixed_edit["reused"], fixed_edit["dropped"]))

    # [3b] counterexample: append-only incremental keeps the replaced clause
    naive = AppendOnlyIndex(chunk_sections)
    naive.upsert("stroller-cn-listing", STROLLER, date(2026, 9, 1))
    naive.upsert("stroller-cn-listing", STROLLER_V2, date(2026, 10, 1))
    naive_hit = naive.search("婴儿车 豁免 认证", k=2, max_staleness_days=3650)
    naive_texts = [naive.text_of(key) for _, key, _ in naive_hit["results"]]
    naive_old = any("允许" in t for t in naive_texts)
    naive_both = naive_old and any("不得 豁免" in t for t in naive_texts)
    print("[3b] 只加不删（反面教材）: 旧块可检索=%s 同一次 top-2 含矛盾=%s"
          % (naive_old, naive_both))

    # [4] supersession: the old clause must be gone, not merely outranked
    after = idx.search("婴儿车 豁免 认证", k=1, max_staleness_days=3650)
    after_key = after["results"][0][1]
    after_text = idx.text_of(after_key)
    old_still_indexed = before_key in idx.chunks
    print("[4] 旧条款可检索性: 改前含「允许」=%s 改后含「允许」=%s 旧块仍在索引=%s"
          % ("允许" in before_text, "允许" in after_text, old_still_indexed))
    print("    改后 top1: %s" % after_text)

    # [5] freshness gate: stale twin ranks first, but is excluded
    formula = idx.search("奶粉 广告 功效 宣称", k=2)
    raw_doc = idx.chunks[formula["raw_top"][0][1]].doc_id
    usable_docs = [idx.chunks[key].doc_id for _, key, _ in formula["results"]]
    print("[5] 时效门: raw_top1=%s stale_in_raw_top=%d 排除旧块=%d -> usable=%s"
          % (raw_doc, formula["stale_in_raw_top"], formula["excluded_stale"],
             usable_docs))

    # [6] no fresh evidence: refuse instead of answering from stale policy
    diaper = idx.search("纸尿裤 湿度", k=2)
    print("[6] 无新鲜证据: query=纸尿裤 湿度 -> %s (usable=%d stale=%d)"
          % (diaper["status"], len(diaper["results"]), diaper["excluded_stale"]))

    # [7] same text, source re-declared effective date: 0 embeds, freshness restored
    reaffirm = idx.upsert("diaper-storage", DIAPER, date(2026, 10, 20))
    diaper2 = idx.search("纸尿裤 湿度", k=2)
    print("[7] 同文重发新有效期: embeds=%d reused=%d 状态 %s -> %s"
          % (reaffirm["embeds"], reaffirm["reused"], diaper["status"], diaper2["status"]))

    # [8] delete: document chunks leave the index
    removed = idx.delete("pump-us-listing")
    pump = idx.search("吸奶器 510(k)", k=2)
    print("[8] 删除文档: pump-us-listing 移除 %d 块 -> 查询 %s"
          % (removed, pump["status"]))

    # ---------------- assertions ----------------
    assert cold_chunks == cold_embeds and cold_chunks > 0, "冷启动应每块嵌入一次"

    assert replay["embeds"] == 0 and replay["dropped"] == 0, "同版本重放必须无写入"

    assert edit["embeds"] == 1 and edit["dropped"] == 1 and edit["reused"] == 5, \
        "局部编辑应只重嵌 1 块、复用 5 块、丢弃 1 块"
    assert fixed_edit["embeds"] > edit["embeds"], \
        "定长滑窗的编辑级联成本应高于小节切块"

    assert "允许" in before_text, "改前应检索到旧豁免条款"
    assert "允许" not in after_text and "不得 豁免" in after_text, "改后不得再答旧条款"
    assert not old_still_indexed, "被替换的旧块必须删除，而不是留在索引里"
    assert naive_old and naive_both, "只加不删时必须仍能检索到旧条款（反面教材）"
    assert not any("允许" in idx.text_of(key) for key in idx.chunks), \
        "正确实现下旧条款不得残留在索引任何位置"

    assert raw_doc == "formula-claims-2025", "夹具应让旧政策在裸相似度上排第一"
    assert formula["stale_in_raw_top"] >= 1, "裸 top-k 应包含过期块"
    assert formula["excluded_stale"] >= 1, "时效门应排除过期块"
    assert formula["status"] == "FRESH" and usable_docs == ["formula-claims-2026"], \
        "有时效内的同主题文档时必须只答新规"

    assert diaper["status"] == "NO_FRESH_EVIDENCE" and not diaper["results"], \
        "只有过期证据时必须拒答"
    assert diaper["must_do"], "拒答必须给出可执行动作"

    assert reaffirm["embeds"] == 0 and reaffirm["reused"] == 1, "同文重发不应重嵌"
    assert diaper2["status"] == "FRESH", "源侧重发新有效期后应恢复可答"

    assert removed == 3 and pump["status"] == "NO_FRESH_EVIDENCE", "删除后不得再检索到该文档"
    assert len(idx.by_doc) == 4 and len(idx.chunks) == cold_chunks - removed, \
        "索引块数应与增删账目一致"

    print("[✓] Skill-StreamingRAG-Realtime-Knowledge 测试通过")


if __name__ == "__main__":
    run()
```

## ④ 技能关联

- 分工（同层）：[[Skill-KG-Incremental-Update]] — 那张卡管三元组/图谱的增删改（主键配对、单值关系 UPDATE）；本卡管可检索文本块的内容寻址与替换删除，两者解决的是不同层级的「增量」。
- 对照（检索结构）：[[Skill-HippoRAG-v2-Knowledge-Integration]] — 图上 PPR 多跳检索解决「词面够不着」；本卡解决「文档更新后旧块还在」。两者可叠加：先用图检索找候选，再用本卡的时效门筛掉过期块。
- 对照（保留 vs 失效）：[[Skill-TG-RAG-Temporal-Knowledge-Graph]] — 时序图谱保留同一实体的多个历史版本用于演化分析；本卡在运营问答里要求旧版不可检索，因为对 Agent 来说「保留旧政策」等于「保留一个可被引用的错误答案」。
- 可组合：[[Skill-HNSW-ANN-Vector-Index-Engineering]] — 向量索引后端；本卡的增量契约要求后端支持按内容键删除/更新，而不只是 append。
- 可组合：[[Skill-Market-Signal-Realtime-Collection]] — 变更事件源（政策页抓取、版本对比、生效日抽取）；本卡消费它产出的 `doc_id + 全文 + effective_at`。
- 可组合：[[Skill-Real-Time-Inventory-Event-Stream]] — 同一套「事件 + 时效」模式在库存域的实例，可复用其事件幂等与重放纪律。

## ⑤ 商业价值评估

**ROI 算式与口径**

```
年化净收益 ≈ 下架减损 + 工时节省 − 运行成本
```

| 项 | 口径（单店） | 年化 |
|---|---|---|
| 下架减损 | 单 SKU 政策下架 3 天 × 2,000–5,000 元/天 × 每年避免 2 次 | 1.2–3.0 万元 |
| 工时节省 | 政策核对 0.4 h/天 × 250 天 × 50–80 元/h | 0.5–0.8 万元 |
| 运行成本 | 维护 1 人日/月 × 12 × 600–1,000 元/人日 | −(0.7–1.2) 万元 |
| **净收益** | 上三项相加 | **0.5–3.1 万元/年** |

- **口径说明**：以上金额为**内部估算，非实测财务数据**。下架频次、日销额、人工单价都应替换为自家后台的真实值；多店/服务商口径按店铺数线性放大，未验证。
- **工程效率指标（未折算成金额）**：同一次政策编辑的重嵌块数 **4 → 1**（定长滑窗 → 小节切块），即嵌入调用减少 **75%**；若用按量计费的 embedding API，这一项直接对应 API 成本，若自托管则对应 CPU/延迟。该比例来自 5 文档夹具，不能外推为生产吞吐。
- **未计入的尾部风险**：重复政策违规可能导致类目权限处罚或账号审核，其损失远高于表中的运行成本，但发生概率与金额无法从公开数据可靠估算，故不写进算式——本卡的优先级建立在「错误答案会被当成正确答案执行」这个不对称风险上，而不是期望 ROI 的数字大小。

**实施难度**：⭐⭐☆☆☆（内容键 + 小节切块 + `effective_at` + 两个过滤条件；难点在文档管道的版本事件与生效日抽取，不在算法）

**优先级评分**：⭐⭐⭐⭐☆（政策类知识持续变化，且旧答案没有任何报错信号；fail-closed 的 `NO_FRESH_EVIDENCE` 把静默错误变成显式待办）

**评估依据**：③ 实测三件事——(1) 同一编辑小节切块重嵌 1/6、定长滑窗 4/5，说明增量成本由切块边界决定；(2) 只加不删时旧条款仍可检索且 top-2 出现矛盾条款，说明「替换即删除」不是优化而是正确性要求；(3) 旧政策在裸相似度上排第一、时效门排除后只答新规、无新规时拒答，说明 freshness 必须作为检索的硬门而不是排序的软加权。

**未验证项**

- Δ=180 天、τ=0.30、窗口 80/20 字符均为夹具设定，**未用真实政策语料做标注校准**，可能存在漏报（该拒答却答了）或误报（该答却拒答）。
- 128 维哈希词袋只衡量词面重合；同义改写（「豁免」vs「免除」）与跨语言改写（中英政策对照）的召回**未测**。
- `effective_at` 依赖源侧声明。若采集管道用抓取时间落库，时效门会被「重爬即刷新」静默绕过——这是实现事故，不是算法缺陷，但必须在管道层加校验。
- 单线程演示，无并发控制与原子切换；生产环境查询可能读到半应用的更新，需要版本化快照/双缓冲。
- 新鲜 ≠ 正确：新文档也可能错、可能缺条款；本卡不做事实一致性校验。
- 同一文档内的重复段落会被内容键折叠成一块（无法区分出现次数）；跨文档样板段落未去重，N 份文档就是 N 份向量。
- 只处理「全文 upsert」事件；只发补丁不发全文的源，需要额外的补丁合并层才能算集合差。
