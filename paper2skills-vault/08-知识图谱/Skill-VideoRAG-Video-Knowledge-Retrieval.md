---
title: 视频知识库检索（VideoRAG）— 只读字幕的检索会漏掉画面里的那半条证据
doc_type: knowledge
module: 08-知识图谱
topic: videorag-video-knowledge-retrieval
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 视频知识库检索（VideoRAG）— 只读字幕的检索会漏掉画面里的那半条证据

> **依据**：视频片段索引与跨模态检索的工程规则（半开时间区间、双路通道可用性、跨语言字幕归属），不是某篇论文的方法复现；本卡用合成确定性向量演示判定顺序与边界，不引用任何模型权重，也不承诺真实编码器的对齐强度。
> **桥梁**: 08-知识图谱 ↔ CVS-02 知识与Skill供应（能力供给件）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：把视频做成知识库的瓶颈不是「向量不够好」，而是「文本通道的缺口被静默吃掉」——只按 ASR 检索时，纯画面片段（无字幕）与跨语言片段（外文字幕）都进不了候选，而系统看起来一切正常；必须把这两类判成 NO_TRANSCRIPT，再让视觉通道单独兜住它们。
> ③ 实测：4 个片段里 2 条判 NO_TRANSCRIPT（s1 无字幕 / s3 英文字幕）；查「蓝光」时仅文本通道 Top1 是 s2（-0.022，压根没有 s1），双路融合后 s1 以 **0.6263** 回到 Top1；边界 t=10.0s 半开区间只归 s1，闭区间同时命中 s0 与 s1；t=40.0s（片尾）判 OUT_OF_RANGE。

## ① 算法原理

视频知识库检索（VideoRAG）的核心不是「给视频建向量」，而是**为每个片段维护两条独立通道，并诚实记录哪条通道缺席**。判定必须是定序的流水线，因为换一个顺序就会得出不同结论：

**第一步：切片用半开区间。** 把视频切成时序片段，每段记为 `[start, end)`。边界点只属于后一个片段，这样任何时刻恰好被一个片段覆盖，既不缺口也不双算。

**第二步：双路编码。** 视觉路——对片段抽帧，用单位向量表示画面语义；文本路——用 ASR 得到字幕，再映射到同一向量空间做跨模态对齐，检索用余弦相似度。本卡用一张固定概念向量表模拟真实编码器（两者都只要求「同空间可比」这一条性质）。

**第三步：通道可用性先于相似度。** 这是本卡最关键的一条规则：**无字幕片段、以及字幕语言不在已建词表内的片段，都必须判 `NO_TRANSCRIPT`**，而不是「当作空文本、算个 0 分、然后静默丢掉」。实测 4 个片段里有 2 条落进这一类：s1（10–20s，纯画面演示指示灯闪烁，无字幕）与 s3（30–40s，英文字幕，中文词表覆盖不到）。它们的文本向量为 `None`，**绝不生成零向量冒充可检索文本**。

**第四步：融合时通道缺席不惩罚。** 对文本通道可用的片段，分数 = α·余弦(查询, 文本向量) + (1−α)·余弦(查询, 视觉向量)；对 `NO_TRANSCRIPT` 片段只用视觉分。这样 s1 不会因为「没有字幕」而被系统性压到底。实测：查「蓝光」时，仅文本通道 Top1 是 s2（**-0.022**），s1 因为文本向量为 `None` 根本没进候选——这正是只读字幕的漏检；融合后 s1 以 **0.6263** 回到 Top1，通道标记 `visual_only`。查「喇叭罩」（信息在字幕里）两条路都命中 s0（融合 **0.3517**，`dual`）；查「电池」（信息在英文字幕里）融合后由 s3 以 **0.6799** 命中（`visual_only`），文本通道候选里同样没有 s3。

**第五步：边界与越界分开处理。** 边界点 t=10.0s 只属于后一个片段 s1；若用闭区间 `[start, end]` 会**同时**命中 s0 与 s1（实测返回两个片段，前端连播会串场）。而查询落在最后一段结束时刻 t=40.0s 时，半开区间判 `OUT_OF_RANGE`，**不静默顺延到 s3**。对 [0, 40) 每 0.25s 采样，半开区间覆盖数恒为 1——0 处缺口、0 处双算。

关键假设：片段边界已标定且互不重叠；视觉向量与文本向量在同一可比空间（本卡用同一概念向量表模拟）；ASR 语言可识别。任一不成立时结论失效，应回到 `OUT_OF_RANGE` / `NO_TRANSCRIPT`，而不是给一个看着正常的片段。

## ② 母婴出海应用案例

### 场景 A：吸奶器使用教程做售后自助检索

- **业务问题**：某母婴品牌把 40 秒吸奶器装配教程放进知识库，客服希望客户直接问「指示灯蓝光是什么意思」「喇叭罩怎么装」就能跳到对应秒数。第一版只用 ASR 字幕建索引，结果所有「蓝光」类问题都返回安装配件那段（s0）——因为灯语信息只出现在画面里，主播从头到尾没念出来，系统也不报错。
- **数据要求**：视频片段边界（秒级）、每段 ASR 字幕与语言标记、抽帧向量（本卡用合成向量代替真实编码器）、以及一张概念/词表覆盖范围。
- **预期产出（量化）**：片段表 4 段、2 条 `NO_TRANSCRIPT`；「蓝光」→ s1（融合分 **0.6263**，通道 `visual_only`）；「喇叭罩」→ s0（**0.3517**，`dual`）；「电池」→ s3（**0.6799**，英文段靠视觉通道召回）。每条结果都带 `[start,end)` 与命中通道，客服照秒数推送片段，而不是推整条视频。
- **业务价值**：把「客户看不到字幕里的答案、只能人工翻视频」变成按秒定位的自助片段。省下的时间是客服口径，本卡不做金额承诺（见 ⑤ 未验证项）。

### 场景 B：多语言素材库的检索一致性（跨语言片段不许静默消失）

- **业务问题**：同一产品在 US/DE/JP 市场各有一段母语素材，ASR 语言不同。运营用中文关键词检索时，非中文片段若被当空文本丢掉，就会出现「明明有对应画面却搜不到」，而且检索日志里看不到任何异常。另一类风险是剪辑边界：切点恰好落在 10.0s 时，闭区间实现会同时返回前后两段，前端连播两段造成串场。
- **数据要求**：每段的语言标签、支持的词表语言集合、片段边界，以及 `NO_TRANSCRIPT` 的显式记录（谁缺席、为什么缺席）。
- **预期产出（量化）**：s3（英文字幕）判 `NO_TRANSCRIPT` 后仍可被视觉通道召回（**0.6799**）；边界 t=10.0s 唯一归 s1；t=40.0s 判 `OUT_OF_RANGE`；[0,40) 全时段覆盖数恒为 1。
- **业务价值**：把「搜不到」与「没有内容」区分开——`NO_TRANSCRIPT` 是显式的缺口信号，可以驱动补字幕、补多语言词表，而不是让缺口在检索日志里隐身。这一层是纯工程口径，不需要新增模型或采购。

## ③ 代码模板

```python
"""VideoRAG —— 视频知识库检索：双路（视觉帧 + ASR 文本）片段索引与跨模态检索。

业务规则型卡（非论文萃取）：只用合成确定性向量演示工程规则，不加载任何深度模型。
确定性：唯一随机源 np.random.default_rng(42)；不使用 hash(str)。
三条被显式测过的工程规则：
  1) 只按 ASR 文本检索会漏掉「信息只出现在画面里」的片段 —— 必须双路融合召回；
  2) 时间戳落在片段边界时用半开区间 [start, end) —— 两个片段不许同时命中，也不许都漏；
  3) 无字幕 / 跨语言片段判 NO_TRANSCRIPT（不是当空文本静默丢弃，也不因此被融合惩罚）。
"""

import numpy as np

DIM = 32
rng = np.random.default_rng(42)

# 概念空间（合成，替代真实编码器）：每个概念一个固定单位向量
CONCEPTS = ["吸奶器", "配件", "喇叭罩", "阀门", "消毒", "电池", "蓝光"]


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


CONCEPT_VEC = {c: _unit(rng.standard_normal(DIM)) for c in CONCEPTS}

SUPPORTED_LANGS = {"zh"}  # 文本通道只对已建词表的语言负责

SEGMENTS = [
    {"id": "s0", "start": 0.0, "end": 10.0,
     "asr": "这款吸奶器配件包括喇叭罩和阀门，安装时对准卡扣。", "asr_lang": "zh",
     "visual_kw": ["吸奶器", "配件", "喇叭罩"]},
    {"id": "s1", "start": 10.0, "end": 20.0,
     "asr": None, "asr_lang": None,
     "visual_kw": ["蓝光", "吸奶器"]},                       # 纯画面：指示灯闪烁，无字幕
    {"id": "s2", "start": 20.0, "end": 30.0,
     "asr": "每次使用后请拆下阀门彻底消毒，避免奶垢残留。", "asr_lang": "zh",
     "visual_kw": ["阀门", "消毒"]},
    {"id": "s3", "start": 30.0, "end": 40.0,
     "asr": "Battery lasts about three hours per charge.", "asr_lang": "en",
     "visual_kw": ["电池", "吸奶器"]},                       # 跨语言：英文 ASR，中文词表覆盖不到
]


def embed_keywords(words):
    if not words:
        return None
    return _unit(np.mean([CONCEPT_VEC[w] for w in words], axis=0))


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ---- 建索引：双路向量 + 文本通道可用性标记 ----
index = []
for seg in SEGMENTS:
    vis = _unit(embed_keywords(seg["visual_kw"]) + 0.05 * rng.standard_normal(DIM))
    if (not seg["asr"]) or (seg["asr_lang"] not in SUPPORTED_LANGS):
        text_status, text_vec = "NO_TRANSCRIPT", None
    else:
        kws = [c for c in CONCEPTS if c in seg["asr"]]
        text_status, text_vec = "OK", embed_keywords(kws)
    index.append({**seg, "text_status": text_status, "text_vec": text_vec, "vis_vec": vis})

BY_ID = {s["id"]: s for s in index}


def text_channel(q, k=3):
    """仅 ASR 文本通道；NO_TRANSCRIPT 的片段根本不进候选。"""
    scored = [(s["id"], cos(q, s["text_vec"])) for s in index if s["text_vec"] is not None]
    return sorted(scored, key=lambda x: -x[1])[:k]


def fused_channel(q, alpha=0.5, k=3):
    """双路融合；文本通道缺席的片段只用视觉分（不因 NO_TRANSCRIPT 被扣分）。"""
    out = []
    for s in index:
        v = cos(q, s["vis_vec"])
        if s["text_vec"] is None:
            out.append((s["id"], round(v, 4), "visual_only"))
        else:
            out.append((s["id"], round(alpha * cos(q, s["text_vec"]) + (1 - alpha) * v, 4), "dual"))
    return sorted(out, key=lambda x: -x[1])[:k]


def resolve_time_half_open(t):
    """半开区间 [start, end)：边界点只属于后一个片段。"""
    hits = [s["id"] for s in index if s["start"] <= t < s["end"]]
    return hits[0] if len(hits) == 1 else None


def resolve_time_inclusive(t):
    """故意写成的闭区间版本（两端都算）——用来证明它会重复命中。"""
    return [s["id"] for s in index if s["start"] <= t <= s["end"]]


# ---- 1. 文本通道的覆盖缺口 ----
no_tr = sorted(s["id"] for s in index if s["text_status"] == "NO_TRANSCRIPT")
print(f"[覆盖] 片段总数 {len(index)}；NO_TRANSCRIPT {len(no_tr)} 条 -> {no_tr}")
for s in index:
    print(f"   {s['id']} [{s['start']:.0f},{s['end']:.0f}) 文本通道={s['text_status']:<14} "
          f"ASR={(s['asr'][:18] + '…') if s['asr'] else '（无字幕）'}")
assert no_tr == ["s1", "s3"], "无字幕与跨语言片段必须都被标成 NO_TRANSCRIPT"
assert BY_ID["s1"]["text_vec"] is None, "无字幕片段不允许用空向量冒充可检索文本"

# ---- 2. 时间戳边界 ----
b = 10.0
print(f"\n[边界] t={b:.1f}s 落点：半开={resolve_time_half_open(b)} / 闭区间={resolve_time_inclusive(b)}")
print(f"[边界] t=0.0s -> {resolve_time_half_open(0.0)}；t=40.0s（片尾外）-> {resolve_time_half_open(40.0)}")
assert resolve_time_half_open(b) == "s1", "边界点必须唯一归属后一个片段"
assert len(resolve_time_inclusive(b)) == 2, "闭区间版本在边界会同时命中两个片段（这就是要避开的错）"
assert resolve_time_half_open(40.0) is None, "片尾之后必须是 OUT_OF_RANGE，不能顺延到最后一个片段"
cover = [len([s for s in index if s["start"] <= t < s["end"]]) for t in np.arange(0.0, 40.0, 0.25)]
assert all(c == 1 for c in cover), "每个时刻必须恰好被一个半开区间覆盖（0 处缺口、0 处双算）"

# ---- 3. 只按文本检索 vs 双路融合 ----
qA = embed_keywords(["喇叭罩"])          # 信息在字幕里
qB = embed_keywords(["蓝光"])            # 信息只在画面里
qC = embed_keywords(["电池"])            # 信息在跨语言字幕里

for tag, q in [("qA 喇叭罩（字幕有）", qA), ("qB 蓝光（只在画面）", qB), ("qC 电池（英文字幕）", qC)]:
    t = text_channel(q)
    f = fused_channel(q)
    print(f"\n[{tag}]")
    print(f"   仅文本 Top3: {[(i, round(s, 3)) for i, s in t]}")
    print(f"   双路融合 Top3: {f}")
    print(f"   融合 Top1 = {f[0][0]}（通道 {f[0][2]}）")

tB = [i for i, _ in text_channel(qB)]
fB = [x[0] for x in fused_channel(qB)]
assert "s1" not in tB, "只读字幕时 s1 根本进不了候选 —— 这正是漏检"
assert fB[0] == "s1", "双路融合必须把只出现在画面里的 s1 召回为 Top1"
assert fused_channel(qB)[0][2] == "visual_only", "s1 无字幕，融合时只应走视觉通道"
assert text_channel(qA)[0][0] == "s0" and fused_channel(qA)[0][0] == "s0", "字幕里有信息的片段两条路都该命中"
assert "s3" not in [i for i, _ in text_channel(qC)], "跨语言字幕不进中文文本通道候选"
assert fused_channel(qC)[0][0] == "s3", "跨语言片段应靠视觉通道被召回"

print("\n[✓] Skill-VideoRAG-Video-Knowledge-Retrieval 测试通过")
```

## ④ 技能关联

- 前置：[[Skill-Dense-Passage-Retrieval]]（文本通道的稠密检索底子，片段级召回依赖它）
- 可组合：[[Skill-Live-Stream-Highlight-Extraction]]、[[Skill-Multimodal-RAG]]、[[Skill-TikTok-Content-Lifecycle-Analytics]]
- 延伸：[[Skill-BGE-M3-Multilingual-Embedding]]（跨语言字幕与多语言向量，用来补本卡文本通道的语言覆盖，直接决定 NO_TRANSCRIPT 的数量）、[[Skill-Video-ROI-Attribution]]（把片段级检索结果接到经营归因）、[[Skill-Video-Sentiment-Analysis-VOC]]（评论/弹幕文本通道，与视频内字幕互为补充）

## ⑤ 商业价值评估

- **ROI 算式与口径**：
  年化节省 = 视频类工单量/年 × 自助命中率提升 × 单工单处理时长 × 人力成本/小时。
  口径说明：片段数、ASR 语言集合、片段边界取自视频元数据；命中率指「查询返回唯一正确片段」的比例（本卡只演示机制，未承接真实工单分布）。
  代入示例（**示例口径，不是承诺**）：某品牌视频类工单 6,000 件/年；假设自助命中率从「仅字幕」的 0.35 提升到双路融合的 0.62（由本卡 4 段小样本上 s1 被召回类推，属外推）；单工单 6 分钟、人力成本 45 元/小时：
  6,000 × (0.62 − 0.35) × 0.1 h × 45 ≈ **7,290 元/年**。
- **未验证项**：① 真实视频的视觉向量需真实编码器，本卡用合成向量，跨模态对齐强度不可外推；② 4 段小样本上的 0.6263 / 0.6799 不是生产精度；③ 自助命中率、工单量、时长均为示例假设，未取企业数据核验；④ 词表语言覆盖需按目标市场补齐，否则 `NO_TRANSCRIPT` 会偏多、可检索片段被低估；⑤ 片段边界若未标定（或重叠），半开区间规则失效，须先回到切分环节。
- 实施难度：⭐⭐⭐（片段切分 + 双路向量 + 融合与边界规则，可用现成编码器，但片段边界与词表语言覆盖需要人工标定）
- 优先级评分：⭐⭐⭐（视频素材已成规模、且「搜不到等于没有」的隐性缺口会直接伤售后体验与素材复用率时优先）
- 评估依据：依据本卡 ③ 的实跑结果（4 段 / 2 条 NO_TRANSCRIPT / 边界 10.0s 唯一归 s1 / 融合召回 s1 0.6263）与 ① 的工程规则；ROI 数字为示例口径，未经企业数据验证。
