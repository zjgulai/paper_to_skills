---
title: VisRAG 纯视觉文档页面 RAG — 绕过 OCR 不等于绕过二维语义
doc_type: knowledge
module: 08-知识图谱
topic: visrag-vision-document-rag
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: VisRAG 纯视觉文档页面 RAG — 把页面当图，但别把页码当噪声

> **依据**: 公开排版文档检索的常见做法（页面图检索 / 多模态页面嵌入 / 表结构抽取的坐标口径）+ 本卡 ③ 的确定性实测（本卡为业务规则型，不引用具体论文；表格与价格均为测试夹具，不构成真实报价依据）。
> **桥梁**: 08-知识图谱 ↔ CVS-02 知识与Skill供应（能力供给件） | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：原口径把 VisRAG 说成「直接把 PDF 当图像喂给 VLM、绕开 OCR，就能保住表格与排版的原始二维语义、准确率随页面 embedding 提升」。
> 但把 ③ 跑出来看，**绕过 OCR 换来的不是「更准」，而是「另一种丢法」**：
> 纯文本通道对「第 3 行第 2 列的价格」返回 **婴儿床**（线性下标落到隔壁行的品名上），
> 页面图像通道返回 **$189.00**（行列坐标直取），两个通道结论相反；
> 而**只按内容相似度排序**会把诱饵页排到第一（页 1 相似度 **0.8616** > 目标页 **0.8433**），
> 页码邻域约束（hint=3）才选回目标页；扫描质量差时 ④ 必须判 `LOW_QUALITY_PAGE`。
> **③ 实测**: 4 页夹具，内容相似度排序 **0.8616 / 0.8433 / 0.7277 / 0.7176**（页 1 / 3 / 4 / 2）；
> 页码邻域（hint=3）排序 **0.8433 / 0.7277 / 0.7176**（页 3 / 4 / 2）；
> 第 3 行第 2 列：文本通道 **婴儿床** vs 图像通道 **$189.00**；
> 低质页质量分 **0.089 < 0.5** 判 `LOW_QUALITY_PAGE`，朴素通道仍 **ANSWER**。

---

## ① 算法原理

### 页面图检索：绕过 OCR，但不绕过结构

VisRAG 的核心思想是：不做文本抽取，直接把 PDF 的每一页渲染成一张图，
用页面级视觉嵌入做检索（PageRetriever），把召回的页面图交给视觉语言模型（VLM）生成答案。
它想保住的正是 OCR 最容易打碎的东西——**表格的行列对齐、图表、跨栏排版**。

要纠正的是常见说法里那句「绕开 OCR 就更准」。③ 把它翻出来看，结论是**换成另一种丢法**：
文本抽取把二维栅格拍成一维阅读流，丢掉列边界；页面图检索保住行列，但**引入了目录/页码以外的排序依赖**。
两者都不是「无损」的，区别只在于**丢的是哪一类信息**，所以只测「答对率」而不分通道、不分页，是量不出这件事的。

### 三条反直觉事实（③ 逐条断言）

```
事实 1  纯文本通道会丢掉表格的二维语义
        同一格「第 3 行第 2 列」，文本通道按「以为的列数」算线性下标，落到隔壁行的品名上
        → 文本通道 婴儿床 / 图像通道 $189.00，两者必须结论不同（③ 断言 A）

事实 2  页码/顺序是元数据，不能只按内容相似度排序
        两页内容高度相似时，内容相似度会把诱饵页排到第一（0.8616 > 0.8433），
        必须叠加页码邻域约束（hint±1）才选回含正确答案的目标页（③ 断言 B）

事实 3  扫描质量差时必须判 LOW_QUALITY_PAGE，而不是硬答
        低质页质量分 0.089 < 0.5，朴素通道仍给 ANSWER —— 换通道不能解决「页本身不可读」
```

### 实测出来的三个数

1. **两个通道必须结论相反**。同一张价格表、同一个问题「第 3 行第 2 列的价格」，
   文本通道输出 **婴儿床**、图像通道输出 **$189.00**。③ 断言的就是「两者必须不同」——
   若把文本通道也改成行列直取，这条断言会立刻失败。这不是谁更先进，而是**两类信息丢失的形态不同**。
2. **内容相似度会挑错页**。诱饵页（页 1）因为多了一行重复表头，内容反而更「像价格表」，
   相似度 **0.8616** 高于目标页（页 3）的 **0.8433**（其余两页为 **0.7277 / 0.7176**）。仅按相似度排序会把答案取到诱饵页上
   （该页同格是 **婴儿推车**）。必须叠加**页码邻域**约束——页码是元数据，不是可忽略的噪声。
3. **低质页是独立状态**。第 4 页质量分 **0.089**（油墨比 0.889 − 模糊度 0.80），
   低于下限 0.5，④ 判 `LOW_QUALITY_PAGE`；而朴素文本通道在同样一页上照样给 `ANSWER`。
   质量门的作用是把「页不可读」变成一条显式的转人工待办，而不是让它静默混进答案。

**相似度口径要写清**：③ 的页面嵌入是**字符码点频次向量**（128 维、L2 归一化、余弦），
不是真实 VLM 的页面 embedding；它在这里只用来演示「相似度排序会被高度相似的页骗到」这一个结构问题，
不能拿来宣称任何真实检索精度。

---

## ② 母婴出海应用案例

### 场景 A：跨境供应商 PDF 里的报价单取数

- **业务问题**：婴儿推车/吸奶器等供应商给的报价 PDF 多为**多栏表格 + 跨页续表**。
  纯 OCR / 文本抽取会把「品名 / 价格 / 库存 / 起订量」的列打散，客服或选品 Agent 按文本流取
  「第 3 行第 2 列」时拿到的是**隔壁行的品名**，直接报错价——而且错得毫无异常，读起来就是一行正常字段。
- **数据要求**：页面级栅格坐标（行列）必须保留；报价单要有页级来源与版本；
  表格页需要「页 → 表 → 单元格」三级可定位；低质扫描件要能识别并转人工。
- **预期产出（量化）**：同一问题文本通道答 **婴儿床**、图像通道答 **$189.00**（结论相反）；
  低质扫描页判 `LOW_QUALITY_PAGE` 而不是照答；每个非 ANSWER 分支都带下一步（转人工 / 回问）。
- **业务价值**：把「取错格」这一类静默错答在离线评测里挡住；单笔错报价的返工与信誉损失
  按 ¥120 量级分摊（算式见 ⑤），错答率每降一个百分点都直接对应钱。

### 场景 B：把「页选错」与「页不可读」拆成两种显式状态

- **业务问题**：同一份 PDF 里常有内容相近的页（如两份不同市场的报价表、续表与首页）。
  只按内容相似度检索会把答案取到**错误但很像**的那一页上；而扫描质量差的页会让任何通道都答不准。
  两个方向指向同一个后果：**用户拿到一个来自错误位置的、看似正常的结论**。
- **数据要求**：检索层要能区分「页选错（内容相似）」与「页不可读（质量不足）」；
  页码/顺序作为元数据参与排序；质量门阈值与复核责任方要显式登记。
- **预期产出（量化）**：内容相似度排序取中诱饵页（页 1，相似度 **0.8616**），
  页码邻域（hint=3）取中目标页（页 3，**0.8433**）；第 4 页判 `LOW_QUALITY_PAGE`。
- **业务价值**：把「检索定位错」与「源文件质量差」变成可统计、可派单的两种状态，
  而不是「答得挺像」与「答不上来」这种只能靠人猜的现象。

---

## ③ 代码模板

```python
"""VisRAG 纯视觉文档页面 RAG（母婴跨境）——页面图检索的三条反直觉事实。

1) 纯文本通道会丢掉表格/排版的二维语义：同一格「第 3 行第 2 列」，
   文本抽取的线性序号与页面图像的行列坐标给出不同答案。
2) 页码/顺序是元数据：两页内容高度相似时，只按内容相似度排序会取到诱饵页，
   必须靠页码邻域约束才能选中含正确答案的那一页。
3) 扫描质量差时必须判 LOW_QUALITY_PAGE，而不是拿低质页硬答。
"""

import numpy as np

# ---------- 合成页面：每个页面是一张「二维格子的栅格图」 ----------
# 单元格为空串表示该格在图上没有可读内容（被合并/留白/糊掉）
PAGES = {
    1: {"page_number": 1, "blur": 0.05, "grid": [        # 诱饵页：长得最像价格表
        ["SKU-价格表", "", ""],
        ["品名", "价格", "库存"],
        ["品名", "价格", "库存"],                        # 重复表头 → 内容更像「价格表」
        ["婴儿推车", "$199.00", "42"],
        ["婴儿床", "$339.00", "7"],
    ]},
    2: {"page_number": 2, "blur": 0.05, "grid": [
        ["物流时效说明", "", ""],
        ["目的国", "时效", "备注"],
        ["US", "7-12 天", "空运"],
        ["DE", "10-16 天", "清关 3 天"],
    ]},
    3: {"page_number": 3, "blur": 0.05, "grid": [        # 目标页：第 3 行第 2 列 = $189.00
        ["SKU-价格表", "", ""],
        ["品名", "价格", "库存"],
        ["婴儿推车", "$189.00", "42"],
        ["婴儿床", "$329.00", "7"],
    ]},
    4: {"page_number": 4, "blur": 0.80, "grid": [        # 低质扫描页：糊掉一格
        ["品名", "价格", "库存"],
        ["婴儿推车", "$189.00", "42"],
        ["", "$329.00", "7"],
    ]},
}

QUALITY_FLOOR = 0.5          # 页面可用性下限（质量分低于它必须判 LOW_QUALITY_PAGE）
QUERY = "SKU 价格表 品名 库存 婴儿推车 婴儿床"
QUERY_ROW, QUERY_COL = 3, 2  # 问题：第 3 行第 2 列的价格是多少


# ---------- 确定性向量：按字符码点统计，绝不用内建哈希 ----------
def embed(text):
    vec = np.zeros(128, dtype=float)
    for ch in text:
        vec[ord(ch) % 128] += 1.0
    n = float(np.linalg.norm(vec))
    return vec / n if n else vec


def cosine(a, b):
    return float(np.dot(a, b))


# ---------- 通道 A：纯文本抽取（丢掉二维结构） ----------
def text_channel_answer(page, row, col):
    """把栅格按阅读顺序拍平，丢掉空单元格与列边界，再按线性序号取格。"""
    flat = [cell for r in page["grid"] for cell in r if cell != ""]
    max_cols = max(len([c for c in r if c != ""]) for r in page["grid"])
    idx = (row - 1) * max_cols + (col - 1)          # 用「以为的列数」算线性下标
    return flat[idx]


# ---------- 通道 B：页面图像（保留行列坐标） ----------
def page_quality(page):
    total = sum(len(r) for r in page["grid"])
    ink = sum(1 for r in page["grid"] for c in r if c != "")
    ink_ratio = round(ink / total, 3)
    return round(ink_ratio - page["blur"], 3)


def vision_channel(page, row, col):
    """页面图像通道：先过质量门，再按行列坐标直取该格（保留二维语义）。"""
    q = page_quality(page)
    if q < QUALITY_FLOOR:
        return {"verdict": "LOW_QUALITY_PAGE", "quality": q,
                "must_do": ["转人工/重新扫描该页", "不得用低质页硬答"]}
    cell = page["grid"][row - 1][col - 1]
    if cell == "":
        return {"verdict": "NO_EVIDENCE", "quality": q, "must_do": ["该格不可读，回问或转人工"]}
    return {"verdict": "ANSWER", "quality": q, "answer": cell}


# ---------- 通道 C：朴素文本 RAG（从不拒答，也不看质量） ----------
def naive_channel(page, row, col):
    try:
        cell = page["grid"][row - 1][col - 1] or "（按上下文推断）$329.00"
    except IndexError:
        cell = "（按上下文推断）$329.00"
    return {"verdict": "ANSWER", "quality": page_quality(page), "answer": cell}


# ---------- 页面路由：内容相似度 vs 页码邻域 ----------
INDEX = {pid: embed(" ".join(c for r in p["grid"] for c in r)) for pid, p in sorted(PAGES.items())}
Q_VEC = embed(QUERY)


def content_only_rank():
    """只按内容相似度排序；并列时取页码小的 → 会被诱饵页骗到。"""
    scored = [(pid, round(cosine(Q_VEC, INDEX[pid]), 4)) for pid in sorted(PAGES)]
    return sorted(scored, key=lambda t: (-t[1], t[0]))


def neighborhood_rank(hint, radius=1):
    """页码邻域约束：只在目标页 ±radius 的页范围内排序（页码是元数据，不只是内容）。"""
    cand = [(pid, round(cosine(Q_VEC, INDEX[pid]), 4))
            for pid in sorted(PAGES) if abs(PAGES[pid]["page_number"] - hint) <= radius]
    return sorted(cand, key=lambda t: (-t[1], t[0]))


def run_demo():
    # 断言 A：文本通道与图像通道对「第 3 行第 2 列」给出不同答案，且图像通道才对
    p3 = PAGES[3]
    txt = text_channel_answer(p3, QUERY_ROW, QUERY_COL)
    vis = vision_channel(p3, QUERY_ROW, QUERY_COL)
    assert txt != vis["answer"], "两通道必须给出不同答案，否则二维语义没被丢掉"
    assert vis["answer"] == "$189.00", vis
    assert txt == "婴儿床", txt          # 文本线性下标落到了隔壁行的品名上

    # 断言 B：只按内容相似度排序会取中诱饵页（第 1 页），页码邻域才取中目标页（第 3 页）
    c_rank, n_rank = content_only_rank(), neighborhood_rank(QUERY_ROW)
    assert c_rank[0][0] == 1, c_rank
    assert n_rank[0][0] == 3, n_rank
    assert content_only_rank()[0][0] != n_rank[0][0], "两种口径必须选出不同页"
    decoy_answer = text_channel_answer(PAGES[1], QUERY_ROW, QUERY_COL)
    assert decoy_answer == "婴儿推车" and decoy_answer != "$189.00", decoy_answer

    # 断言 C：低质页必须判 LOW_QUALITY_PAGE，朴素通道却仍硬答
    q4 = page_quality(PAGES[4])
    low = vision_channel(PAGES[4], QUERY_ROW, QUERY_COL)
    naive4 = naive_channel(PAGES[4], QUERY_ROW, QUERY_COL)
    assert q4 < QUALITY_FLOOR, q4
    assert low["verdict"] == "LOW_QUALITY_PAGE", low
    assert naive4["verdict"] == "ANSWER", naive4
    assert vision_channel(PAGES[3], QUERY_ROW, QUERY_COL)["verdict"] == "ANSWER"

    # 断言 D：确定性 + 排序输出
    assert content_only_rank() == content_only_rank(), "同一输入两次调用必须一致"
    assert [pid for pid, _ in c_rank] == [1, 3, 4, 2], c_rank
    assert all(isinstance(s, float) for _, s in c_rank)

    print("[信息] 内容相似度排序：" + " > ".join(f"页{pid}({s})" for pid, s in c_rank))
    print("[信息] 页码邻域(hint=3)排序：" + " > ".join(f"页{pid}({s})" for pid, s in n_rank))
    print(f"[信息] 第 {QUERY_ROW} 行第 {QUERY_COL} 列：文本通道={txt} / 图像通道={vis['answer']}")
    print(f"[信息] 第 4 页质量分={q4} < {QUALITY_FLOOR} → {low['verdict']}；朴素通道={naive4['verdict']}")
    print("[✓] Skill-VisRAG-Vision-Document-RAG 测试通过")


if __name__ == "__main__":
    run_demo()
```

**落地要点**（三条，与常见做法相反）：
1. **页面图不是文本的替代，而是互补**。文本通道丢列边界，页面图通道丢页码顺序——
   上线时两条通道都要留，并**按问题类型路由**（数值/表格类走页面图，语义/整段类走文本）。
2. **页码必须进排序**。只做页面级内容相似度会在「两份很像的表」之间翻车（③ 实测 0.8616 骗过 0.8433）；
   页码邻域是最低成本的约束，成本远低于换更强的嵌入模型。
3. **质量门要排在生成之前**。`LOW_QUALITY_PAGE` 必须是一个显式状态并带转人工动作；
   让 VLM 直接读一张糊掉的扫描页，得到的是一句流畅的错误。

---

## ④ 技能关联

- **可组合**：[[Skill-GNN-Ecommerce-Recommendation]]（页面级视觉嵌入可用图网络做同页/跨页聚合，把「页 → 表」关系建模进去）
- **可组合**：[[Skill-LayoutLM-Document-Structure-Parsing]]（本卡的对照面：那张卡走文本+版式 token 的路线，正好补上本卡丢掉的列边界）
- **可组合**：[[Skill-Multimodal-Product-Understanding]]（页面图与商品图同属视觉通道，商品属性与页面字段可共用一套嵌入）
- **前置**：[[Skill-Multimodal-RAG]]（通用多模态 RAG 的底座；本卡补的是它缺的「页码元数据排序」与「页面质量门」）
- **可组合**：[[Skill-Multimodal-Table-Understanding]]（表格理解与页面图检索互补：一个管表内语义，一个管表在文档哪一页）
- **可组合**：[[Skill-Document-Intelligence-Parsing]]（文档解析流水线可提供页码与版面坐标，正是本卡页码邻域约束的上游元数据）
- **可组合**：[[Skill-LMM-Searcher-Multimodal-Context]]（多模态上下文搜索的同类路线，可复用其召回-重排口径）
- **延伸**：[[Skill-KG-RAG-Structured-Knowledge-Reasoning]]（把页面级证据接进知识图谱后，页码邻域可升级为「页 → 表 → 单元格」三级可定位）

---

## ⑤ 商业价值评估

- **ROI 预估**（算式与口径全列，四个系数均为假设）：
  - 口径：月文档类咨询 2,000 条 × 需按页面位置/表格取数 **30%** = **600 条/月**；
  - 纯文本抽取对表格类问题错误率按 **40%** 估 → 约 **240 条/月** 错答；
  - 单条错答期望成本取 **¥120**（客服返工 + 报价更正 + 差评/账号风险的分摊单价）；
  - 月期望损失 ≈ 240 × 120 = **¥2.88 万** → 年化 ≈ **¥34.6 万**；
  - 页面图检索 + 质量门后：错答压到接近 0，低质页转人工；
    代价 240 × 8 分钟 × ¥60/小时 ≈ **¥1.92 万/年**；
  - **净年化 ≈ ¥32.6 万；保守区间取 ¥12~32 万**（系数取下限时落在区间低端）。
- **口径说明**：ROI 只量「按页面位置取数这一项错答的减少」，不含品牌信任与供应商关系（不可估但不为零）；
  也不把「减少整份文档人工翻阅时间」算进来——那属检索效率收益，与取数正确性是两件事，混算会虚高。
- **未验证项**：
  - **30% / 40% / ¥120 / 2,000 四个系数均为假设**，未用真实工单与报价更正数据回测；
  - ③ 的页面嵌入是**字符码点向量**而非真实 VLM 页面 embedding，
    **本卡不测、也不主张任何真实检索精度**；上线前须用真实渲染页重测相似度分布；
  - **表格错误率 40% 未在本卡度量**：它是假设，不是测出来的（文本通道在本卡只演示了「取错格」的机制）；
  - **质量门阈值 0.5 与模糊度口径未定标**：真实扫描件的「油墨比 − 模糊度」如何取、谁来定标未解决；
  - **页码邻域半径 radius=1 是拍的**：真实文档的续表可能跨多页，半径由谁按文档类型配置未定；
  - ③ 夹具仅 **4 页**，任何率类结论都不足以支撑（与同族卡「n 太小不宣称率」的口径一致）。
- **实施难度**：⭐⭐⭐☆☆（三件事都简单：页码进排序、质量门、双通道路由；
  难在**页码元数据由谁维护、扫描质量阈值由谁定标**，这是治理问题不是代码问题）
- **优先级**：⭐⭐⭐⭐☆（跨境报价单/合规文件多为多栏表格与扫描件，取错格的静默错答是高频且高代价的一类）
- **评估依据**：③ 的确定性实测（内容相似度排序 0.8616/0.8433/0.7277/0.7176；
  第 3 行第 2 列文本通道 **婴儿床** vs 图像通道 **$189.00**；
  低质页质量分 **0.089 < 0.5** 判 `LOW_QUALITY_PAGE` 而朴素通道仍 `ANSWER`）
  + 公开排版文档检索的常见页面嵌入与表结构坐标口径
  + 与同族卡（[[Skill-Multimodal-RAG]]、[[Skill-LayoutLM-Document-Structure-Parsing]]）一致的
  「分通道分账、非 ANSWER 必须带下一步」口径。
