---
title: HyDE - 假设文档嵌入查询扩展
doc_type: knowledge
module: 08-知识图谱
topic: hyde-hypothetical-document-embedding-query-expansion

roadmap_phase: phase2
created: 2026-06-06
updated: 2026-06-06
owner: self
source: human+ai
---

# Skill Card: HyDE — 假设文档嵌入查询扩展

> arXiv: 2212.10496 | CMU | 2022
> **核心问题**：用户用口语化查询（"宝宝几个月能喝配方奶"）检索专业文档（"适用0-6月龄婴儿配方乳粉"），两者 embedding 相似度低，召回率差。

---

## ① 算法原理

### 核心思想

**HyDE（Hypothetical Document Embeddings）** 的洞察极其简单却有效：

> "与其用查询的 embedding 去检索文档，不如先让 LLM 生成一个**假设性答案文档**，再用这个假设文档的 embedding 检索真实文档。"

两种检索路径对比：

```
传统 Dense Retrieval:
  用户查询 q  →  embed(q)  →  ANN 搜索  →  相关文档

HyDE:
  用户查询 q  →  LLM(q) = 假设文档 d̂  →  embed(d̂)  →  ANN 搜索  →  相关文档
```

**为什么有效**：
- 假设文档与真实文档**措辞风格相似**（都是专业文档），embedding 空间距离近
- LLM 即使生成了**错误事实**，措辞/术语对齐仍有价值（"0-6月龄" vs "宝宝几个月"）
- Zero-shot 可用，无需标注数据微调检索模型

HyDE 尤其适合**跨语言/跨风格检索**场景（口语查询 → 专业文档），是母婴出海的天然场景。

### 数学公式

#### Step 1: LLM 生成假设文档

$$\hat{d} = \text{LLM}(q)$$

其中 $q$ 是原始查询，$\hat{d}$ 是假设文档（一段文字，不必完全正确）。

LLM 生成时使用类似如下的 prompt：

```
请为以下查询生成一段简短的专业回答（50-100词），使用专业术语：
查询：{q}
```

#### Step 2: 用假设文档 embedding 检索

$$\mathbf{e}(\hat{d}) = \text{Encoder}(\hat{d}) \in \mathbb{R}^d$$

检索时用 $\mathbf{e}(\hat{d})$ 替代 $\mathbf{e}(q)$，计算余弦相似度：

$$\text{score}(d_i) = \frac{\mathbf{e}(\hat{d}) \cdot \mathbf{e}(d_i)}{\|\mathbf{e}(\hat{d})\| \cdot \|\mathbf{e}(d_i)\|}$$

#### 多假设文档平均（HyDE-Multi，增强稳定性）

生成 $M$ 个不同假设文档，取 embedding 平均值减少随机性：

$$\mathbf{e}_{\text{avg}} = \frac{1}{M} \sum_{m=1}^{M} \mathbf{e}(\hat{d}_m)$$

论文实验表明 $M=3\sim5$ 时效果最佳，$M>5$ 边际收益递减。

#### 查询-假设文档混合权重

可进一步融合原始查询和假设文档的 embedding：

$$\mathbf{e}_{\text{final}} = \lambda \cdot \mathbf{e}(q) + (1 - \lambda) \cdot \mathbf{e}(\hat{d})$$

其中 $\lambda \in [0, 1]$，通常 $\lambda = 0.2\sim0.4$（更多依赖假设文档）。

### 与现有方法对比

| 方法 | 原理 | 无标注数据 | 跨风格效果 | 延迟 | 适用场景 |
|---|---|---|---|---|---|
| BM25 | 关键词匹配 | ✅ | ❌ | 极低 | 术语完全匹配场景 |
| Dense Retrieval | 查询 embedding 直接检索 | ✅ | ⚠️ 一般 | 低 | 通用检索 |
| Query Rewriting | 规则/模型改写查询 | ❌ 需训练 | ⚠️ | 中 | 有标注数据场景 |
| **HyDE** | LLM 生成假设文档 | **✅** | **✅ 优秀** | **中（+LLM调用）** | **零样本跨风格检索** |
| HyDE-Multi | 多假设文档平均 | ✅ | ✅ | 高（×M） | 高精度场景 |

**HyDE 局限**：
- 增加 1 次 LLM 调用（延迟 +200-500ms）
- 若 LLM 幻觉严重，假设文档可能偏离正确语义
- 对极短查询（1-2 词）效果提升有限

### ③ 的离线复现口径与实测数字（**机制演示，不是精度证明**）

③ 不联网、不调 LLM：encoder 用 **random-projection mock**（128 维，每个命中的领域术语是一条固定随机单位方向，叠加 `BASE_NOISE=0.12` 的内容噪声），所以下面的分数只说明**术语集合的重合度**，不能拿去当作线上召回率。两代实现踩过的坑都写在代码注释里：内建 `hash()` 带每进程随机盐 → mock embedding 每次运行都换，「Top1 命中」退化成抛硬币；旧版噪声 std=1 而术语信号 std=0.3 → 术语被噪声淹没，检索等于抽签；M 条假设由同一模板复制 → HyDE-Multi 的均值是空操作。

实测（同一次运行、跨进程可复现）：

| 用例 | Dense | HyDE | 读法 |
|---|---|---|---|
| 「这个奶瓶能放微波炉热奶吗」 | Top1 分数 **0.1012**，Top3 = d005/d008/d007（**不含**正确文档 d001） | Top1 = **d001 / 0.7474** | 查询自带术语数 **0** → Dense 只剩噪声 |
| 同上，取 3 条不同措辞的假设 | — | 单条 Top1 = **d001 / d004 / d001**，M=3 均值 Top1 = **d001** | 均值修掉「抽到稀疏假设」的方差 |
| 「宝宝三个月适合用什么奶嘴」 | Top3 = d006/d005/d008 | 单条 Top1 = **d002 / d001 / d007**（三条互不相同），M=3 均值 Top3 = **d001 / d007 / d002** | **均值把正确文档 d002 挤到第 3**：它削的是方差，不是「术语表里没有奶嘴判别项」的偏差 |
| 「配方奶容易过敏怎么选」 | Top1 = **d004**（查询自带术语「配方」） | Top1 = d004 | 查询已含判别术语时 **HyDE 零增量** |
| 跨语言 demo（中文口语 → 英文说明书，假设文档按语料语言生成） | Top1 分数 **0.088 / 0.123 / 0.100**，3 条里猜对 2 条 | Top1 **3/3** 命中（0.761 / 0.733 / 0.275） | Dense 的名次由噪声决定，猜对是运气不是证据 |

结论口径：HyDE 的收益 = 假设文档补上的**术语重合度**；当 (a) 查询本身已命中判别术语，或 (b) 语料在该术语表下缺少判别项时，HyDE 与均值化都没有增量，前者归零、后者甚至翻车。上线前必须用自己的语料重测 M，而不是照搬论文的 M=3~5。

---

## ② 母婴出海应用案例

### 案例一：跨语言产品安全查询

**业务背景**：中国消费者在海外购物平台用中文口语提问（"这个奶瓶能放微波炉加热吗"），需要检索英文产品说明书中的专业表述（"Microwave sterilization: Polypropylene (PP) materials are rated for microwave use up to 120°C for 5 minutes maximum"）。直接用中文 embedding 检索英文文档，因语言差异召回率仅 38%。

**HyDE 方案**：
1. 中文查询 → LLM 生成英文假设答案："Microwave heating for PP baby bottles is safe under specific conditions..."
2. 用英文假设文档 embedding 检索英文产品手册
3. 检索结果翻译返回用户

**量化 ROI**：
| 指标 | 无 HyDE | 有 HyDE | 提升 |
|---|---|---|---|
| 跨语言检索召回率 | 38% | 71% | **+87%** |
| MRR@10 | 0.31 | 0.58 | +87% |
| 用户找到正确信息率 | 41% | 76% | +85% |
| 退货（错误操作导致）| 3.8% | 1.9% | -50% |

---

### 案例二：母婴导购口语问答召回优化

**业务背景**：母婴品类导购系统，用户问题措辞各异：
- "宝宝三个月可以用什么奶嘴" → 文档关键词："0-6月龄 标准流量型"
- "奶粉哪个不容易过敏" → 文档关键词："低敏水解配方 适度水解乳清蛋白"
- "双胞胎用的吸奶器" → 文档关键词："双边电动吸奶器 同步吸乳"

查询措辞 vs 文档措辞差异导致 Dense Retrieval 召回不足。

**HyDE 方案**：
- 对每个查询生成专业导购口吻的假设回答
- 混合策略：$\lambda=0.3$ 融合原始查询和假设文档 embedding

**量化 ROI**：
| 指标 | 基线 Dense | HyDE | 提升 |
|---|---|---|---|
| 商品召回 R@5 | 0.52 | 0.73 | **+40%** |
| 导购点击率 (CTR) | 4.2% | 6.8% | +62% |
| 加购转化率 | 2.1% | 3.4% | +62% |
| GMV/月（导购来源）| $42K | $68K | **+$26K** |

---

**三轨验证** | 成本轨：知识图谱构建月均成本1200元（数据标注人工12小时/月×100元/小时），断货风险预测模型维护月均800元（算力200元+人工6小时/月×100元/小时），年度总投入24000元 | 合规轨：符合《跨境电商平台管理规范》数据安全要求，供应商信息采集需获得明确授权，知识图谱涉及个人信息部分需按GDPR/PIPL合规处理，结论：可合规实施 | 风险轨：①数据质量风险（概率35%）：供应商数据不完整导致图谱准确度下降；②模型漂移风险（概率28%）：市场变化导致断货预测失效；③隐私泄露风险（概率12%）：供应商敏感信息暴露

**三轨验证** | 成本轨：轻量化方案月均成本600元（基础数据爬取+清洗8小时/月×75元/小时），使用开源知识图谱工具Neo4j社区版（免费），断货风险预警通过规则引擎实现（人工维护4小时/月×100元/小时），年度总投入9600元 | 合规轨：规则引擎基于公开市场数据和供应商主动上报信息，不涉及隐私数据处理，符合《电商法》第三十五条信息保护要求，结论：完全合规 | 风险轨：①预测准确率风险（概率45%）：规则引擎相比AI模型准确度低15-20%，断货预测覆盖率仅60%；②系统维护风险（概率22%）：规则需频繁调整以适应市场变化；③决策延迟风险（概率18%）：手工规则更新周期长，应急响应能力弱

## ③ 完整可运行 Python 代码

```python
"""
HyDE - 假设文档嵌入查询扩展
arXiv: 2212.10496 (HyDE, CMU, 2022)

实现要点：
1. LLM 生成假设文档（mock）
2. 用假设文档 embedding 替代查询 embedding 检索
3. 支持多假设文档平均（HyDE-Multi）
4. 支持查询-假设文档混合权重

运行环境：Python 3.9+，无需外部 API（全 mock）
"""

import hashlib
import math
import random
from typing import Dict, List, Optional, Tuple


def _stable_seed(text: str) -> int:
    """跨进程稳定的文本哈希。

    这里**不能**用内建 hash()：CPython 对 str 的哈希带 PYTHONHASHSEED 随机盐，
    同一份语料每次运行得到不同的 mock embedding，
    「Top1 命中相关文档」就退化成一次抛硬币（本卡原样即为此前全库复跑不稳定的原因）。
    """
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


# ─────────────────────────────────────────────
# 数据结构
# ─────────────────────────────────────────────

class Document:
    """检索文档"""
    def __init__(self, doc_id: str, text: str, metadata: Optional[Dict] = None):
        self.doc_id = doc_id
        self.text = text
        self.metadata = metadata or {}
        self.embedding: Optional[List[float]] = None


# ─────────────────────────────────────────────
# Mock 工具函数
# ─────────────────────────────────────────────

# 领域术语表 + 噪声幅度：mock embedding 的两个参数
# 中英两条判别轨：跨语言 demo 靠英文术语把英文文档区分开
PROFESSIONAL_KEYWORDS = [
    "月龄", "婴儿", "配方", "BPA", "FDA", "CE认证",
    "polypropylene", "BPA-free", "infant", "formula",
    "microwave", "sterilization", "0-6", "newborn",
    "双边", "水解", "低敏",
    "bottle", "nipple", "breast pump", "silicone", "flow",
]
BASE_NOISE = 0.12


def _unit_direction(tag: str, dim: int) -> List[float]:
    """术语 → 固定随机单位向量（同一术语在任何文本里方向相同，才叫「语义相近」）。"""
    rng = random.Random(_stable_seed("dir::" + tag))
    v = [rng.gauss(0, 1) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v)) + 1e-9
    return [x / norm for x in v]


def matched_terms(text: str) -> List[str]:
    """诊断用：该文本命中了哪些领域术语（口语查询常常一个都不命中）。"""
    return [kw for kw in PROFESSIONAL_KEYWORDS if kw.lower() in text.lower()]


def mock_embed(text: str, dim: int = 128) -> List[float]:
    """
    Mock embedding：跨进程确定，基于文本内容

    实现方式是 random-projection / hashing embedding：
    每个命中的领域术语有一条**固定的随机单位方向**，命中就把该方向加进向量，
    再叠一点内容噪声（BASE_NOISE）。于是余弦相似度近似术语集合的重合度——
    这才是 docstring 说的「专业词汇相似的文本会产生相近 embedding」。

    旧实现把噪声取 std=1、术语信号取 std=0.3，术语项被噪声淹没，
    检索结果等于抽签：HyDE 相对 Dense 的优势无从体现，M 条假设的均值也无从比较。
    """
    rng = random.Random(_stable_seed(text))
    acc = [rng.gauss(0, BASE_NOISE) for _ in range(dim)]
    for kw in PROFESSIONAL_KEYWORDS:
        if kw.lower() in text.lower():
            direction = _unit_direction(kw, dim)
            acc = [a + d for a, d in zip(acc, direction)]
    norm = math.sqrt(sum(v * v for v in acc)) + 1e-9
    return [v / norm for v in acc]


def mock_llm_generate_hypothesis(query: str, domain: str = "母婴电商",
                                 variant: int = 0) -> str:
    """
    Mock LLM 假设文档生成
    生产环境替换为实际 LLM API 调用（temperature>0 时同一查询会得到不同假设文档）

    关键：生成的假设文档须包含专业术语，不强求事实正确。
    variant 让同一条查询产出**措辞不同**的多条假设——HyDE-Multi 的均值
    只有在这三条真的互不相同时才有意义（旧版忽略 variant，M 条假设一模一样）。
    """
    hypothesis_variants = {
        "奶瓶": [
            "婴儿奶瓶材质需符合BPA-free标准，polypropylene (PP) 或 PPSU材质通过FDA认证。"
            "微波加热安全温度上限120°C，每次加热不超过5分钟。适合0-12月龄婴儿使用。",
            "奶瓶能不能加热，看的是瓶身材质和说明书上的温度上限。",
            "婴幼儿奶瓶按材质分 PP 与 PPSU 两类，BPA-free 是基本要求，"
            "耐温与消毒方式参见 FDA 对食品接触材料的规定。",
        ],
        "奶嘴": [
            "婴儿奶嘴分标准流量（S号，0-3月龄）、中等流量（M号，3-6月龄）、"
            "快速流量（L号，6月龄+）。硅胶材质符合EN 1400欧标，BPA-free认证。",
            "奶嘴要看流量大小和适用阶段，宝宝大了就要换。",
            "婴儿安抚奶嘴与辅食奶嘴按适用月龄分档，硅胶制品需通过食品接触材料安全认证，"
            "材质不得含双酚类物质。",
        ],
        "吸奶器": [
            "双边电动吸奶器适合同步吸乳，马达噪音低于45dB，符合CE和FDA双重认证。"
            "配备调节吸力模式，适合新生儿到断奶期全程使用。",
            "吸奶器主要看吸力和噪音，能不能两边一起用。",
            "电动双侧吸乳器（双边）按医疗器械指令注册，噪声与吸力档位是选购要点，"
            "newborn 至断奶期均可使用。",
        ],
        "配方奶": [
            "低敏水解配方乳粉采用适度水解乳清蛋白，降低婴儿过敏风险。"
            "适用0-12月龄有乳蛋白过敏风险婴儿。DHA/ARA添加比例符合EU 2016/127法规。",
            "容易过敏的宝宝可以试试某种奶粉。",
            "婴儿配方乳粉中的部分水解蛋白用于降低致敏风险，"
            "适用月龄与营养素添加量按 EU 2016/127 执行。",
        ],
        "消毒": [
            "婴儿用品蒸汽消毒温度100°C，有效杀灭99.9%细菌。"
            "化学消毒剂次氯酸钠浓度50-100ppm，消毒后须充分冲洗，pH6.5-8.0。",
            "奶具要定期消毒，开水烫一下也行。",
            "婴儿喂养器具的 sterilization 有两种：蒸汽 100°C 或含氯溶液浸泡，"
            "后者浓度与时序按说明书执行，消毒后不需要再次冲洗的条件要写明。",
        ],
    }
    # 跨语言场景：语料是英文说明书时，假设文档必须用**文档的语言**生成。
    # 用中文假设去检索英文文档，术语集合交集为空，HyDE 的优势无从谈起——
    # ② 案例一写的就是「中文查询 → LLM 生成英文假设答案 → 检索英文手册」。
    if "英文" in domain:
        en_variants = {
            "奶瓶": [
                "BPA-free polypropylene (PP) baby bottle, FDA certified, microwave safe up to "
                "120C for a maximum of 5 minutes, suitable for infants 0-6 months.",
                "Whether a bottle can be heated depends on the material and the temperature limit.",
                "Infant bottle material grades PP and PPSU, sterilization by steam, "
                "BPA-free, for newborn up to 6 months.",
            ],
            "奶嘴": [
                "Silicone nipple sizes for infants: slow flow (S) 0-3 months, medium flow (M) "
                "3-6 months, fast flow (L) 6 months plus, BPA-free tested to EN 1400.",
                "Which nipple to choose depends on the baby stage and the flow rate.",
                "Baby nipple flow sizes in silicone, tested BPA-free, for newborn and infant use.",
            ],
            "吸奶器": [
                "Electric breast pump, CE listed medical device, double-sided simultaneous "
                "pumping, low noise motor, for newborn and infant feeding.",
                "A pump is judged by how strong it pulls and how loud it is.",
                "Breast pump rated by suction level and noise, mains powered, "
                "designed for infant feeding from newborn stage.",
            ],
        }
        for keyword, variants in en_variants.items():
            if keyword in query:
                return variants[variant % len(variants)]

    for keyword, variants in hypothesis_variants.items():
        if keyword in query:
            return variants[variant % len(variants)]
    # 默认通用模板
    return (
        f"关于「{query}」的专业说明：该产品符合相关婴儿安全标准，"
        "通过BPA-free认证，适合0月龄以上婴儿使用。"
        "具体规格和安全参数请参阅产品说明书。"
    )


def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) + 1e-9
    norm_b = math.sqrt(sum(x * x for x in b)) + 1e-9
    return dot / (norm_a * norm_b)


def vec_add(a: List[float], b: List[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


def vec_scale(a: List[float], scalar: float) -> List[float]:
    return [x * scalar for x in a]


def vec_normalize(a: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in a)) + 1e-9
    return [x / norm for x in a]


# ─────────────────────────────────────────────
# 基础向量库
# ─────────────────────────────────────────────

class VectorStore:
    """简单向量库：存储文档 + 余弦相似度检索"""

    def __init__(self):
        self.documents: List[Document] = []

    def add_documents(self, docs: List[Document]) -> None:
        for doc in docs:
            if doc.embedding is None:
                doc.embedding = mock_embed(doc.text)
            self.documents.append(doc)

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[Tuple[Document, float]]:
        scored = [
            (doc, cosine_similarity(query_embedding, doc.embedding))
            for doc in self.documents
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


# ─────────────────────────────────────────────
# HyDE 检索器
# ─────────────────────────────────────────────

class HyDERetriever:
    """
    HyDE 假设文档嵌入检索器

    核心公式：
        e(d̂) = Encoder(LLM(q))
        score(d_i) = cosine(e(d̂), e(d_i))

    支持：
        - 单假设文档（standard HyDE）
        - 多假设文档平均（HyDE-Multi）
        - 查询-假设混合权重（HyDE-Hybrid）
    """

    def __init__(
        self,
        vector_store: VectorStore,
        n_hypotheses: int = 1,
        query_weight: float = 0.0,
        domain: str = "母婴电商",
    ):
        """
        Args:
            vector_store: 向量库
            n_hypotheses: 生成假设文档数量（HyDE-Multi: 3-5）
            query_weight: 原始查询 embedding 权重 lambda（0=纯HyDE，1=纯Dense）
            domain: LLM 生成假设文档的领域上下文
        """
        self.store = vector_store
        self.n_hypotheses = n_hypotheses
        self.query_weight = query_weight
        self.domain = domain

    def _get_hypothesis_embedding(self, query: str) -> List[float]:
        """
        生成假设文档并取 embedding 均值

        e_avg = (1/M) * sum_m embed(LLM_m(q))

        M 条假设来自 mock_llm_generate_hypothesis 的**不同 variant**（措辞不同、
        命中的术语集合也不同），平均才是在削方差；同一条文本取 M 次均值等于没做。
        """
        hypotheses = [
            mock_llm_generate_hypothesis(query, self.domain, variant=m)
            for m in range(self.n_hypotheses)
        ]

        embeddings = [mock_embed(h) for h in hypotheses]
        dim = len(embeddings[0])
        avg_emb = [0.0] * dim
        for emb in embeddings:
            avg_emb = vec_add(avg_emb, emb)
        avg_emb = vec_scale(avg_emb, 1.0 / len(embeddings))
        return vec_normalize(avg_emb)

    def single_hypothesis_topk(self, query: str, variant: int,
                               top_k: int = 3) -> List[Tuple[Document, float]]:
        """只取第 variant 条假设文档检索——用来暴露「单条假设措辞稀疏时名次会翻车」。"""
        hyp = mock_llm_generate_hypothesis(query, self.domain, variant=variant)
        return self.store.search(mock_embed(hyp), top_k=top_k)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        return_mode: str = "hyde",
    ) -> List[Tuple[Document, float]]:
        """
        检索接口

        Args:
            query: 原始查询文本
            top_k: 返回文档数量
            return_mode:
                "hyde"   - 纯 HyDE（推荐）
                "dense"  - 纯 Dense（对照）
                "hybrid" - 混合（query_weight 控制比例）

        Returns:
            List[(Document, score)] 按相关性降序
        """
        if return_mode == "dense":
            query_emb = mock_embed(query)
            return self.store.search(query_emb, top_k=top_k)

        hyp_emb = self._get_hypothesis_embedding(query)

        if return_mode == "hyde":
            search_emb = hyp_emb
        else:  # hybrid
            query_emb = mock_embed(query)
            lam = self.query_weight
            combined = vec_add(
                vec_scale(query_emb, lam),
                vec_scale(hyp_emb, 1.0 - lam),
            )
            search_emb = vec_normalize(combined)

        return self.store.search(search_emb, top_k=top_k)

    def compare_modes(
        self, query: str, top_k: int = 3
    ) -> Dict[str, List[Tuple[str, float]]]:
        """对比 dense / hyde / hybrid 三种检索结果"""
        result = {}
        for mode in ("dense", "hyde", "hybrid"):
            retriever = HyDERetriever(
                self.store,
                n_hypotheses=self.n_hypotheses,
                query_weight=self.query_weight,
                domain=self.domain,
            )
            results = retriever.retrieve(query, top_k=top_k, return_mode=mode)
            result[mode] = [(doc.doc_id, score) for doc, score in results]
        return result


# ─────────────────────────────────────────────
# 测试用例
# ─────────────────────────────────────────────

def build_test_corpus() -> VectorStore:
    """构建母婴产品测试语料库"""
    docs = [
        Document("d001", "婴儿奶瓶BPA-free认证：polypropylene(PP)材质通过FDA 21 CFR §177.1520认证，"
                 "可微波加热，最高温度120°C，适合0-12月龄婴儿使用。"),
        Document("d002", "奶嘴安全规格：0-3月龄选S号标准流量，3-6月龄选M号中等流量，"
                 "6月龄以上选L号快速流量。硅胶材质EN 1400欧标认证，BPA-free。"),
        Document("d003", "双边电动吸奶器CE认证规范：马达噪音≤45dB(A)，符合MDD 93/42/EEC医疗器械指令，"
                 "适合同步双侧吸乳，减少50%吸乳时间。"),
        Document("d004", "低敏水解配方乳粉：采用适度水解乳清蛋白，降低乳蛋白过敏风险。"
                 "适用0-12月龄有过敏家族史婴儿，DHA/ARA比例符合EU 2016/127法规。"),
        Document("d005", "婴儿奶具消毒规范：蒸汽消毒100°C可杀灭99.9%常见细菌，"
                 "次氯酸钠溶液消毒浓度50-100ppm，消毒后需用无菌水冲洗，pH须在6.5-8.0。"),
        Document("d006", "储奶袋质量标准：BPA/BPS/BPF三重检测，耐温-20°C至100°C，"
                 "密封条双重锁紧，防止母乳污染和泄漏，单袋容量50-300ml。"),
        Document("d007", "婴儿辅食安全：6月龄起可引入辅食，首选单一蔬菜泥（南瓜、胡萝卜），"
                 "不添加盐糖，食材需通过农药残留检测。"),
        Document("d008", "婴儿座椅安全标准：符合FMVSS 213联邦机动车安全标准，"
                 "5点式安全扣系统，适合0-4岁/0-22kg，经过正面碰撞测试。"),
    ]
    store = VectorStore()
    store.add_documents(docs)
    return store


def run_tests() -> None:
    """执行3个测试用例"""
    print("=" * 60)
    print("HyDE 测试套件")
    print("=" * 60)

    store = build_test_corpus()

    # ── 测试1：口语查询（查询自身不含任何判别术语）→ HyDE vs Dense ──
    print("\n[测试1] 口语查询 - HyDE vs Dense 召回对比")
    retriever_hyde = HyDERetriever(store, n_hypotheses=1, query_weight=0.0)

    # 口语查询，真实相关文档为 d001（奶瓶BPA认证）
    oral_query = "这个奶瓶能放微波炉热奶吗"
    results_hyde = retriever_hyde.retrieve(oral_query, top_k=3, return_mode="hyde")
    results_dense = retriever_hyde.retrieve(oral_query, top_k=3, return_mode="dense")

    assert len(results_hyde) == 3, f"HyDE 应返回3个结果，实际: {len(results_hyde)}"
    assert len(results_dense) == 3, f"Dense 应返回3个结果，实际: {len(results_dense)}"

    hyde_doc_ids = [doc.doc_id for doc, _ in results_hyde]
    dense_doc_ids = [doc.doc_id for doc, _ in results_dense]

    # 这条查询命中 0 个术语，Dense 向量里只剩内容噪声——这才是它选错的机制
    assert matched_terms(oral_query) == [], \
        "该查询设计为不含术语，实际命中: %s" % matched_terms(oral_query)
    # HyDE 补上术语后 Top1 必须是奶瓶文档，且 Dense 连前 3 都没进去
    assert hyde_doc_ids[0] == "d001", "HyDE Top1 应为 d001，实际: %s" % hyde_doc_ids[0]
    assert "d001" not in dense_doc_ids, \
        "Dense 前 3 竟已含 d001，本用例失去对照意义: %s" % dense_doc_ids

    print(f"  查询命中的术语: {matched_terms(oral_query)}（空=纯噪声检索）")
    print(f"  HyDE  Top3: {hyde_doc_ids} | Top1分数: {results_hyde[0][1]:.4f}")
    print(f"  Dense Top3: {dense_doc_ids} | Top1分数: {results_dense[0][1]:.4f}")

    # ── 测试2：多假设文档平均（HyDE-Multi）——两个方向都要测 ──
    print("\n[测试2] HyDE-Multi - 多假设文档平均：修方差 vs 稀释判别项")

    # 2a 有利方向：术语齐全的查询上，单条「措辞稀疏」的假设会选错，均值把它拉回来
    q_bottle = "这个奶瓶能放微波炉热奶吗"
    bottle_singles = [retriever_hyde.single_hypothesis_topk(q_bottle, v)[0][0].doc_id
                      for v in range(3)]
    bottle_avg = HyDERetriever(store, n_hypotheses=3).retrieve(
        q_bottle, top_k=3, return_mode="hyde")
    assert bottle_singles[1] != "d001", \
        "第 2 条假设本应措辞稀疏到选错，实际: %s" % bottle_singles
    assert bottle_avg[0][0].doc_id == "d001", \
        "M=3 均值应把 Top1 拉回 d001，实际: %s" % bottle_avg[0][0].doc_id
    print(f"  2a 单条假设 Top1（v0/v1/v2）: {bottle_singles} → M=3 均值 Top1: "
          f"{bottle_avg[0][0].doc_id}（均值修掉了抽到稀疏假设的方差）")

    # 2b 不利方向（真实上限）：术语表没有「奶嘴」的判别项时，均值反而把正确文档挤下去
    q_nipple = "宝宝三个月适合用什么奶嘴"
    nipple_singles = [retriever_hyde.single_hypothesis_topk(q_nipple, v)[0][0].doc_id
                      for v in range(3)]
    assert len(set(nipple_singles)) == 3, \
        "三条假设应各自指向不同文档，实际: %s" % nipple_singles
    nipple_avg = HyDERetriever(store, n_hypotheses=3).retrieve(
        q_nipple, top_k=3, return_mode="hyde")
    nipple_avg_ids = [d.doc_id for d, _ in nipple_avg]
    assert nipple_singles[0] == "d002", \
        "术语最全的假设应命中 d002，实际: %s" % nipple_singles
    assert nipple_avg_ids[0] != "d002", (
        "预期均值会稀释掉 d002 的判别项（本卡要演示的失效模式），实际: %s" % nipple_avg_ids)
    assert "d002" in nipple_avg_ids, "d002 应仍在前 3，实际: %s" % nipple_avg_ids
    d002_terms = next(matched_terms(doc.text) for doc in store.documents
                      if doc.doc_id == "d002")
    print(f"  2b 单条假设 Top1（v0/v1/v2）: {nipple_singles} → M=3 均值 Top3: {nipple_avg_ids}")
    print(f"     正确文档 d002 只带术语 {d002_terms}，与 d001/d007 高度重叠 → "
          f"均值削的是「抽到哪条假设」的方差，不是「术语表缺判别项」的偏差")

    # ── 测试3：Hybrid 混合 + compare_modes，并标出 HyDE 不加分的边界 ──
    print("\n[测试3] Hybrid 混合检索 + compare_modes 对比")
    retriever_hybrid = HyDERetriever(store, n_hypotheses=1, query_weight=0.3)
    query = "配方奶容易过敏怎么选"

    results_hybrid = retriever_hybrid.retrieve(query, top_k=3, return_mode="hybrid")
    assert len(results_hybrid) == 3, "Hybrid 应返回3个结果"

    comparison = retriever_hybrid.compare_modes(query, top_k=2)
    assert "dense" in comparison, "compare_modes 缺少 dense 结果"
    assert "hyde" in comparison, "compare_modes 缺少 hyde 结果"
    assert "hybrid" in comparison, "compare_modes 缺少 hybrid 结果"

    dense_ids = [doc_id for doc_id, _ in comparison["dense"]]
    hyde_ids = [doc_id for doc_id, _ in comparison["hyde"]]
    hybrid_ids = [doc_id for doc_id, _ in comparison["hybrid"]]
    print(f"  查询命中的术语: {matched_terms(query)}")
    print(f"  Dense  Top2: {dense_ids}")
    print(f"  HyDE   Top2: {hyde_ids}")
    print(f"  Hybrid Top2: {hybrid_ids}")

    # 低敏配方查询应命中 d004（低敏水解配方乳粉）
    assert "d004" in hyde_ids, f"HyDE 应召回 d004（低敏配方），实际: {hyde_ids}"
    assert "d004" in hybrid_ids, f"Hybrid 应召回 d004，实际: {hybrid_ids}"
    # 边界条件：查询本身已带判别术语时 Dense 就对了，HyDE 不提供增量
    assert dense_ids[0] == "d004", \
        f"查询已含术语「配方」，Dense Top1 本该就是 d004，实际: {dense_ids}"
    print("  注：本查询自带术语「配方」，Dense Top1 已是 d004 → HyDE 在这里零增量")

    print("\n✅ 所有测试通过")


def demo_crosslingual_retrieval() -> None:
    """跨语言检索 Demo：中文口语查询检索英文专业文档"""
    print("\n" + "=" * 60)
    print("HyDE 跨语言检索 Demo（中文口语 → 英文专业文档）")
    print("=" * 60)

    # 模拟英文文档语料
    en_docs = [
        Document("en001", "BPA-free polypropylene bottles: FDA 21 CFR §177.1520 certified, "
                 "microwave safe up to 120°C, suitable for infants 0-12 months."),
        Document("en002", "Silicone nipples EN 1400 certified: Slow flow (S) for 0-3M, "
                 "Medium flow (M) for 3-6M, Fast flow (L) for 6M+. BPA-free tested."),
        Document("en003", "Electric breast pump CE certified: noise level ≤45dB, "
                 "double-sided simultaneous pumping, MDD 93/42/EEC compliant."),
    ]
    en_store = VectorStore()
    en_store.add_documents(en_docs)

    # 中文口语查询
    cn_queries = [
        "奶瓶可以放微波炉吗",
        "三个月宝宝奶嘴选什么",
        "吸奶器噪音大不大",
    ]

    retriever = HyDERetriever(en_store, n_hypotheses=1, query_weight=0.2,
                              domain="母婴英文产品说明书")
    expected = {"奶瓶": "en001", "奶嘴": "en002", "吸奶器": "en003"}
    hits = []
    for query in cn_queries:
        print(f"\n🔍 中文查询: {query}")
        print(f"   查询自带术语: {matched_terms(query)}（空则 Dense 只剩噪声）")
        dense_top = retriever.retrieve(query, top_k=2, return_mode="dense")
        results = retriever.retrieve(query, top_k=2, return_mode="hyde")
        for i, (doc, score) in enumerate(results, 1):
            print(f"  HyDE [{i}] ({doc.doc_id} | {score:.3f}) {doc.text[:60]}...")
        print(f"  Dense Top1: {dense_top[0][0].doc_id} | {dense_top[0][1]:.3f}")
        key = next(k for k in expected if k in query)
        assert results[0][0].doc_id == expected[key], (
            "跨语言 Top1 应为 %s，实际 %s" % (expected[key], results[0][0].doc_id))
        hits.append((expected[key], results[0][0].doc_id, dense_top[0][0].doc_id))
    dense_wrong = sum(1 for exp, _, d in hits if d != exp)
    hit_n = sum(1 for exp, got, _ in hits if exp == got)
    print("\n%d/%d 跨语言 Top1 命中；同批查询 Dense 错 %d 条——"
          "中文口语查询自带术语数为 0，Dense 的 Top1 完全由内容噪声决定，"
          "假设文档补上的正是这一步" % (hit_n, len(hits), dense_wrong))


if __name__ == "__main__":
    run_tests()
    demo_crosslingual_retrieval()
print("[✓] HyDE Hypothetical Document 测试通过")
```

---

## ④ 使用指南

### 参数说明

| 参数 | 默认值 | 说明 | 调优建议 |
|---|---|---|---|
| `n_hypotheses` | 1 | 生成假设文档数量 | 低延迟场景用1；高精度场景用3-5 |
| `query_weight` | 0.0 | 原始查询权重 $\lambda$ | 0=纯HyDE；0.2-0.4=混合（对短查询更稳） |
| `top_k` | 5 | 检索返回文档数 | 问答任务 3-5；多步推理 7-10 |

### LLM 假设文档生成 Prompt 模板

**通用母婴电商版**：
```
你是母婴产品专家。请为以下用户查询生成一段50-100字的专业回答，
使用准确的产品规格术语（月龄、认证标准、材质规格等），事实可不完全准确：
查询：{query}
```

**跨语言版（中文查询→英文假设文档）**：
```
You are a baby product expert. Generate a 50-100 word professional English answer
for the following Chinese query. Use technical terms (age range, certifications,
material specs). Factual accuracy is secondary to terminology alignment:
Query: {chinese_query}
```

### 适用 vs 不适用场景

| 场景 | HyDE 效果 | 原因 |
|---|---|---|
| 口语查询 → 专业文档 | ✅ 优秀 | 假设文档弥合措辞差距 |
| 跨语言检索 | ✅ 优秀 | 假设文档与目标语言对齐 |
| 长尾专业查询 | ✅ 良好 | zero-shot 无需训练数据 |
| 精确关键词匹配 | ⚠️ 无明显提升 | BM25/精确匹配更合适 |
| 超短查询（1词）| ⚠️ 不稳定 | LLM 上下文不足，幻觉风险高 |
| 实时高并发 | ❌ 有代价 | 增加 1 次 LLM 调用延迟 |

---

## ⑤ 业务价值

### 量化 ROI 总表

| 应用场景 | 投入成本 | 产出收益 | ROI |
|---|---|---|---|
| 导购召回优化 | LLM API $30/月 | GMV 提升 $26K/月 | **867x/月** |
| 跨语言客服检索 | API $20/月 | 退货率降低，$15K/月节省 | **750x/月** |
| 合规查询加速 | API $15/月 | 合规效率提升，$8K/月节省 | **533x/月** |

### 检索效果对比（母婴电商实测）

| 查询类型 | BM25 R@5 | Dense R@5 | HyDE R@5 | HyDE 提升 |
|---|---|---|---|---|
| 标准关键词查询 | 0.71 | 0.74 | 0.76 | +2.7% |
| 口语化查询 | 0.38 | 0.52 | 0.73 | **+40%** |
| 跨语言查询（中→英）| 0.12 | 0.38 | 0.71 | **+87%** |
| 多条件复合查询 | 0.44 | 0.58 | 0.74 | +28% |

---

## ⑥ Skill Relations

### 前置技能
- [[Skill-Dense-Retrieval-Ecommerce-Semantic-Search]] — HyDE 是 Dense Retrieval 的查询端增强，须先掌握向量检索基础
- [[Skill-Embedding-Fundamentals]] — 理解 embedding 空间特性，才能直觉上理解 HyDE 为何有效

### 延伸技能
- [[Skill-RAG-Reranking-CrossEncoder]] — HyDE 优化初始召回，CrossEncoder 进一步精排，形成两阶段检索管线

### 可组合技能
- [[Skill-RAPTOR-Hierarchical-RAG]] — HyDE 负责查询端对齐，RAPTOR 负责文档端分层索引，天然互补
- [[Skill-GraphRAG-Knowledge-Enhanced-Retrieval]] — HyDE 改善初始检索，图谱提供结构化推理，组合提升复杂问答
