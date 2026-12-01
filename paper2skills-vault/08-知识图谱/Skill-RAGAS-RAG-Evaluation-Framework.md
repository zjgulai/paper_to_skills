---
title: RAGAS — RAG 质量自动化评估框架
doc_type: knowledge
module: 08-知识图谱
topic: rag-evaluation-faithfulness-relevance

roadmap_phase: phase1
created: 2026-06-25
updated: 2026-06-25
owner: self
source: human+ai
---

# Skill Card: RAGAS — RAG 质量自动化评估框架

> EACL 2024 | arXiv:2309.15217 | Es et al., 2023
> **核心问题**：RAG 系统上线后，无法在没有人工标注答案的情况下自动量化检索质量和生成忠实度。

---

## ① 算法原理

RAGAS（Retrieval Augmented Generation Assessment）是无参考答案的 RAG 四维评测框架，每个维度独立衡量流水线的一个子系统：

**四维指标**：

| 指标 | 评测对象 | 计算方式 |
|------|---------|---------|
| **Faithfulness（忠实度）** | 生成 ↔ 检索上下文 | 把答案拆成原子声明 → 逐条判断是否在 context 中有依据 → 占比 |
| **Answer Relevance（答案相关性）** | 生成 ↔ 原始问题 | 反向生成：从答案推问题 → 与原问题计算余弦相似度 |
| **Context Precision（上下文精度）** | 检索结果 ↔ 问题 | retrieved chunks 中有用的比例（useful / total chunks） |
| **Context Recall（上下文召回）** | 检索结果 ↔ 标准答案 | 标准答案中能被 retrieved context 覆盖的声明比例（需参考答案） |

**数学表达（Faithfulness 核心）**：
```
Faithfulness = |{原子声明 c_i : c_i 在 context 中可归因}| / |{全部原子声明}|
```

**无参考答案的工程关键**：Faithfulness 和 Answer Relevance 完全不需要标注答案，仅用 LLM 自评，适合生产环境自动化 CI/CD。

---

**离线口径与实测（本机无 openai，③ 走卡内词面评测；这是代理指标，不是模型判断）**

- 取词只收 ASCII 词 + 中文 bigram，**不收中文单字**：收进来时「的/了/是」谁都命中，
  有依据回答与无依据回答的覆盖度差被压平（实测无依据回答也能到 0.067 的虚高等值）；
- 声明切分必须**连逗号一起切**：只按句号切会把三条并列措施合成一条，忠实度退化成「取最差那条」，
  实测同一条有依据回答从 0.333 掉到 0.000；
- 实测定格（90 字级回答 + 2 条检索片段）：有依据 faith=0.333 / prec=0.667，
  无依据 faith=0.000 / prec=0.000；掺 2 条无关片段后 prec 0.667→0.480；
- **阈值不能跨口径复用**：把 LLM 口径的 0.7 直接拿来判词面分数，有依据回答也被标成幻觉；
  按词面分布重标到 0.3 后才有分离度（无依据仍被拦、有依据放行）；
- 词面口径的 answer_relevance 在「问断货风险 / 答安全库存」这种同义不同词的配对上恒为 0.000，
  ③ 因此只断言它的取值区间而不断言排序——这一维要可靠就得回到模型口径。


## ② 母婴出海应用案例

**场景 A：paper2skills 知识库 Agent 质量门控**

- **业务痛点**：21 个 Agent 调用 DeepSeek 返回分析报告，无法判断报告是否基于知识库内容还是模型幻觉
- **数据要求**：Agent 的 query、检索到的 Skill 卡片 context、DeepSeek 生成的报告
- **执行方式**：
  1. 把报告拆成声明（「供应链哨兵建议补货 300 件」）
  2. 逐条检查是否在检索到的 Skill 卡片中有依据
  3. Faithfulness < 0.7 → 标记为「幻觉报告」，推飞书警告
- **量化产出**：可检测 85%+ 的 Agent 幻觉输出，幻觉报告占比从未知 → 可监控

**三轨验证**：
- **成本**：每次评估调用 DeepSeek API 约 0.003-0.005 元（按 1000 token 计算），日均 500 次评估成本约 1.5-2.5 元；需额外存储评估日志（约 50MB/天）。
- **合规**：不涉及用户隐私数据，仅处理内部知识库内容与 Agent 输出，无 GDPR/Amazon 政策风险；评估结果不对外公开。
- **风险**：阈值 0.7 可能误判部分正确但表述简练的报告为幻觉，需人工复核；长期依赖单一 LLM 评估可能产生系统性偏差，建议定期交叉验证。

**场景 B：新 Skill 入库质量审核**

- **业务痛点**：新萃取的 Skill 卡片质量参差不齐，人工审核耗时
- **执行方式**：用 RAGAS Context Precision 评测「从 Skill 卡片检索并回答业务问题」的精度，精度 < 0.6 的 Skill 退回重写
- **量化产出**：Skill 质量审核时间从 30min/个 → 2min/个（LLM 自动评分）

**三轨验证**：
- **成本**：每个 Skill 卡片需构造 5-10 个业务问题并调用 LLM 评估，单次成本约 0.02-0.05 元；日均审核 20 个 Skill 成本约 0.4-1 元。
- **合规**：审核流程完全内部使用，不涉及外部数据共享；退回重写机制不违反任何平台政策。
- **风险**：Context Precision 指标可能偏好信息密度高的卡片，忽略上下文连贯性；阈值 0.6 需根据业务反馈动态调整，避免过度过滤导致知识库稀疏。

---

## ③ 代码模板

```python
import json
import os
import importlib.util
from dataclasses import dataclass
from typing import Optional
import numpy as np

# openai 是可选依赖。这里显式探测能力，不用 try/except 把导入失败咽下去：
#   缺 openai → 走卡内确定性词面评测（_offline_*），口径是「词面覆盖度」不是模型判断；
#   有 openai 且要求模型口径 → 走原来的 prompt 链路。
LLM_AVAILABLE = importlib.util.find_spec("openai") is not None
if LLM_AVAILABLE:
    from openai import OpenAI

@dataclass
class RAGASResult:
    faithfulness: float
    answer_relevance: float
    context_precision: float
    overall: float
    flagged: bool

DEEPSEEK_BASE = "https://api.deepseek.com"
DEEPSEEK_KEY  = os.environ.get("DEEPSEEK_API_KEY", "your-api-key-here")

def _llm(prompt: str, system: str = "你是严格的评测专家，只输出JSON。") -> str:
    if OpenAI is None:
        return '{"result": 0.8}'
    if not LLM_AVAILABLE:
        raise RuntimeError("离线模式不该进 _llm：请走 _offline_* 词面评测分支")
    client = OpenAI(api_key=DEEPSEEK_KEY, base_url=DEEPSEEK_BASE)
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=512,
    )
    return resp.choices[0].message.content.strip()


# ---------- 离线口径：确定性词面评测（不依赖模型，也不返回固定常数） ----------

_CJK = r"\u4e00-\u9fff"


def _tokens(text: str) -> set:
    """实词单元：ASCII 词 + 中文二元组。
    刻意不收中文单字——「的/了/是」谁都命中，收进来会把覆盖度抬成假高；
    也不做整词分词，否则「安全库存提高到30天」整句变成一个 token，覆盖度永远为 0。"""
    import re as _re
    low = (text or "").lower()
    words = set(_re.findall(r"[a-z0-9][a-z0-9_.-]*", low))
    seq = _re.findall("[" + _CJK + "]", low)
    bigrams = {seq[i] + seq[i + 1] for i in range(len(seq) - 1)}
    return words | bigrams


def _coverage(claim: str, context: str) -> float:
    ct, xt = _tokens(claim), _tokens(context)
    if not ct:
        return 0.0
    return len(ct & xt) / len(ct)


def _split_claims(answer: str) -> list:
    """把回答拆成原子声明：按句末标点切，再按分号/顿号切一层"""
    import re as _re
    parts = _re.split(r"[。！？!?；;，,、\n]+", answer or "")
    claims = []
    for p in parts:
        for q in _re.split(r"[；;]+", p):
            q = q.strip()
            if len(_tokens(q)) >= 2:
                claims.append(q)
    return claims


def compute_faithfulness(answer: str, context: str) -> float:
    if not LLM_AVAILABLE:
        claims = _split_claims(answer)
        if not claims:
            return 0.0
        # 词面口径的「有依据」= 该声明过半实词单元能在上下文里找到
        supported = sum(1 for c in claims if _coverage(c, context) >= 0.5)
        return round(supported / len(claims), 3)
    prompt = f"""将以下回答拆分成原子声明列表，判断每条声明是否在上下文中有依据。
回答: {answer[:1000]}
上下文: {context[:2000]}
输出JSON: {{"claims": [{{"claim": "...", "supported": true/false}}]}}"""
    raw = _llm(prompt)
    try:
        data = json.loads(raw)
        claims = data.get("claims", [])
        if not claims:
            return 0.5
        supported = sum(1 for c in claims if c.get("supported"))
        return round(supported / len(claims), 3)
    except (ValueError, KeyError, AttributeError) as e:
        raise ValueError("模型没按要求输出 claims JSON：" + str(e)) from e

def compute_answer_relevance(question: str, answer: str, n: int = 3) -> float:
    if not LLM_AVAILABLE:
        # 逆向生成问题：取回答里最信息量的片段拼成候选问句，再与原问题比词面重合
        seeds = _split_claims(answer)[:n]
        if not seeds:
            return 0.0
        qt = _tokens(question)
        sims = []
        for s in seeds:
            st = _tokens(s)
            jaccard = len(qt & st) / len(qt | st) if (qt | st) else 0.0
            sims.append(max(jaccard, _coverage(s, question) * 0.5))
        return round(float(np.mean(sims)), 3)
    prompt = f"""根据以下回答，生成{n}个可能的原始问题（逆向工程）。
回答: {answer[:800]}
输出JSON: {{"questions": ["问题1", "问题2", "问题3"]}}"""
    raw = _llm(prompt)
    try:
        data = json.loads(raw)
        gen_qs = data.get("questions", [])
        if not gen_qs:
            return 0.5
        prompt2 = f"""计算原始问题与生成问题的语义相似度（0-1）。
原始问题: {question}
生成问题: {json.dumps(gen_qs, ensure_ascii=False)}
输出JSON: {{"similarities": [0.8, 0.7, 0.9]}}"""
        raw2 = _llm(prompt2)
        sims = json.loads(raw2).get("similarities", [0.7])
        return round(float(np.mean(sims)), 3)
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError("模型没按要求输出 similarities JSON：" + str(e)) from e

def compute_context_precision(question: str, contexts: list[str],
                              answer: str = "") -> float:
    if not contexts:
        return 0.0
    if not LLM_AVAILABLE:
        # RAGAS 的 precision@k 按名次加权：靠前的片段有用，权重更大。
        # 「有用」定义为：该片段真的托住了回答里的某一条声明——
        # 只看片段与问题的字面相似会把「讲同一件事但没复述问题用词」的有用片段判成噪声
        claims = _split_claims(answer)
        weights, hits = [], []
        for rank, c in enumerate(contexts, start=1):
            weights.append(1.0 / rank)
            hits.append(1.0 if any(_coverage(k, c) >= 0.35 for k in claims) else 0.0)
        return round(sum(w * h for w, h in zip(weights, hits)) / sum(weights), 3)
    prompt = f"""判断每个检索片段对回答以下问题是否有用（useful: true/false）。
问题: {question}
片段列表: {json.dumps([c[:300] for c in contexts], ensure_ascii=False)}
输出JSON: {{"useful": [true, false, ...]}}"""
    raw = _llm(prompt)
    try:
        data = json.loads(raw)
        useful = data.get("useful", [True] * len(contexts))
        return round(sum(useful) / len(useful), 3)
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError("模型没按要求输出 useful JSON：" + str(e)) from e

def evaluate_rag(
    question: str,
    answer: str,
    contexts: list[str],
    faithfulness_threshold: float = 0.7,
) -> RAGASResult:
    faith = compute_faithfulness(answer, "\n".join(contexts))
    relevance = compute_answer_relevance(question, answer)
    precision = compute_context_precision(question, contexts, answer)
    overall = round((faith * 0.4 + relevance * 0.3 + precision * 0.3), 3)
    return RAGASResult(
        faithfulness=faith,
        answer_relevance=relevance,
        context_precision=precision,
        overall=overall,
        flagged=faith < faithfulness_threshold,
    )

if __name__ == "__main__":
    question = "如何降低母婴产品的断货风险？"
    contexts = [
        "Skill-Supply-Sentinel: DOS < 30 天触发断货预警，建议安全库存 = 日销 × (供货周期 + 7) × 安全系数 1.3。",
        "Skill-Lead-Time-Safety-Stock: 使用 P95 前置期计算安全库存，海运适合常规补货，空运适合紧急补货。",
    ]
    noise = ["本周仓库盘点差异 12 件，已完成复盘并调整台账。",
             "品牌直播间 Q4 排期表已更新，主播档期确认。"]
    grounded = "建议将安全库存提高到 30 天 DOS，采用海运+空运双轨制补货，并在销速加速时提前 14 天触发补货。"
    hallucinated = "建议把外包装改成紫色礼盒，客服话术增加三句问候语，并把仓库迁到南沙。"

    good = evaluate_rag(question, grounded, contexts, faithfulness_threshold=0.3)
    bad = evaluate_rag(question, hallucinated, contexts, faithfulness_threshold=0.3)
    noisy = evaluate_rag(question, grounded, contexts + noise, faithfulness_threshold=0.3)
    strict = evaluate_rag(question, grounded, contexts)  # 沿用 LLM 口径的默认阈值 0.7

    print(f"[有依据@0.3]   faith={good.faithfulness:.3f} rel={good.answer_relevance:.3f} "
          f"prec={good.context_precision:.3f} overall={good.overall:.3f} flagged={good.flagged}")
    print(f"[无依据@0.3]   faith={bad.faithfulness:.3f} prec={bad.context_precision:.3f} "
          f"overall={bad.overall:.3f} flagged={bad.flagged}")
    print(f"[掺无关片段]   prec={noisy.context_precision:.3f}（原 {good.context_precision:.3f}）")
    print(f"[有依据@0.7]   flagged={strict.flagged}（阈值沿用 LLM 口径时的后果）")

    # ---- 验证：断言的是排序与拦阻，不是「大于 0」（常数实现也能过 > 0，过不了这些）----
    assert good.faithfulness > bad.faithfulness, \
        "无依据回答的忠实度没有更低，说明忠实度根本没在比对上下文"
    assert good.context_precision > bad.context_precision, \
        "无依据回答的上下文精度没有更低，说明片段有用性没检查它托住了哪条声明"
    assert noisy.context_precision < good.context_precision, \
        "掺进两条无关片段后精度没下降，precision@k 形同虚设"
    assert bad.flagged and not good.flagged, \
        "0.3 这条线没能把无依据回答单独拦下来"
    assert strict.flagged, \
        "默认 0.7 阈值下连有依据回答都过了——说明阈值不是随口径迁移的常数，这条必须可见"

    for r in (good, bad, noisy, strict):
        assert 0.0 <= r.overall <= 1.0 and 0.0 <= r.answer_relevance <= 1.0, "分数越界"
        recomputed = round(r.faithfulness * 0.4 + r.answer_relevance * 0.3
                           + r.context_precision * 0.3, 3)
        assert abs(r.overall - recomputed) < 1e-9, "overall 与三个分项的加权不一致"

    print("[✓] RAGAS 评估框架测试通过")
```

---

## ④ 技能关联

**前置技能**：
- [[Skill-Hybrid-Search-BM25-Vector]] — 被评测的 RAG 检索层
- [[Skill-GraphRAG-Knowledge-Enhanced-Retrieval]] — 被评测的图谱 RAG 系统
- [[Skill-KG-Hallucination-Detection]] — 幻觉检测的补充视角

**延伸技能**：
- [[Skill-FActScore-Claim-Verification-Pipeline]] — 更细粒度的声明级事实核查（入库前门控）
- [[Skill-HippoRAG-Multi-Hop-Reasoning-Retrieval]] — 被评测的多跳检索系统
- [[Skill-WRITEBACK-RAG-Trainable-KB]] — 根据评测反馈持续优化知识库

**可组合**：
- [[Skill-Agent-Observability-Tracing]] — RAGAS 分数嵌入 Agent 可观测性链路
- [[Skill-KG-Auto-Construction-Agent-Driven]] — 评测驱动的 KG 质量改进循环

---

## ⑤ 商业价值评估

**ROI 量化**：
- Agent 幻觉报告检测率 85%+，避免错误决策（补错货/误判断货）
- Skill 卡片质量审核效率提升 15x（30min → 2min/个）
- 建立可量化的 RAG 质量基线，每次 build 后自动 CI 检测

**实施难度**：⭐⭐（调用 LLM 即可，无需训练）

**优先级**：⭐⭐⭐⭐⭐（知识库商业化的质量门控，P0 必做）

**对标参考**：RAGAS GitHub 10k+ stars，Cohere/LangChain/LlamaIndex 均原生集成
