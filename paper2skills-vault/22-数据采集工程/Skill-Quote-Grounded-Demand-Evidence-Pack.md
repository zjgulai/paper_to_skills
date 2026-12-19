---
title: Quote-Grounded Demand Evidence Pack — 引用锚定需求证据包
doc_type: knowledge
module: 22-数据采集工程
topic: quote-grounded-demand-evidence-pack
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2612.09958
roadmap_phase: phase4
expert_seats:
  - AGT-006
---

# Skill Card: Quote-Grounded Demand Evidence Pack — 引用锚定需求证据包

> **论文**：gTrex: Making LLM Extractions Auditable (arXiv:2612.09958v1，IEEE BigData 2026 TrustAI-BD workshop；MIT 开源 github.com/orhung/gtrex，PyPI 1.4.9) | **桥梁**：22-数据采集工程 ↔ 16-智能体工程 ↔ 07-NLP-VOC | **画布机制**：`IO-02 客户声音需求与问题发现` | **席位**：`AGT-006`
> **反直觉来源**：「有引用」不等于「引用在原文里」，更不等于「引用支持断言」。同一批 186,539 条 SEC 引用只换校验策略，命中率就从 37.19% 变到 80.58%，43.39 个百分点极差全在校验器；1,403 条植入改义引用有 1,402 条 difflib≥0.90。
> **业务桥**：母婴 VOC 需求断言只做到文字上「来自评论」，立项评审追问「这条需求凭什么」时逐条追溯断链——要把断言、verbatim 引文、源码点偏移与来源哈希绑成机器可核验证书。

## ① 算法原理

### 核心思想

关键实证锚点：同一批 186,539 条 SEC 引用只换策略，命中率 37.19%→76.41%→80.58%，43.39 个百分点的极差全在校验器而不在模型（§V-B）；1,403 条植入改义引用有 1,402 条 difflib≥0.90，模糊阈值分不清改义（§V-D）。gTrex §II-A 把 grounding 拆成 G0 留存 / G1 包含 / G2 定位 / G3 字段支持 / G4 断言支持五个谓词而非布尔值：G1、G2 由与模型无关的确定性校验器在声明策略 π 下判定，G3、G4 只能交人审；G2⇒G1 但非严格链，改写句可 G3 成立而 G1 失败。§III-B 逐条出证书，带判决、tier、码点偏移、策略标识与源哈希。

### 数学直觉

准入是合取不是分数：`bound(r) = G1(π) ∧ G2(声明偏移) ∧ guards()`，任一为假即降级转人审。π 一改判决就变，故证书必须内嵌 policy_id——论文自陈「标识不提供认证」，哈希只锁来源版本不证断言为真。

### 关键假设与迁移

- 语料是 SEC/法院/专利/新闻的便利样本，命中率不能给模型或域排名（§VII）。
- G3、G4 论文完全未评、0.65 阈值未经 calibrate、守卫为英文词表（3 个 antonym 反例仍被 0.90 修复替换）→ 本卡只拒收降级，不做源文替换。
- 卡内 tier 阶梯、阈值与偏移口径是本项目简化模型，非 gTrex 复现；多语言评论的否定与方向词表需自建。

## ② 母婴出海应用案例

### 场景1：VOC 需求断言逐条绑定 verbatim 引文

- **业务问题**：DE/JP 站评论与退货原因经 LLM 抽成「背带扣具单手无法操作」这类需求断言，评审要几条原始评论支撑时，引文常是模型复述句或指向找不到的位置，立项证据逐条断链。
- **预期产出**：每条需求断言挂 verbatim 引文与源码点偏移，逐条生成证书（verdict/tier/offsets/policy_id/源 sha256）；只有 G1 与 G2 双过者进立项证据包，其余判 unlocated 转人审并保留模型原句。
<!-- evidence_ref_for_biz_fragment: 只有 G1 与 G2 双过者进立项证据包，其余判 unlocated 转人审并保留模型原句 -->
- **三轨验证**：成本是单核 0.16 ms/条量级，机检在工程上可行；合规上把「有引用」与「引用可回溯」分开留痕；风险是绑定通过不代表断言正确，G3/G4 仍须人审。

### 场景2：需求证据导出包的断链定位

- **业务问题**：交给商品与合规团队的需求证据 CSV 只有结论列没有 evidence 列，分不清引文是「从未生成」还是「事后被管道丢弃」，被改写过的存储文本也无从与模型原始输出比对。
- **预期产出**：导出前逐格审计，空值与 N/A、[] 一律计为缺失并出清单，按责任位分派（采集侧补列、管道侧留存原始响应与偏移），未补齐不得进 IO-03 商业论证。
- **三轨验证**：成本是一次列检查加占位符词表；合规上让静默丢弃变成可见缺口；风险是平台导出格式变更需同步词表。

## ③ 代码模板
```python
import hashlib, re, unicodedata
from difflib import SequenceMatcher
TYPO = {"‘": "'", "’": "'", "“": '"', "”": '"', "—": "-", "–": "-"}          # tier3 排版等价
WATCH, SCALE = {"not", "no", "may", "must", "higher", "lower"}, {"thousand", "million", "billion"}
PLACE = {"", "-", "n/a", "none", "null", "[]"}                                 # 占位符按缺失计
POLICY, CUT = "p2s-voc-pi-v1", 4                                               # π：tier1–4 sound，5 需 allow_unsound
def _norm(text, tier):
    """π 归一化并保留每字符的源（NFC）码点：1 精确 2 折空白 3 排版 4 大小写 5 skeleton(unsound)。"""
    src = unicodedata.normalize("NFC", text)
    out, pos, i = [], [], 0
    while i < len(src):
        ch = src[i]
        if tier > 1 and ch.isspace():
            while src[i + 1:i + 2].isspace(): i += 1
            ch = " "
        ch = TYPO.get(ch, ch) if tier > 2 else ch
        flat = ch.casefold() if tier > 3 else ch
        out += list(flat); pos += [i] * len(flat); i += 1
    kp = [(c, p) for c, p in zip(out, pos) if tier < 5 or c.isalnum()]
    return "".join(c for c, _ in kp), [p for _, p in kp]
def locate(quote, source, tiers=(1, 2, 3, 4, 5)):
    src = unicodedata.normalize("NFC", source)
    for tier in tiers:                                    # G1 包含：判决随声明策略 π 而变
        nq, _ = _norm(quote, tier); ns, pos = _norm(src, tier)
        if not nq or (k := ns.find(nq)) < 0: continue
        a, b = pos[k], pos[k + len(nq) - 1] + 1           # 偏移回写源码点，不是归一分区
        prv, nxt = src[a - 1:a], src[b:b + 1]
        if (prv.isalnum() and src[a].isalnum()) or (nxt.isalnum() and src[b - 1].isalnum()): continue
        if nxt.isdigit() or (nxt in ".,/" and src[b + 1:b + 2].isdigit()): continue   # 425.1 ⊏ 425.14
        return tier, (a, b)
    return None
def guards(quote, span):
    f = lambda t: (re.findall(r"\d+(?:[.,]\d+)*", t), set(re.findall(r"[a-z]+", t.casefold())))
    (qn, qw), (sn, sw) = f(quote), f(span)                # 数字/量级词 → numeric；否定·情态·方向 → polarity
    return [g for g, bad in (("numeric", qn != sn or qw & SCALE != sw & SCALE), ("polarity", qw & WATCH != sw & WATCH)) if bad]
def bind(assertion, quote, source, claimed=None):
    """逐条证书：verdict/tier/offsets/verify_at/策略标识/源 sha256；G1+G2 都过才 admitted，G3、G4 转人审。"""
    src = unicodedata.normalize("NFC", source)
    cert = {"assertion": assertion, "verdict": "unlocated", "tier": 0, "offsets": None,
            "policy_id": POLICY, "human_review": ["G3", "G4"],
            "source_sha256": hashlib.sha256(src.encode()).hexdigest()[:16]}
    if (hit := locate(quote, src)):
        tier, (a, b) = hit
        cert.update(tier=tier, first_hit=[a, b], offsets=[a, b] if tier <= CUT else None,
                    verdict="grounded" if tier <= CUT else "grounded_loose")
        if claimed:                                       # G2：必须在声明偏移处命中
            cert["verify_at"] = _norm(quote, tier)[0] == _norm(src[claimed[0]:claimed[1]], tier)[0]
            if cert["verdict"] == "grounded":
                cert["offsets"] = list(claimed) if cert["verify_at"] else None
                if not cert["verify_at"]: cert["verdict"] = "unlocated"   # 位置不可核验 ≠ 捏造
    cert["admitted"] = cert["verdict"] == "grounded"
    return cert
def audit_export(rows, col="evidence"):                   # G0：缺 evidence 列分不清从未生成还是事后丢弃
    if not rows or col not in rows[0]: return {"verdict": "no_evidence_column", "missing": len(rows)}
    return {"verdict": "audited", "missing": [r["id"] for r in rows if str(r.get(col, "")).strip().casefold() in PLACE]}

SRC = ("The carry strap broke after two weeks; not usable on a stroller.\n"
       "Strap broke —  not usable, refund batch 425.14 units, EU revenue (10.0 million).\n"
       "The carry strap broke after two weeks; not usable on a stroller.\n")
SENT = "The carry strap broke after two weeks; not usable on a stroller."
c1 = bind("扣具判定左右 SKU 去留", SENT, SRC, (146, 210))
assert c1["admitted"] and c1["verify_at"] and c1["first_hit"] == [0, 64] < c1["offsets"] and c1["policy_id"] == POLICY and len(c1["source_sha256"]) == 16
assert bind("x", SENT, SRC, (150, 214))["verdict"] == "unlocated"                # G2：首命中≠存储位置
assert locate("strap broke - not usable", SRC, (1,)) is None and locate("strap broke - not usable", SRC)[0] == 4
assert (lo := bind("EU 营收", "$100 million", SRC))["verdict"] == "grounded_loose" and not lo["admitted"] and lo["offsets"] is None
assert bind("x", "able on a stroller", SRC)["verdict"] == bind("x", "batch 425.", SRC)["verdict"] == "unlocated"
assert guards("of claim 18", "of claim 13") == guards("EU revenue 10 million", "EU revenue 10") == ["numeric"]
assert guards("the buckle may determine", "the buckle determines") == ["polarity"] and guards("Strap Broke", "strap broke") == []
assert SequenceMatcher(None, "of claim 18", "of claim 13").ratio() > 0.90        # 相似度放行、守卫拒收
assert audit_export([{"id": "r1", "note": SENT}])["verdict"] == "no_evidence_column" and audit_export([{"id": "r1", "evidence": SENT}, {"id": "r2", "evidence": "N/A"}])["missing"] == ["r2"]
print(f"[✓] 引用锚定需求证据包自检通过 bound={c1['verdict']} loose={lo['verdict']} policy={POLICY}")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-FActScore-Claim-Verification-Pipeline]]——原子断言拆分与逐断言核验，是 G3/G4 人审侧的前置。
- **前置/可组合**：[[Skill-Hash-Chained-Source-Document-Audit-Trail]]——证书里的源哈希要挂进哈希链才构成来源链。
- **可组合**：[[Skill-EviBench-Missing-Conflicting-Evidence]]——缺失/冲突证据下的 grounded 判定与本卡准入合取互补。
- **延伸技能**：[[Skill-Evidence-Certificate-Agent-Verifier-Pipeline]]（16-智能体工程，同 `AGT-006` 席位）——把逐条证书接到 Agent 验证回执。
- **延伸技能**：[[Skill-LadderTeam-JTBD-Demand-Elicitation]]（07-NLP-VOC 镜像）——需求断言的生产侧，本卡是其证据绑定侧。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：避免一次凭不可回溯断言开款（单 SKU 开发加首批备货 10–30 万元级）即可覆盖全量绑定校验；证据复查按千条断言 0.5–2 人日量级回收（业务假设）。
- **实施难度**：⭐⭐⭐☆☆；主要成本在管道侧留存原始响应与码点偏移、多语言否定词表，不在判定算法本身。
- **优先级**：⭐⭐⭐⭐☆；凡以 VOC 断言驱动开款、宣称或合规举证的场景优先，无原始响应留存的先补 G0。
