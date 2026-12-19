---
title: Brand Ideal Positioning Asset Versioning — 品牌定位资产本体化与版本化
doc_type: knowledge
module: 08-知识图谱
topic: brand-ideal-positioning-asset-versioning
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2105.05781
roadmap_phase: phase4
expert_seats: ["AGT-029", "AGT-030", "AGT-031"]
---

# Skill Card: Brand Ideal Positioning Asset Versioning — 品牌定位资产本体化与版本化

> **论文**：The Semantic Brand Score（Journal of Business Research 88:150-160, 2018；DOI 10.1016/j.jbusres.2018.03.026）| **arXiv**：2105.05781 | **桥梁**: 08-知识图谱 ↔ 15-营销投放分析 ↔ 20-AI视频生成 | **画布机制**: `C-034 品牌定位与主张` | **席位**: `AGT-029`(立言) `AGT-030`(叙事) `AGT-031`(绘影)
> **反直觉来源**：论文 §4 的 85 周 Granger 检验里，最能预测股价的不是提及量 Prevalence 而是桥接位置 Connectivity（Lag4 χ²=13.41，Table 1）；§3.2 更直接——SBS 不含正负号，差评风暴能把品牌分数顶到最高。把品牌资产压成一个数，等于把「说得多、说得杂、说得居中」三件事混成一件事。
> **业务桥**：品牌资产必须落到可版本化的本体对象上——定位陈述有版本号、共现网络有语料快照、主张有证据绑定；否则换一次语料或改一次分词，历史基线整体作废，定位基线与叙事/素材对齐就无人可审计。

## ① 算法原理
关键实证锚点：论文 §4 用「more than 10,000 employees on the company intranet forum, from September 2015 to April 2017」的内网论坛语料跟踪一次品牌迁移，新品牌 SBS 升、旧品牌降，走势与外部调研排名一致；85 周股价周差分的 Granger 检验中 Connectivity 在 lag 3–5 显著（`χ²=11.36**`、`13.41**`、`12.32*`，Table 1），强于 Prevalence 与 Diversity。卡内数字均出自该论文，节号见括注。

机制：分词语料先建词共现网络——同一文档内相距 ≤5 词的词对连边（§3 p.14「within a range of five words」），对称化、去自环、重复共现合成边权；品牌节点取三维，各自 z 标准化后**等权**相加（§3.1 p.19「each component has the same weight」）：`PREV′=f(gi)/totW`（p.16）、`DIV′=d(gi)/(n−1)`（p.17）、`CON′=Σ_{j<k} d_jk(gi)/d_jk ÷ [(n−1)(n−2)/2]`（p.18）。三维不同量纲，不标准化就被高频维吃掉；等权又要求拆开读——`DIV′` 高而 `CON′` 低＝关联杂但没进话语主干（§2.1 p.11）。论文用这三维对齐 Keller(1993) CBBE 的 awareness 与 image 异构性（§2 p.7，三维引入在同段前一页 p.6），但作者明确 SBS 不是整体品牌权益、且样本依赖（§5）。

本卡扩展（非论文内容）：§3.2 要求共现情感与 SBS 分两列同报、绝不相乘——相乘后的 0 既可能是高 SBS×中性、也可能是零提及，两者动作相反；§4 用 1–20 词阈值复算，绝对值改变而品牌相对排序不变（p.28，作者建议取 5 或 7 词）。据此把定位资产建成版本化本体对象：主张版本号 × 语料 × window 三元组哈希成快照指纹，指纹不同禁止对比，四态判定 `on_position / off_position / visible_negative / invisible` 供 BVS 定位基线与叙事、素材对齐直接消费。

## ② 母婴出海应用案例
### 场景1：新品牌切换后的定位基线版本化
- **业务问题**：改名换标后只知道「声量涨了」，涨的是定位词还是价格词没人答得上；上一版基线是人工周报口径，换分词或换语料后与历史值不可比。
- **预期产出**：季度定位基线快照（语料指纹 + window + 三维 z 值 + 主张必现词命中表），只有同指纹序列才允许连成趋势，跨指纹一律输出 not_comparable。
- **三轨验证**：成本是纯离线重算、不吃投放流量；合规上把「品类第一」这类主张钉到可复现的语料证据；风险是小语料中段排序会随阈值翻转（演示 8 条文档即出现），所以阈值必须进指纹。

### 场景2：叙事与素材对齐审计
- **业务问题**：Listing 主图与 A+ 讲「免手扶」，用户讨论却围着噪音和漏奶——高曝光但偏位，甚至高 SBS 伴随负面共现，只看单一指标会把差评爆点读成品牌走强。
- **预期产出**：四态标签与处置映射——`on_position` 继续投放、`off_position` 改叙事与素材、`visible_negative` 先公关再谈定位、`invisible` 先换语料重测再决定。
- **三轨验证**：成本是复用已有评论语料；合规上负面爆点不必等周报即触发；风险是情感词典粗糙导致极性误判，词典版本必须与快照同库存档。

## ③ 代码模板
```python
"""SBS 三维打分 + 定位陈述版本化 + claim-evidence 快照绑定（机制锚 arXiv:2105.05781 §3–§4）"""
import hashlib
from collections import Counter, deque

BRANDS = ("aurora", "lumis", "nova", "glow")        # 新品牌 / 旧品牌 / 竞品 / 长尾副牌
LEX = {"silent": 1, "comfy": 1, "worth": 1, "soft": 1, "hum": 1, "leak": -1, "broken": -1, "refund": -1, "noisy": -1}  # 演示词典，非论文内容
CORPUS = ("aurora silent night hum soft comfy worth;silent night feed comfy hum aurora soft motor;"      # 8 条演示文档
          "aurora night hum soft silent leak pump;aurora soft silent night comfy leak valve refund;"
          "aurora night lumis pump nova;comfy lumis hand refund nova;nova leak broken pump hand free refund noisy;shh lumis valve glow")
DOCS = [d.split() for d in CORPUS.split(";")]
POSITIONING = {"v2": frozenset({"silent", "night"}), "v3": frozenset({"hand", "free"})}  # 定位版本→必现词，治理层非论文内容


def score(docs, window=5, lex=LEX):
    """§3 p.14 窗口内共现建边（对称化、去自环、边权=共现次数）→ §3.1 p.19 三维 z 标准化等权求和。"""
    adj = {}
    for doc in docs:
        for i, a in enumerate(doc):
            for b in doc[i + 1:i + 1 + window]:       # 「within a range of five words」§3 p.14
                if a != b:                                  # 双向对称化 + 去自环
                    adj.setdefault(a, Counter())[b] += 1
                    adj.setdefault(b, Counter())[a] += 1
    con = {v: 0.0 for v in adj}                       # CON = 介数（§3.1 p.18）；教学实现（Brandes 单源累加；论文归因 Freeman 1979/Wasserman & Faust，非论文算法选型）
    for s in adj:
        pred, sig, dst, q = {}, {s: 1}, {s: 0}, deque([s])
        while q:
            v = q.popleft()
            for w in adj[v]:
                if w not in dst:
                    dst[w], sig[w], pred[w] = dst[v] + 1, 0, []          # 首次到达即入队
                    q.append(w)
                if dst[w] == dst[v] + 1:
                    sig[w] += sig[v]
                    pred[w].append(v)                     # 同距最短路径的前驱集合
        delta = dict.fromkeys(adj, 0.0)
        for w in sorted(dst, key=dst.get, reverse=True):
            for v in pred.get(w, []):
                delta[v] += sig[v] / sig[w] * (1 + delta[w])
            if w != s: con[w] += delta[w]        # 源点自身不计
    tot, n, freq, m = sum(len(d) for d in docs), len(adj), Counter(w for d in docs for w in d), {}
    for b in BRANDS:
        nb = adj.get(b, {})                           # §3.2：SBS 与共现情感分两列同报，绝不相乘
        m[b] = {"prev": freq[b] / tot, "div": len(nb) / (n - 1),       # p.16 f/totW；p.17 d/(n−1)
                "con": con.get(b, 0.0) / 2 / ((n - 1) * (n - 2) / 2),  # p.18 CON′ 分母=其余点对数；/2 = Brandes 每源累加计两次有序对，论文取 Σ_{j<k}
                "polarity": sum(lex.get(w, 0) * k for w, k in nb.items()) / sum(nb.values()) if nb else 0.0,
                "top": [w for w, _ in Counter(nb).most_common(3)]}
    for k in ("prev", "div", "con"):                  # 每维同权，无系数项（§3.1 p.19）
        vals = [m[b][k] for b in BRANDS]
        mu, sd = sum(vals) / len(vals), (sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
        for b in BRANDS:
            m[b][k + "_z"] = (m[b][k] - mu) / sd
    for b in BRANDS:                                      # SBS = 三维 z 值之和（等权，非加权平均）
        m[b]["sbs"] = m[b]["prev_z"] + m[b]["div_z"] + m[b]["con_z"]
    return m


def snapshot(docs, window):
    """SBS 样本依赖（§5）：语料与阈值一起进指纹，指纹不同即禁止直接对比。"""
    return hashlib.sha256(("|".join(" ".join(d) for d in docs) + f"#w{window}").encode()).hexdigest()[:12]


def audit(brand, ver, base, cur):
    """claim-evidence 判定：主张版本 × 基线/当前双指纹 × 必现词是否落在 top 共现邻居。"""
    if base["fp"] != cur["fp"]:
        return "not_comparable"                       # fail-closed：跨快照不产出伪趋势
    if cur["m"][brand]["sbs"] < 0:
        return "invisible"                            # §3.2：SBS<0=低于均值，可能仍被提及（glow 仅 1 次提及即落此分支）
    if cur["m"][brand]["polarity"] < 0:
        return "visible_negative"                     # §3.2：SBS 无正负号，高值可能是负面爆点
    return "on_position" if POSITIONING[ver] <= set(cur["m"][brand]["top"]) else "off_position"


if __name__ == "__main__":
    cur = {"m": score(DOCS), "fp": snapshot(DOCS, 5)}
    print("SBS:", {b: f"{cur['m'][b]['sbs']:+.2f} 情感{cur['m'][b]['polarity']:+.2f}" for b in BRANDS})
    a, l, nv, gw = cur["m"]["aurora"], cur["m"]["lumis"], cur["m"]["nova"], cur["m"]["glow"]
    assert a["prev_z"] > l["prev_z"] and l["con_z"] > a["con_z"] and l["sbs"] > a["sbs"] > nv["sbs"] > gw["sbs"]  # 高频席≠桥接席
    sc = {w: score(DOCS, w) for w in range(1, 21)}                     # §4：阈值 1–20 全量复算
    assert all(sc[w]["aurora"]["sbs"] - sc[w]["glow"]["sbs"] > 0 for w in sc)              # 头尾方向不变
    assert len({tuple(sorted(BRANDS, key=lambda b: -sc[w][b]["sbs"])) for w in sc}) == 2   # 中段排序翻转
    assert len({round(sc[w]["aurora"]["sbs"], 3) for w in sc}) > 3                         # 绝对值随阈值变
    assert {b: audit(b, "v2", cur, cur) for b in BRANDS} == {"aurora": "on_position", "lumis": "off_position", "nova": "visible_negative", "glow": "invisible"}
    assert audit("nova", "v3", cur, cur) == "visible_negative"         # 负面态优先于定位态
    assert audit("aurora", "v2", cur, {"m": score(DOCS[:6]), "fp": snapshot(DOCS[:6], 5)}) == "not_comparable"  # 换语料即禁比
    neg = score(DOCS, 5, {w: -v for w, v in LEX.items()})             # 反转词典：SBS 不动、情感精确反号
    assert all(neg[b]["sbs"] == cur["m"][b]["sbs"] and neg[b]["polarity"] == -cur["m"][b]["polarity"] for b in BRANDS)
    print("[✓] 品牌定位资产版本化测试通过")
```

## ④ 技能关联

- **前置/须被本卡绑定**：[[Skill-FActScore-Claim-Verification-Pipeline]]：该卡把主张拆成原子 claim 再核验证据，本卡把证据单位从单条陈述升到带指纹的语料快照，两者串成 claim → evidence → snapshot 链。
- **前置/可组合**：[[Skill-Knowledge-Base-Version-Control]]：版本与回滚口径由该卡定义，本卡的定位基线沿用同一套版本语义，避免基线只存在于口头。
- **下游消费者**：[[Skill-Brand-Voice-Consistency-Compliance-Scorer]] 与 [[Skill-Visual-Brief-Asset-Version-Control]]：叙事一致性打分以本卡的定位陈述版本为基准、不自行定义「一致」，`off_position` 与 `visible_negative` 的处置则落到素材版本号上。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：设品牌监听与调研外包 ¥60 万/年，本卡用已有评论/论坛语料季度重算，把「定位是否偏位」的确认周期从年度调研压到季度；若提前一季度发现新品牌名切换后旧名仍占话语主干，按投放 ¥300 万/季估 3–5% 叙事错配即 ¥9–15 万/季。该口径为业务假设，须用真实语料与投放结构重算。
- **实施难度**：⭐⭐☆☆☆；建图与三维中心性是标准库量级，成本在语料快照入库与主张版本治理，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；正在做品牌重塑、新类目扩张或跨市场叙事统一的团队优先，纯白牌铺货场景价值有限。
