---
title: 文档级关系抽取（DocRE）— 主语不在证据句里时，跨句指派、别名合并与冲突升级缺一不可
doc_type: knowledge
module: 08-知识图谱
topic: docr-document-level-relation-extraction
status: stable
created: 2026-07-17
updated: 2026-10-07
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-045
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-DocRE-Document-Level-Relation-Extraction

> **依据**：商品主数据与属性图谱的**证据入库规则**（跨句主语指派、别名合并、证据聚合、冲突升级、拒判分支）。这是工程规则，不是某篇论文的复现；③ 用**手写夹具 + 正则规则**跑，不调模型、不联网，所以**不引用具体文献号**。
> **桥梁**: 08-知识图谱 ↔ IO-07 商品主数据（主归属）↔ CO-03 搜索召回（受益方）↔ C-031 商品资料管理 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：把句子级抽取的结果**拼接**起来并不等于文档级抽取——关系的主语常常不在写证据的那一句里。而一旦允许跨句指派，精确率先掉后升（③ 实测 P 0.8333 → 0.7000 → 1.0000），代价必须由别名合并 + 聚合规则 + 证据数量闸门 + 冲突升级四件事一起付，缺任一件就会把误挂写进主数据。
> ③ 实测（夹具 7 篇文档 / 32 句 / 金标准 10 条三元组）：句子级召回 **0.5000** vs 文档级 **0.7000**；只有跨句才恢复的三元组 **5** 条；别名合并把实体键 **6 → 4**、可检出冲突 **0 → 1**；同一个候选按三种聚合规则给出**三个不同结论**（mean 0.6800→REJECT / max 0.8000→REVIEW / noisy-OR 0.9776→ACCEPT）；把整句否定关键词改成作用域否定，召回 **0.6000 → 0.9000**。

---

## ① 算法原理

文档级关系抽取（DocRE）处理跨越多个句子的实体关系，需要推理能力。与句子级RE不同，DocRE需要**先把「这条证据属于哪个实体」判清楚，再谈分数**——而判定顺序一旦改变，结论就跟着变。③ 实现的顺序是：

```
1) 别名/指代合并   「它 / 这款 / Avent Natuchill（拼错）」→ 同一节点。这是前置条件，不是精修
2) 主语指派        同句显式主语 → 代词回指 → 文档内顺延；三者都没有 → NOT_COMPARABLE
3) 值解析          数字或单位解析不出来 → UNKNOWN_VALUE，绝不猜一个填上
4) 证据聚合        noisy-OR + 证据数量闸门 k≥2（不是 max，也不是 mean）
5) 冲突与否决      同槽位多值 → CONFLICT_ESCALATED；值级否定 → VETOED_BY_NEGATION；两者都不写库
```

**结论一：句子级拼接确实不等于文档级。** ③ 只换「主语指派方式」这一个变量（两边都用 max 聚合）：句子级 A 档 TP 5 / FP 1 / FN 5，P **0.8333**、R **0.5000**；换成文档级 B 档 TP 7 / FP 3 / FN 3，P **0.7000**、R **0.7000**。把主语指派换成文档级后，多恢复的真三元组是 **2** 条（容量=4oz：主语在第 1 句、数值在第 4 句；调奶器的适用年龄=6个月以上：两句都没有产品名）。而相对句子级基线，最终交付配置一共多写库 **5** 条——另外 **3** 条（Avent 与 BEBELO 的消毒方式=蒸汽、消毒锅的兼容=Avent 自然贴合）要跨句指派**和**聚合规则一起换才成立，见结论三。**注意 B 档精确率反而从 0.8333 掉到 0.7000**：跨句指派把「它比我上一个热水壶好用，那个是玻璃的」这类比较句也挂到了当前商品上，凭空造出 材质=玻璃 的误挂。文档级不是免费的召回，它把误挂从看不见变成看得见。

**结论二：别名/指代合并是前置条件。** 不做合并时 ③ 有 **6** 个实体键（含拼写错误键 `avent natuchill`），合并后只剩 **4** 个规范节点；产出候选从 **8** 条涨到 **15** 条，拒判证据从 **23** 条降到 **3** 条。最关键的是冲突：「材质=硅胶」的两条证据在合并前只剩 1 条能用——没主语的「硅胶奶嘴偏软」被整条拒判，另一条挂在拼写错误键上（1 条证据）；合并后同一节点凑满 2 条 [0.85, 0.85]，才成为一条可写库的三元组。BEBELO 的适用年龄冲突（3 条说 新生儿、1 条官方说明书写 6个月以上）在合并前检出 **0** 个、合并后检出 **1** 个——**不合并时冲突不是不存在，而是不可见**。

**结论三：聚合规则本身改变结论。** 候选「Avent 4oz 的消毒方式=蒸汽」有 3 条证据 [0.8, 0.8, 0.44]：max **0.8000** → REVIEW、mean **0.6800** → REJECT、noisy-OR **0.9776** → ACCEPT，三条规则给出**三个不同判定**。mean 的病是稀释——证据更多反而分更低：「材质=硅胶」2 条 [0.85, 0.85] 的 mean 是 **0.8500**，比有 3 条证据的蒸汽（**0.6800**）还高；noisy-OR 单调不减（0.9775 vs **0.9776**），所以它不会因为「多补了一句较弱的佐证」把已成立的三元组挤下去。max 的病是计数盲——单句 0.85 与两句各 0.85 在它眼里一样，于是一句误挂就能赢。因此交付配置 = noisy-OR + **数量闸门 k≥2**：③ 实测闸门降级 **2** 条，其中真三元组 **1** 条（温度上限=55°C，只有 1 条证据、分数 0.9270）、误挂 **1** 条（材质=玻璃，同样 1 条证据 0.85）——**单句证据分不出真假，所以两条一起送人工**，这是闸门的真实代价：P 0.9091 → **1.0000**，R 1.0000 → **0.9000**。

**结论四：矛盾必须升级，绝不能投票。** BEBELO 的适用年龄槽位里，投票制会按票数直接写下 新生儿（**3** 条证据、noisy-OR **0.9973**），而那条唯一说 6个月以上 的证据来自官方说明书（0.8944）——票数多少都不构成理由。交付配置把该槽位 **2** 个候选值全部判 CONFLICT_ESCALATED，**一条都不写**，转人工。否定同理要区分作用域：「可以蒸，但不能超过 3 分钟」里 不能 管的是**时长**不是**方式**，③ 的作用域否定后两条都成立——消毒方式=蒸汽 ACCEPT（**0.9664**）、时长上限=3分钟 ACCEPT（**0.9936**）；而「官方说明书写的是 6 个月以上才建议使用，新生儿不适合」只否掉 新生儿 这一个值（VETOED_BY_NEGATION **1** 条），同句的 6个月以上 仍成立 ACCEPT（**0.9852**）。把否定退回整句关键词（句中出现 不能/不适合 就把整句证据作废），③ 实测丢 **3** 条三元组，召回 **0.9000 → 0.6000**。

**结论五：该拒判就拒判。** 单句、没有可解析主语的评论（「这个也能蒸。」代词无先行词）判 **NOT_COMPARABLE** 不写库，③ 实测 **2** 条；「净含量 大概十二 盎司左右」有触发词但数值解析失败，判 **UNKNOWN_VALUE**（**1** 条）而不是填一个猜出来的盎司数。这两个分支是属性图谱的防线：**宁可留空并驱动补录，也不要一条看着正常的假属性**。

关键假设与边界：③ 的抽取器是 schema 驱动的正则规则，**没有模型**，所以 0.5000 / 0.7000 / 0.9000 这些数字是「文档级四件事」在这份 32 句夹具上的**效应量**，不是任何抽取器在真实评论语料上的准确率；换语料必须重测。分数带（ACCEPT≥0.85、REVIEW≥0.70）与 k≥2 都是**口径参数**不是事实，改它们要按 C-040 登记版本。另外两件事文档级同样做不到：① 全文从头到尾没出现过产品名、代词也没有先行词的评论（③ 夹具里 **2** 条，判 NOT_COMPARABLE）；② 主语出现在证据**之后**的句子——本夹具没有覆盖这种排句，顺延策略遇到它一定会漏，真实语料要先测这种排句的占比再决定要不要做双向遍历。

---

## ② 母婴出海应用案例

### 场景 A：评论回填商品主数据，属性图谱的「容量 / 材质 / 消毒方式」补不上去

- **痛点**：运营给 4oz 奶瓶补属性时，「容量 4oz 一次一瓶刚刚好」「硅胶奶嘴偏软」「这只也能蒸汽消毒」这三句都没有产品名——句子级抽取要么整句丢，要么要求产品名和属性凑在同一句里才认。结果主数据里 容量、材质、消毒方式 三个槽位长期空白，而搜索侧 CO-03 想按「可蒸汽消毒」筛奶瓶时筛不出来。更麻烦的是同一件商品在评论里有多种写法（Avent 自然贴合 4oz / SCF036 / 它 / 拼错的 Avent Natuchill），属性被拆到多个节点上，谁都凑不满 2 条证据。
- **数据要求**：商品别名表（含拼写变体）+ 代词表、评论分句、每句的规则命中与置信度、属性槽位定义（值域 + 单位），以及一条**证据数量下限**的口径（本模板 k≥2）。
- **量化产出（全部是 ③ 实测）**：合并前实体键 **6** 个 → 合并后 **4** 个规范节点；候选从 **8** 条 → **15** 条、拒判证据 **23** 条 → **3** 条；只换主语指派多恢复 **2** 条真三元组、相对句子级基线一共多写库 **5** 条（其中 **3** 条还要换聚合规则才成立）；交付配置相对朴素配置 **P 0.8333 → 1.0000、R 0.5000 → 0.9000**（金标准 10 条）。同时必须承认：数量闸门降级的 **2** 条里 **1** 条是真的（温度上限=55°C）、**1** 条是误挂（材质=玻璃）——闸门把两者一起送人工，不是把它们分开了。
- **业务价值**：主数据补齐从「运营逐条翻评论」变成「ACCEPT 直接写库 + 其余进人工队列」，且每一条都带证据句号可回指（如 时长上限=3分钟 的证据是 D2#1、D2#2）。工时金额未验证，见 ⑤。

### 场景 B：评论口径与官方说明书冲突（适用年龄），必须升级不能投票

- **痛点**：一条玻璃奶瓶的评论链里 3 句都说「适合新生儿」，官方说明书写的是「6 个月以上才建议使用」。多数投票或按分数取高都会把「适合新生儿」写进主数据——这是母婴品类里后果最重的一类错值（早产儿/新生儿用品的适用年龄会直接出现在 listing 宣称里，触达合规面）。另一类更隐蔽的错是作用域：「可以蒸，但不能超过 3 分钟」被否定关键词整句作废后，蒸汽消毒这个真实卖点从图谱里消失；「6 个月以上才建议使用，新生儿不适合」若按整句丢弃，连正确的那半句也一起丢了。
- **数据要求**：同一节点的证据集合（含来源标注：评论 / 说明书 / 客服转述）、值级否定判定（按子句而不是按整句）、冲突槽位的人工升级出口，以及「谁可否决谁」的责任口径（说明书优先于评论属业务规则，不由分数决定）。
- **量化产出（全部是 ③ 实测）**：冲突检出 **0** 个（不合并）→ **1** 个（合并后），该槽位 **2** 个候选值全部判 CONFLICT_ESCALATED、写库 **0** 条；值级否决 **1** 条（只否掉 新生儿，同句 6个月以上 以 0.9852 成立）；作用域否定保住 消毒方式=蒸汽 **0.9664** 与 时长上限=3分钟 **0.9936**；把否定改成整句关键词则丢 **3** 条三元组、召回 **0.9000 → 0.6000**；无主语句 **2** 条判 NOT_COMPARABLE、单位解析失败 **1** 条判 UNKNOWN_VALUE。
- **业务价值**：把「有争议的适用年龄」显式挡在写库动作之外，冲突本身成为可派活的工单（谁补证据、判给哪个市场），而不是被票数淹没成一个看起来正常的值。

---

## ③ 代码模板

```python
"""DocRE 文档级关系抽取 —— schema 驱动 + 正则的文档级三元组抽取夹具。

业务规则型（非论文萃取）：只用规则复现「文档级」这件事的四个工程后果，
不调用任何模型、不联网、不使用 hash()。
"""

import re

# ------------------------------------------------------------------ 别名 / 实体
ALIAS_TO_ENTITY = {
    "avent 自然贴合 4oz": "avent-4oz",
    "avent natuchill": "avent-4oz",          # 评论里的拼写错误
    "scf036": "avent-4oz",
    "bebelo 宽口玻璃奶瓶": "bebelo-glass",
    "bebelo 宽口": "bebelo-glass",
    "babycare 恒温调奶器": "babycare-kettle",
    "babycare 调奶器": "babycare-kettle",
    "小白熊": "babybear-steamer",
    "medela 配件收纳袋": "medela-pouch",
}
PRONOUNS = ["它", "这个", "这款", "这只", "该产品", "该型号", "这台", "this bottle"]

_ALIASES = sorted(ALIAS_TO_ENTITY, key=lambda s: (-len(s), s))
_ALIAS_RE = re.compile("|".join(re.escape(a) for a in _ALIASES))
_PRON_RE = re.compile("|".join(re.escape(p) for p in PRONOUNS))

# ------------------------------------------------------------------ 置信度模型
RULE_PRIOR = {
    "age_pos": 0.86, "age_neg": 0.84, "steri_pos": 0.80, "steri_neg": 0.78,
    "dur_max": 0.90, "cap": 0.88, "mat": 0.85, "compat": 0.75, "temp_max": 0.90,
}
HEDGE = {"客服说": 0.55, "大概": 0.70, "应该": 0.65, "可能": 0.60, "好像": 0.50}
STRONG = {"说明书": 1.02, "标注": 1.03, "官方": 1.04, "实测": 1.05}

ACCEPT_AT = 0.85                 # 分数带：口径参数，不是事实
REVIEW_AT = 0.70
MIN_EVIDENCE_FOR_ACCEPT = 2      # 证据数量闸门
UNKNOWN_VALUE = "UNKNOWN_VALUE"

CLAUSE_SPLIT = re.compile(r"[，,;；。.!！?？]|(?:但是|不过|然而|但|而)")

AGE = r"(新生儿|早产儿|6 ?个月以上|3 ?个月以上|6 ?个月以内)"
AGE_NEG = r"(不适合|不适用|不推荐|不建议|勿用于)"
STERI_VALUE = [("微波", r"微波炉?(?:消毒|加热)?|微波"),
               ("蒸汽", r"蒸汽消毒|高温消毒|蒸"),
               ("煮沸", r"煮沸")]
NEG_STERI = r"(?:不能|不可|不可以|请勿|不适合|不适用于|不用)\s*(微波炉?|微波|蒸汽?|蒸|煮沸)"
DUR = r"(?:不能?超过|不超过|最多|至多)\s*(\d+)\s*分钟"
CAP_FULL = r"(?:容量|净含量|规格)\D{0,4}(\d+(?:\.\d+)?)\s*(oz|ml|盎司|毫升)"
CAP_NUM = r"(\d+(?:\.\d+)?)\s*(oz|ml|盎司|毫升)"
CAP_TRIGGER = r"(?:容量|净含量|规格)"
MAT = r"(PPSU|PP|硅胶|玻璃|塑料)\s*(?:奶嘴|瓶身|材质|的)"
COMPAT = r"适配\s*(Avent 自然贴合|BEBELO 标准口径|小白熊)"
TEMP = r"(?:最高温度|温度上限)\D{0,3}(\d+)\s*(?:℃|°C|°c|度)"


def clause_split(sent):
    parts = [p.strip() for p in CLAUSE_SPLIT.split(sent) if p and p.strip()]
    return parts or [sent.strip()]


def conf_of(rule, clause):
    hedge = min((v for k, v in HEDGE.items() if k in clause), default=1.0)
    strong = max((v for k, v in STRONG.items() if k in clause), default=1.0)
    return round(min(0.97, RULE_PRIOR[rule] * hedge * strong), 4)


def _steri_facts(clause):
    negged = set()
    for m in re.finditer(NEG_STERI, clause):
        tok = m.group(1)
        negged.add("微波" if tok.startswith("微波") else "煮沸" if tok == "煮沸" else "蒸汽")
    out = []
    for val, pat in STERI_VALUE:
        if re.search(pat, clause):
            pol = "neg" if val in negged else "pos"
            out.append(("消毒方式", val, pol, "steri_neg" if pol == "neg" else "steri_pos"))
    return out


def _slot_facts(clause):
    """一个子句 → [(关系, 值, 极性, 规则)]。纯规则命中，逐条可解释。"""
    out = []
    for m in re.finditer(AGE, clause):
        neg = bool(re.search(AGE_NEG, clause))
        out.append(("适用年龄", m.group(1).replace(" ", ""), "neg" if neg else "pos",
                    "age_neg" if neg else "age_pos"))
    out.extend(_steri_facts(clause))
    m = re.search(DUR, clause)
    if m:
        out.append(("时长上限", "%s分钟" % m.group(1), "pos", "dur_max"))
    m = re.search(CAP_FULL, clause)
    if m:
        unit = "oz" if m.group(2) in ("oz", "盎司") else "ml"
        out.append(("容量", "%s%s" % (m.group(1), unit), "pos", "cap"))
    elif re.search(CAP_TRIGGER, clause):
        out.append(("容量", UNKNOWN_VALUE, "unknown", "cap"))
    for m in re.finditer(MAT, clause):
        out.append(("材质", m.group(1), "pos", "mat"))
    m = re.search(COMPAT, clause)
    if m:
        out.append(("兼容", m.group(1), "pos", "compat"))
    m = re.search(TEMP, clause)
    if m:
        out.append(("温度上限", "%s°C" % m.group(1), "pos", "temp_max"))
    return out


def explicit_mention(sent):
    m = _ALIAS_RE.search(sent.lower())
    return m.group(0) if m else None


def sentence_findings(sent):
    """逐子句抽取：否定只作用于所在子句（作用域内否定）。"""
    mention = explicit_mention(sent)
    neg_in_sent = bool(re.search(r"(不能|不可|请勿|不适合|不适用|不推荐)", sent))
    rows = []
    for ci, clause in enumerate(clause_split(sent)):
        for rel, val, pol, rule in _slot_facts(clause):
            rows.append({"relation": rel, "value": val, "polarity": pol,
                         "conf": conf_of(rule, clause), "clause": ci,
                         "mention": mention, "sent_neg": neg_in_sent})
    return rows


# ------------------------------------------------------------------ 夹具语料
DOCS = {
    "D1": [
        "Avent 自然贴合 4oz 奶瓶（SCF036）我用了两个月，整体满意。",
        "Avent 自然贴合 4oz 这只最适合新生儿，母乳瓶喂过渡很顺。",
        "月子里就在用，新生儿期也没呛奶。",
        "容量 4oz 一次一瓶刚刚好。",
        "容量刚好 4oz，带出门正好一顿奶。",
        "硅胶奶嘴偏软，孩子接受度高。",
        "Avent Natuchill 这套的奶嘴也是硅胶的，很软。",
        "这只也能蒸汽消毒，不用额外买消毒锅。",
        "Avent 自然贴合 平时丢蒸汽消毒锅里也能蒸。",
        "客服说这个应该也能微波消毒吧。",
        "客服说这个应该也能高温消毒吧。",
    ],
    "D2": [
        "BEBELO 宽口玻璃奶瓶 日常清洗很方便。",
        "可以蒸，但不能超过 3 分钟，奶嘴会变形。",
        "BEBELO 宽口玻璃奶瓶 官方建议每次蒸汽消毒不超过 3 分钟。",
        "BEBELO 宽口的盖子是 PPSU 材质的，比较耐摔。",
        "PPSU 的盖子耐热，瓶身别拿去烤。",
    ],
    "D3": [
        "Babycare 恒温调奶器 冲夜奶省事。",
        "Babycare 调奶器 说明书标注温度上限 55℃。",
        "它比我上一个热水壶好用多了，那个是玻璃的，一摔就碎。",
        "它适合新生儿，夜里直接接水冲。",
        "官方说明书写的是 6 个月以上才建议使用，新生儿不适合。",
        "换算下来这台 6 个月以上才有必要买。",
    ],
    "D4": [
        "BEBELO 宽口玻璃奶瓶 适合新生儿，手感沉稳。",
        "它也适合新生儿，夜奶时热得快。",
        "这款是新生儿首选。",
        "官方说明书写的是 6 个月以上才建议使用。",
    ],
    "D5": [
        "小白熊 消毒锅 ZTD-01 一次能放 6 个奶瓶。",
        "小白熊 配的架正好适配 Avent 自然贴合。",
        "换架子以后也适配 Avent 自然贴合。",
        "净含量 大概十二 盎司左右。",
    ],
    "D6": [
        "很好用，推荐购买，物流也快，蒸一下就能用。",
    ],
    "D7": [
        "这个也能蒸。",
    ],
}


# ------------------------------------------------------------------ 主语指派
def assign_subjects(docs, mode, merge_aliases=True):
    """mode='sentence' 主语必须与证据同句；mode='doc' 允许回指与文档内顺延。"""
    found, refused = [], []
    for doc in sorted(docs):
        active = None
        for si, sent in enumerate(docs[doc]):
            m = explicit_mention(sent)
            if m is not None:
                active = ALIAS_TO_ENTITY[m] if merge_aliases else m
            for f in sentence_findings(sent):
                ent = None
                if m is not None:
                    ent = active
                elif mode == "doc" and merge_aliases and active is not None:
                    ent = active
                if ent is None:
                    refused.append({"doc": doc, "sent": si, "ev": "%s#%d" % (doc, si),
                                    "relation": f["relation"], "value": f["value"],
                                    "why": "UNKNOWN_VALUE" if f["polarity"] == "unknown"
                                    else "NOT_COMPARABLE"})
                    continue
                if f["polarity"] == "unknown":
                    refused.append({"doc": doc, "sent": si, "ev": "%s#%d" % (doc, si),
                                    "relation": f["relation"], "value": UNKNOWN_VALUE,
                                    "why": "UNKNOWN_VALUE"})
                    continue
                found.append(dict(f, entity=ent, ev="%s#%d" % (doc, si), doc=doc, sent=si))
    return found, refused


# ------------------------------------------------------------------ 聚合
def agg_max(scores):
    return round(max(scores), 4)


def agg_mean(scores):
    return round(sum(scores) / len(scores), 4)


def agg_noisy_or(scores):
    p = 1.0
    for s in scores:
        p *= (1.0 - s)
    return round(1.0 - p, 6)


AGG = {"max": agg_max, "mean": agg_mean, "noisy_or": agg_noisy_or}


def band(score):
    return "ACCEPT" if score >= ACCEPT_AT else ("REVIEW" if score >= REVIEW_AT else "REJECT")


# ------------------------------------------------------------------ 裁决
def adjudicate(found, agg="noisy_or", gate=False, conflict_check=True, scoped_negation=True):
    cand, negs = {}, {}
    for f in found:
        key = (f["entity"], f["relation"], f["value"])
        if f["polarity"] == "neg":
            if scoped_negation:
                negs.setdefault(key, []).append(f)
            continue
        if not scoped_negation and f["sent_neg"]:
            continue          # 朴素否定：句中出现否定词 → 整句证据作废
        cand.setdefault(key, []).append(f)
    by_slot = {}
    for (ent, rel, val), evs in cand.items():
        by_slot.setdefault((ent, rel), {})[val] = evs
    rows, conflicts = [], []
    for (ent, rel), vals in sorted(by_slot.items()):
        scored = {}
        for val, evs in vals.items():
            scores = sorted((e["conf"] for e in evs), reverse=True)
            s = round(AGG[agg](scores), 4)
            v = band(s)
            if gate and v == "ACCEPT" and len(evs) < MIN_EVIDENCE_FOR_ACCEPT:
                v = "REVIEW_SINGLE_SOURCE"
            if (ent, rel, val) in negs:
                v = "VETOED_BY_NEGATION"
            scored[val] = (s, v, len(evs), [e["ev"] for e in evs], scores)
        live = {v: t for v, t in scored.items() if t[1].startswith(("ACCEPT", "REVIEW"))}
        if conflict_check and len(live) > 1:
            conflicts.append({"entity": ent, "relation": rel,
                              "values": {v: scored[v][:3] for v in sorted(scored)}})
            for v in live:
                scored[v] = (scored[v][0], "CONFLICT_ESCALATED", scored[v][2],
                             scored[v][3], scored[v][4])
        for val, (s, v, k, evs, scores) in sorted(scored.items()):
            rows.append({"entity": ent, "relation": rel, "value": val, "score": s,
                         "verdict": v, "n_evidence": k, "evidence": evs, "scores": scores})
    return rows, conflicts


def accepted(rows):
    return {(r["entity"], r["relation"], r["value"]) for r in rows if r["verdict"] == "ACCEPT"}


GOLD = {
    ("avent-4oz", "适用年龄", "新生儿"),
    ("avent-4oz", "容量", "4oz"),
    ("avent-4oz", "材质", "硅胶"),
    ("avent-4oz", "消毒方式", "蒸汽"),
    ("bebelo-glass", "消毒方式", "蒸汽"),
    ("bebelo-glass", "时长上限", "3分钟"),
    ("bebelo-glass", "材质", "PPSU"),
    ("babycare-kettle", "温度上限", "55°C"),
    ("babycare-kettle", "适用年龄", "6个月以上"),
    ("babybear-steamer", "兼容", "Avent 自然贴合"),
}


def prf(pred, gold=GOLD):
    tp, fp, fn = len(pred & gold), len(pred - gold), len(gold - pred)
    p = round(tp / (tp + fp), 4) if tp + fp else 0.0
    r = round(tp / (tp + fn), 4) if tp + fn else 0.0
    return tp, fp, fn, p, r


def run_pipeline(mode, agg, gate, conflict_check, scoped_negation, merge_aliases=True):
    found, refused = assign_subjects(DOCS, mode, merge_aliases)
    rows, conflicts = adjudicate(found, agg, gate, conflict_check, scoped_negation)
    return rows, conflicts, refused, prf(accepted(rows))


def ev_scores(entity, relation, value):
    found, _ = assign_subjects(DOCS, "doc", True)
    return sorted((f["conf"] for f in found
                   if (f["entity"], f["relation"], f["value"]) == (entity, relation, value)),
                  reverse=True)


def run_demo():
    print("=" * 78)
    print("DocRE 文档级关系抽取 —— 夹具 %d 篇文档 / %d 句 / 金标准 %d 条三元组"
          % (len(DOCS), sum(len(v) for v in DOCS.values()), len(GOLD)))
    print("=" * 78)

    A_rows, _, _, A = run_pipeline("sentence", "max", False, False, False)
    B_rows, _, _, B = run_pipeline("doc", "max", False, False, True)
    C_rows, C_cf, _, C = run_pipeline("doc", "noisy_or", False, True, True)
    D_rows, D_cf, refused, D = run_pipeline("doc", "noisy_or", True, True, True)

    # ---------------- ① 句子级拼接 ≠ 文档级 ----------------
    print("\n【① 主语指派：句子级 vs 文档级（聚合都用 max，隔离单一变量）】")
    print("  A 句子级 + max + 整句否定   TP %d FP %d FN %d  P %.4f R %.4f" % A)
    print("  B 文档级 + max + 作用域否定 TP %d FP %d FN %d  P %.4f R %.4f" % B)
    print("  召回 %.4f → %.4f；精确率 %.4f → %.4f（跨句指派本身会带进误挂）"
          % (A[4], B[4], A[3], B[3]))
    subj_gain = sorted((accepted(B_rows) - accepted(A_rows)) & GOLD)
    print("  只换主语指派（聚合仍用 max）多恢复的三元组 %d 条：%s" % (len(subj_gain), subj_gain))
    assert len(subj_gain) == 2
    cross_only = sorted({(r["entity"], r["relation"], r["value"]) for r in D_rows
                         if r["verdict"] == "ACCEPT"}
                        - {(r["entity"], r["relation"], r["value"]) for r in A_rows
                           if r["verdict"] == "ACCEPT"})
    print("  交付配置中只能靠跨句恢复的三元组 %d 条：" % len(cross_only))
    for t in cross_only:
        print("     %-16s %-6s %s" % t)
    print("  涉及关系类型：%s" % sorted({t[1] for t in cross_only}))
    assert B[4] > A[4] and B[0] > A[0] and B[3] < A[3]
    assert ("avent-4oz", "容量", "4oz") in cross_only
    assert ("babybear-steamer", "兼容", "Avent 自然贴合") in cross_only

    # ---------------- ② 别名/指代合并是前置条件 ----------------
    df_rows, df_cf, df_refused, _ = run_pipeline("doc", "noisy_or", True, True, True,
                                                 merge_aliases=False)
    raw_keys = sorted({r["entity"] for r in df_rows})
    norm_keys = sorted({r["entity"] for r in D_rows})
    print("\n【② 别名/指代合并】")
    print("  合并前实体键 %d 个：%s" % (len(raw_keys), raw_keys))
    print("  合并后规范实体 %d 个：%s" % (len(norm_keys), norm_keys))
    print("  合并前拒判证据 %d 条 / 产出候选 %d 条；合并后拒判 %d 条 / 候选 %d 条"
          % (len(df_refused), len(df_rows), len(refused), len(D_rows)))
    print("  检出冲突：合并前 %d 个 → 合并后 %d 个" % (len(df_cf), len(D_cf)))
    for c in D_cf:
        print("     CONFLICT %s / %s 候选值 %s" % (c["entity"], c["relation"], c["values"]))
    sil = [r for r in D_rows if (r["entity"], r["relation"], r["value"]) == ("avent-4oz", "材质", "硅胶")][0]
    unsil = [r for r in df_rows if r["relation"] == "材质" and r["value"] == "硅胶"]
    print("  「材质=硅胶」：合并前证据只挂在拼写错误键 %s（各 1 条），规范键上 0 条；"
          "合并后同一节点 %d 条证据 %s"
          % (sorted({u["entity"] for u in unsil}), sil["n_evidence"], sil["scores"]))
    assert len(raw_keys) == 6 and len(norm_keys) == 4
    assert len(df_cf) == 0 and len(D_cf) == 1
    assert D_cf[0]["entity"] == "bebelo-glass" and D_cf[0]["relation"] == "适用年龄"
    assert len(unsil) == 1 and sil["n_evidence"] == 2

    # ---------------- ③ 聚合规则改变结论 ----------------
    print("\n【③ 证据聚合：max / mean / noisy-OR（分数带 ACCEPT≥%.2f，REVIEW≥%.2f）】"
          % (ACCEPT_AT, REVIEW_AT))
    steam = ev_scores("avent-4oz", "消毒方式", "蒸汽")
    sili = ev_scores("avent-4oz", "材质", "硅胶")
    temp = ev_scores("babycare-kettle", "温度上限", "55°C")
    for name, sc in [("avent-4oz 消毒方式=蒸汽", steam), ("avent-4oz 材质=硅胶", sili),
                     ("babycare-kettle 温度上限=55°C", temp)]:
        mx, mn, no = agg_max(sc), agg_mean(sc), round(agg_noisy_or(sc), 4)
        gv = "REVIEW_SINGLE_SOURCE" if (band(no) == "ACCEPT" and len(sc) < 2) else band(no)
        print("  %-28s 证据 %d 条 %s" % (name, len(sc), sc))
        print("     max %.4f→%s | mean %.4f→%s | noisy-OR %.4f→%s%s"
              % (mx, band(mx), mn, band(mn), no, gv,
                 "（数量闸门）" if gv != band(no) else ""))
    assert (agg_max(steam), agg_mean(steam), round(agg_noisy_or(steam), 4)) == (0.8, 0.68, 0.9776)
    assert [band(agg_max(steam)), band(agg_mean(steam)), band(agg_noisy_or(steam))] == \
        ["REVIEW", "REJECT", "ACCEPT"]
    assert agg_mean(steam) < agg_mean(sili) and agg_noisy_or(steam) >= agg_noisy_or(sili)
    print("  稀释对照：材质=硅胶 %d 条 mean %.4f / noisy-OR %.4f；消毒=蒸汽 %d 条 "
          "mean %.4f / noisy-OR %.4f → 证据更多反而 mean 更低，noisy-OR 不会倒退"
          % (len(sili), agg_mean(sili), round(agg_noisy_or(sili), 4),
             len(steam), agg_mean(steam), round(agg_noisy_or(steam), 4)))
    print("  闸门实测：温度上限=55°C 只有 %d 条证据（分数 %.4f），按分数应 ACCEPT，"
          "按数量降级 REVIEW_SINGLE_SOURCE" % (len(temp), agg_noisy_or(temp)))
    assert len(temp) == 1

    # ---------------- ④ 矛盾必须升级，不能投票 ----------------
    print("\n【④ 冲突升级 vs 多数投票；否定作用域】")
    slot = {}
    for r in D_rows:
        slot.setdefault((r["entity"], r["relation"]), []).append(r)
    for c in D_cf:
        rs = sorted(slot[(c["entity"], c["relation"])], key=lambda r: (-r["score"], r["value"]))
        vote = max(rs, key=lambda r: (r["n_evidence"], r["score"]))
        print("  冲突槽位 %s / %s：票数最多的是 %s（%d 条证据，分数 %.4f）→ 投票制会直接写库；"
              % (c["entity"], c["relation"], vote["value"], vote["n_evidence"], vote["score"]))
        print("     交付制把该槽位 %d 个候选值全部判 CONFLICT_ESCALATED，一条都不写"
              % len([r for r in rs if r["verdict"] == "CONFLICT_ESCALATED"]))
        assert all(r["verdict"] == "CONFLICT_ESCALATED" for r in rs)
        assert vote["value"] == "新生儿" and vote["n_evidence"] == 3
    d2 = [r for r in D_rows if r["entity"] == "bebelo-glass" and r["relation"] in ("消毒方式", "时长上限")]
    print("  部分否定「可以蒸，但不能超过 3 分钟」的作用域结果：")
    for r in sorted(d2, key=lambda x: (x["relation"], x["value"])):
        print("     %-6s %-8s %-8s 分数 %.4f 证据 %s" % (r["relation"], r["value"],
              r["verdict"], r["score"], r["evidence"]))
    assert any(r["relation"] == "消毒方式" and r["value"] == "蒸汽" and r["verdict"] == "ACCEPT" for r in d2)
    assert any(r["relation"] == "时长上限" and r["value"] == "3分钟" and r["verdict"] == "ACCEPT" for r in d2)
    veto = [r for r in D_rows if r["verdict"] == "VETOED_BY_NEGATION"]
    print("  值级否决：%s" % [(v["entity"], v["relation"], v["value"], v["n_evidence"]) for v in veto])
    kept6 = [r for r in D_rows if (r["entity"], r["relation"], r["value"]) == ("babycare-kettle", "适用年龄", "6个月以上")]
    print("  同一句里被否定的只是「新生儿」，「6 个月以上」仍成立 → %s 分数 %.4f 证据 %s"
          % (kept6[0]["verdict"], kept6[0]["score"], kept6[0]["evidence"]))
    assert len(veto) == 1 and veto[0]["value"] == "新生儿" and veto[0]["entity"] == "babycare-kettle"
    assert kept6[0]["verdict"] == "ACCEPT"
    ns_rows, _, _, NS = run_pipeline("doc", "noisy_or", True, True, scoped_negation=False)
    diff = sorted(accepted(D_rows) - accepted(ns_rows))
    print("  把否定改成整句关键词（朴素做法）：丢 %d 条 %s；R %.4f → %.4f"
          % (len(diff), diff, NS[4], D[4]))
    assert ("babycare-kettle", "适用年龄", "6个月以上") in diff and NS[4] < D[4]

    # ---------------- ⑤ 拒判分支 ----------------
    print("\n【⑤ 拒判分支】")
    nc = [r for r in refused if r["why"] == "NOT_COMPARABLE"]
    uv = [r for r in refused if r["why"] == "UNKNOWN_VALUE"]
    print("  NOT_COMPARABLE（无主语、代词无先行词 → 整条证据不写库）：%d 条" % len(nc))
    for r in nc:
        print("     %s %-6s %s" % (r["ev"], r["relation"], r["value"]))
    print("  UNKNOWN_VALUE（触发词在、数值或单位解析失败 → 不猜值）：%d 条" % len(uv))
    for r in uv:
        print("     %s %-6s %s" % (r["ev"], r["relation"], r["value"]))
    assert len(nc) == 2 and len(uv) == 1
    assert any(r["ev"] == "D7#0" for r in nc) and any(r["ev"] == "D5#3" for r in uv)

    # ---------------- ⑥ 四档配置 ----------------
    print("\n【⑥ 配置对比（REVIEW / CONFLICT / VETOED 都不算写库产出）】")
    print("  A 句子级 + max + 整句否定 + 无冲突检查   TP %d FP %d FN %d  P %.4f R %.4f" % A)
    print("  B 文档级 + max + 作用域否定 + 无冲突检查 TP %d FP %d FN %d  P %.4f R %.4f" % B)
    print("  C 文档级 + noisy-OR + 冲突检查（无闸门） TP %d FP %d FN %d  P %.4f R %.4f" % C)
    print("  D 交付配置 = C + 证据数量闸门            TP %d FP %d FN %d  P %.4f R %.4f" % D)
    agg_gain = sorted(accepted(C_rows) - accepted(B_rows))
    print("  仅因聚合规则由 max 换成 noisy-OR 才成立的三元组 %d 条：%s" % (len(agg_gain), agg_gain))
    assert len(agg_gain) == 3
    gated = sorted(accepted(C_rows) - accepted(D_rows))
    print("  数量闸门降级 %d 条：%s" % (len(gated), gated))
    print("  其中真三元组 %d 条、误挂 %d 条 —— 单句证据无法区分，只能一起送人工"
          % (len(set(gated) & GOLD), len(set(gated) - GOLD)))
    print("  D 的候选构成：ACCEPT %d / REVIEW %d / CONFLICT_ESCALATED %d / VETOED_BY_NEGATION %d"
          % (sum(1 for r in D_rows if r["verdict"] == "ACCEPT"),
             sum(1 for r in D_rows if r["verdict"].startswith("REVIEW")),
             sum(1 for r in D_rows if r["verdict"] == "CONFLICT_ESCALATED"),
             sum(1 for r in D_rows if r["verdict"] == "VETOED_BY_NEGATION")))
    assert D[4] > A[4] and D[3] > A[3] and C[3] < D[3] and C[4] > D[4]

    print("\n口径：ACCEPT → 写商品主数据/属性图谱；REVIEW / REVIEW_SINGLE_SOURCE / "
          "CONFLICT_ESCALATED / VETOED_BY_NEGATION → 人工队列，不写库")
    print("抽取器是正则+规则夹具（无模型、无网络、无 hash()），换语料必须重测以上全部数字。")
    print("[✓] Skill-DocRE-Document-Level-Relation-Extraction 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Entity-Resolution-KG-Dedup]]：不做别名/指代合并，跨句指派只会把误挂送到更显眼的位置——③ 实测合并让候选从 8 条涨到 15 条，同时冲突从 0 个变 1 个
- **延伸**：[[Skill-AutoPKG-Multimodal-Product-Attribute-KG]]：本卡交付的带证据候选三元组，正是属性图谱要吸收的上游输入
- **可组合**：[[Skill-KG-Relation-Completion-CBLiP]]：补全只能建立在已裁决的槽位上；CONFLICT_ESCALATED 的槽位必须先由人工关闭，否则补全会把冲突当成缺失
- **可组合**：[[Skill-MinHash-LSH-Knowledge-Dedup]]：证据要先去重——同一句话被复制三遍会在 noisy-OR 里被当成三条独立证据，把 k≥2 的闸门形同虚设
- **延伸**：[[Skill-Review-Pain-Point-Mining]]：同源评论语料，痛点挖掘管「客户在抱怨什么」，本卡管「抱怨里哪些能当属性证据写库」

---

## ⑤ 商业价值评估

- **ROI 公式（口径全部显式；未验证项单列，不拿夹具数字冒充金额）**：年净收益 ≈ 补录工时差（年处理文档数 × 每篇多补回的三元组数 × 单条人工确认分钟数 × 该岗时薪）+ 错值返工差（年写入错值条数 × 单条返工成本）

- **每一项的口径来源**：
  - 「每篇多补回的三元组数」：③ 夹具给的是相对量——金标准 10 条中朴素配置漏 **5** 条、交付配置漏 **1** 条（差 **4** 条/10 条），换算到真实语料要先测每篇文档的属性主张密度；
  - 「年写入错值条数」与「单条返工成本」：③ 只证明交付配置相对朴素配置把 FP 从 **1** 条降到 **0** 条（P **0.8333 → 1.0000**），并把 适用年龄 这类冲突停在 CONFLICT_ESCALATED（**2** 个候选值不写库）；返工成本 = 改 listing + 广告素材下架 + 可能的市场复审重提，属业务侧口径，本卡未测量；
  - 「单条人工确认分钟数 / 时薪」：需用自有工单实测替换，本卡不给数值承诺。
- **明确未验证**：① 真实母婴评论上该规则抽取器的覆盖率与漏检率（③ 是正则夹具，抽取器自身的能力未被测量，所以 0.5000 / 0.7000 / 0.9000 只是效应量不是准确率）；② 分数带 0.85 / 0.70 与证据数量 k≥2 是否为最优口径（③ 已实测闸门的代价：真三元组与误挂各 **1** 条一起被降级，它不分真假只兜风险）；③ 从 10 条金标准外推任何绝对金额；④ 冲突升级后人工队列的实际关闭时长与关闭率。
- **实施难度**：⭐⭐⭐☆☆（判定顺序与规则都不难写；难在别名表治理、否定作用域的语料覆盖，以及「谁可否决谁」的责任口径落地——说明书优先于评论是业务规则，不由分数决定）
- **优先级**：⭐⭐⭐⭐☆（IO-07 商品主数据是搜索召回 CO-03 与合规宣称的共同上游；错值会同时污染召回与宣称，而冲突槽位一旦被写成值，下游再也看不出这里曾经矛盾）
