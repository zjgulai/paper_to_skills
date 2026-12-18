---
title: "Skill: 查询意图分类与动态路由"
doc_type: knowledge
module: 08-知识图谱
topic: query-intent-classification-routing
status: stable
created: 2026-07-17
updated: 2026-10-28
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill Card: 查询意图分类与动态路由 — 置信度要在「做决策的那一层」量

> **依据**：分层意图分类（local classifier per parent）与朴素贝叶斯的通用做法 + 本卡 ③ 的确定性实测（本卡为业务规则型，不引用具体论文；语料与阈值均为测试夹具）。
> **桥梁**：08-知识图谱 ↔ 站内搜索 / 客服 Agent 的检索入口 | **类型**：业务规则型（非论文萃取）
> **反直觉来源**：常见做法是给 query 打一个意图标签，取 softmax 最大值为结果，低于阈值就转人工。
> ③ 跑出来看，**这三步每一步都在错**：
> 门控量错层——「吸奶器 退货 还是 保修 怎么 算」的叶类最大后验只有 **0.4952**（次高 **0.3913**），
> 但父类后验是 **0.8865**（间隔 **0.8314**）。按叶门控会把这单升级转人工，按父门控它本来就能正常路由；
> 两层证据可以互相矛盾——「婴儿车 提篮 安装 关税」的父类后验质量指向 **spec_compat 0.8041**，
> 独立父类分类器却指向 **logistics 0.6064**。矛盾本身就是「这单该问清楚」的信号，静默择一等于抛硬币；
> 置信度不识别词表外输入——「奶嘴 硅胶 材质 适配 贝亲 奶瓶」叶类后验 **0.9840**，
> 但输入 token 覆盖率只有 **0.3913**。越陌生的问法，softmax 反而越自信。
> **③ 实测**：4 条夹具 → `ROUTE after_sales/return_policy`（0.9959）、`ROUTE after_sales/warranty_claim`（0.8865）、
> `CLARIFY HIERARCHY_CONFLICT`（0.8041 vs 0.6064）、`FALLBACK OOV_LOW_COVERAGE`（置信度 0.9840 / 覆盖度 0.3913）。

---

## ① 算法原理

### 问题：把 query 分到「哪个 handler」，不是分到「哪个标签」

意图分类在检索系统里不是终点，而是**分发**：父类决定调哪个 handler（商品检索 / 规格兼容 / 物流 / 售后），
叶类只决定 handler 内部用哪个子模板。这个区别决定了置信度该在哪一层量、阈值该设在哪一层。

### 分层模型：local classifier per parent

对 taxonomy 的每一层各训一个分类器，父类层用父类标签训练，叶类层只在该父类内部比较：

```
P(父类 | q)      = NB_parent(q)          # 用 24 条父类标签训练
P(叶类 | 父类,q) = NB_leaf(q) 归一化到该父类的子集上
路由目的地        = argmax P(父类 | q)
子模板            = argmax P(叶类 | 父类, q)
```

朴素贝叶斯的多项式形式（Laplace 平滑）：

```
P(c | q) ∝ P(c) · ∏_{t∈q} (count(c,t) + α) / (Σ_t' count(c,t') + α|V|)
```

特征用**字符 unigram + bigram**：中文不需要分词器，「退换」「关税」「保修」这类二元组本身就是信号，
bigram 让「拆封 能退」与「拆封 只是包装」在特征空间里分开。

### 三条被实现钉住的结论

**结论 1：父类后验质量 ≥ 其下任一叶类后验，所以门控必须放在父类层。**
父类后验是子集求和 `P(P) = Σ_{l∈P} P(l)`，它包含的叶类比单个 top-1 叶类多，所以聚合只会增加证据。
③ 断言 F 就是在验这条结构不变式。后果是：叶级门控**系统性地过度升级**——
「吸奶器 退货 还是 保修 怎么 算」在父类层 0.8865 完全够判「去售后」，
但叶类层 0.4952 会被任何 0.6 的叶阈值挡下。这不是调参问题，是把门装错了位置。

**结论 2：两层证据冲突时不要择一，要澄清。**
父类后验质量（叶类求和）与独立训练的父类分类器是**两个不同的估计器**，它们不一致说明 query 同时踩在两个父类上。
③ 的「婴儿车 提篮 安装 关税」：质量法给 spec_compat 0.8041，独立父类分类器给 logistics 0.6064。
语义上它确实同时问「提篮能不能装」和「关税多少」。此时输出 `CLARIFY` + 二选一话术，
比任何一个 `ROUTE` 都便宜——错分的代价是整条链路返工，澄清的代价是一句话。

**结论 3：softmax 置信度不是「我见过这种问法」的度量。**
Laplace 平滑让未登录词对所有类别贡献相同的常数，因此**词表外 token 几乎不改变后验的相对形状**。
③ 的「奶嘴 硅胶 材质 适配 贝亲 奶瓶」里 6 个内容词有 4 个不在训练词表，覆盖率 0.3913，
叶类后验却有 0.9840。必须单独算覆盖率 `|{t ∈ q : t ∈ V}| / |q|` 并设硬下限，
否则最该转人工的那类 query 恰恰最不会触发转人工。

### 关键假设与边界

1. taxonomy 是**稳定**的：父类 = handler 边界。taxonomy 一变，父类分类器要重训，因为父类标签变了。
2. 训练语料里同一品类词必须**跨父类均衡出现**（③ 的语料里「婴儿车」「纸尿裤」各出现在 4 个父类中），
   否则分类器学到的是「品类」而不是「意图」——问「纸尿裤」永远只能得到同一个答案。
3. 24 条语料只够演示结构，**不足以支撑任何准确率声明**；真实上线需要数千条标注 + 按父类分层抽样评估。

---

## ② 母婴出海应用案例

### 场景 A：吸奶器配件兼容问句被路由到商品列表

- **业务问题**：独立站与平台店的搜索框里，「美德乐 丝韵 配件 通用吗」这类问句的扁平向量检索会命中商品标题
  （品牌 + 型号是标题高频词），返回一串吸奶器商品链接。用户问的是**我手上这台机器能不能装这个配件**，
  拿到商品列表后只能自己猜——猜错就下单，装不上再退。这是典型的「检索正确、意图错误」：
  相似度很高，答的不是同一个问题。
- **数据要求**：query 日志 + 两层意图标注（父类 4 个 / 叶类 8 个）；每个父类对应的 handler 与工具
  （`accessory_compat` → 兼容性规则表；`category_browse` → 商品检索）；三态兜底的责任方与 SLA。
- **预期产出（量化）**：③ 中同族问句「奶嘴 硅胶 材质 适配 贝亲 奶瓶」被判 `FALLBACK`（覆盖度 0.3913）而不是硬答
  「去商品列表」；「婴儿车 提篮 安装 关税」被判 `CLARIFY`，前端弹「您是想问安装兼容还是关税」二选一。
- **业务动作**：`ROUTE spec_compat/accessory_compat` 时调兼容性规则表并直接回「适配/不适配」；
  `CLARIFY` 走二选一话术；`FALLBACK` 转人工并**自动进标注池**——兜底路径同时是数据回流路径。

### 场景 B：同一品类词下的退货与关税分流

- **业务问题**：客服入口里「纸尿裤 拆封 能退 吗」和「纸尿裤 关税 多少」在字面上都是「纸尿裤 + 一个短词」，
  扁平检索会把两条都送进纸尿裤商品详情页。前者该走 `after_sales/return_policy`，后者该走 `logistics/customs_tax`；
  错分的结果是把退货政策答成税费、把税费答成退货政策，而两种回答读起来都「像那么回事」。
  这类错误不会报错，只会让用户按错的规则行动。
- **数据要求**：**同一品类词必须跨父类出现在训练语料里**（③ 的语料中「婴儿车」「纸尿裤」各覆盖 4 个父类），
  否则分类器会把品类词当成意图证据；还需要每个父类的 handler 边界文档，用来判断 taxonomy 是否该拆。
- **预期产出（量化）**：两条 query 分别 `ROUTE after_sales/return_policy`（父类后验 0.9959）
  与 `ROUTE logistics/customs_tax`（父类后验 0.9947），互不串台。
- **业务动作**：售后类查询直接回政策条款并附自助入口；物流类查询调时效/税费表。
  两条链路的 SLA 不同（售后可异步、时效必须实时），所以分错不只是答错，还会拖错 SLA。

---

## ③ 代码模板

```python
"""查询意图分类与动态路由（母婴跨境）——分层分类 + 置信度兜底。

三条被本模板实测钉住的事实：
1) 路由置信度必须在「做决策的那一层」量。同一 query 父类后验 0.8865，
   但叶类最大后验只有 0.4952（次高 0.3913）——按叶门控会误升级，按父门控可正常路由。
2) 父类后验质量与独立父类分类器可以冲突（0.8041 vs 0.6064），冲突本身是歧义信号。
3) softmax 置信度不识别词表外输入：覆盖度 0.3913 的 query 仍有 0.9840 的叶后验。
"""

import math
from collections import Counter, defaultdict

# ---------- 两层意图 taxonomy：父类 = 路由目的地，叶类 = 子模板 ----------
TAXONOMY = {
    "product_search": ["category_browse", "brand_sku_lookup"],
    "spec_compat": ["age_stage", "accessory_compat"],
    "logistics": ["delivery_eta", "customs_tax"],
    "after_sales": ["return_policy", "warranty_claim"],
}

# ---------- 标注语料：3 条/叶类，24 条（真实上线需数千条，此处仅演示结构） ----------
TRAIN = [
    ("吸奶器 双边 静音 推荐", "product_search", "category_browse"),
    ("纸尿裤 哪个牌子 好用", "product_search", "category_browse"),
    ("婴儿车 轻便 折叠 怎么选", "product_search", "category_browse"),
    ("美德乐 丝韵 型号 有货吗", "product_search", "brand_sku_lookup"),
    ("帮宝适 一级帮 是什么 型号", "product_search", "brand_sku_lookup"),
    ("好孩子 婴儿车 型号 查询", "product_search", "brand_sku_lookup"),
    ("奶粉 适合 几个月 宝宝", "spec_compat", "age_stage"),
    ("吸奶器 适合 月龄 多大", "spec_compat", "age_stage"),
    ("纸尿裤 尺码 体重 对照", "spec_compat", "age_stage"),
    ("奶嘴 适配 哪款 奶瓶", "spec_compat", "accessory_compat"),
    ("吸奶器 配件 通用吗", "spec_compat", "accessory_compat"),
    ("婴儿车 提篮 能否 安装", "spec_compat", "accessory_compat"),
    ("奶粉 发货 几天 到", "logistics", "delivery_eta"),
    ("纸尿裤 快递 时效 多久", "logistics", "delivery_eta"),
    ("婴儿车 配送 到 美国 几天", "logistics", "delivery_eta"),
    ("奶粉 清关 要 交税 吗", "logistics", "customs_tax"),
    ("纸尿裤 关税 多少", "logistics", "customs_tax"),
    ("婴儿车 进口 税 怎么算", "logistics", "customs_tax"),
    ("吸奶器 退换 政策", "after_sales", "return_policy"),
    ("纸尿裤 拆封 能退 吗", "after_sales", "return_policy"),
    ("婴儿车 退货 运费 谁出", "after_sales", "return_policy"),
    ("吸奶器 保修 多久", "after_sales", "warranty_claim"),
    ("婴儿车 坏了 保修 申请", "after_sales", "warranty_claim"),
    ("奶粉 漏罐 理赔 流程", "after_sales", "warranty_claim"),
]

LEAF_TO_PARENT = {leaf: parent for parent, leaves in TAXONOMY.items() for leaf in leaves}

# 路由阈值：父类门控宽于叶类，因为它承载的是「去哪个 handler」这一个决策
PARENT_MIN = 0.60         # 父类后验下限
PARENT_MARGIN_MIN = 0.30  # 父类 top1-top2 间隔下限
COVERAGE_MIN = 0.50       # 输入 token 在训练词表中的覆盖率下限
SUBINTENT_MIN = 0.40      # 选定父类内，叶类低于它就不猜子意图，交给 handler 追问


def tokenize(text):
    """字符 unigram + bigram：中文不需要分词器，bigram 足以承载「退换/关税」这类词组信号。"""
    chars = [c for c in text if c.strip()]
    uni = [f"u:{c}" for c in chars]
    bi = [f"b:{chars[i]}{chars[i + 1]}" for i in range(len(chars) - 1)]
    return uni + bi


class NaiveBayes:
    """多项式朴素贝叶斯，Laplace 平滑。"""

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.counts = defaultdict(Counter)
        self.doc_counts = Counter()
        self.vocab = set()
        self.n_docs = 0

    def fit(self, rows):
        for toks, label in rows:
            self.n_docs += 1
            self.doc_counts[label] += 1
            self.counts[label].update(toks)
            self.vocab.update(toks)
        self.labels = sorted(self.doc_counts)
        self.total = {l: sum(self.counts[l].values()) for l in self.labels}
        return self

    def posterior(self, toks):
        v = len(self.vocab)
        logp = {}
        for label in self.labels:
            lp = math.log(self.doc_counts[label] / self.n_docs)
            denom = self.total[label] + self.alpha * v
            for t in toks:
                lp += math.log((self.counts[label][t] + self.alpha) / denom)
            logp[label] = lp
        peak = max(logp.values())
        norm = sum(math.exp(v - peak) for v in logp.values())
        return {label: math.exp(v - peak) / norm for label, v in logp.items()}


LEAF_NB = NaiveBayes().fit([(tokenize(q), leaf) for q, _, leaf in TRAIN])
PARENT_NB = NaiveBayes().fit([(tokenize(q), parent) for q, parent, _ in TRAIN])


def route(query):
    """返回路由决策；三个出口：ROUTE / CLARIFY / FALLBACK，每个都带下一步动作。"""
    toks = tokenize(query)
    leaf_post = LEAF_NB.posterior(toks)
    parent_post = PARENT_NB.posterior(toks)

    parent_mass = defaultdict(float)
    for leaf, p in leaf_post.items():
        parent_mass[LEAF_TO_PARENT[leaf]] += p
    ranked = sorted(parent_mass.items(), key=lambda kv: -kv[1])
    parent, mass = ranked[0]
    margin = mass - ranked[1][1]
    coverage = sum(1 for t in toks if t in LEAF_NB.vocab) / len(toks)
    parent_nb_top = max(parent_post, key=parent_post.get)
    leaf_ranked = sorted(((l, p) for l, p in leaf_post.items() if LEAF_TO_PARENT[l] == parent),
                         key=lambda kv: -kv[1])
    decision = {"parent": parent, "parent_mass": round(mass, 4), "margin": round(margin, 4),
                "coverage": round(coverage, 4), "leaf_posterior": round(leaf_ranked[0][1], 4)}

    if coverage < COVERAGE_MIN:                      # 词表外：置信度高也不能信
        return {**decision, "verdict": "FALLBACK", "intent": None,
                "reason": "OOV_LOW_COVERAGE", "next_action": "转人工/触发澄清话术"}
    if parent_nb_top != parent:                      # 两层证据冲突：不静默择一
        return {**decision, "verdict": "CLARIFY", "intent": None,
                "reason": "HIERARCHY_CONFLICT",
                "next_action": f"向用户二选一：{parent} vs {parent_nb_top}"}
    if mass < PARENT_MIN or margin < PARENT_MARGIN_MIN:
        return {**decision, "verdict": "CLARIFY", "intent": None,
                "reason": "PARENT_AMBIGUOUS", "next_action": "回问一句补齐品类/场景"}
    leaf, leaf_p = leaf_ranked[0]
    if leaf_p < SUBINTENT_MIN:                       # handler 已定，子模板不猜
        return {**decision, "verdict": "ROUTE", "intent": None,
                "reason": "SUBINTENT_UNRESOLVED", "next_action": f"{parent} handler 内追问"}
    return {**decision, "verdict": "ROUTE", "intent": leaf,
            "reason": "OK", "next_action": f"调用 {parent}/{leaf} 检索或工具"}


def run_demo():
    # 断言 A：正常 query 路由到正确父类 + 叶类
    a = route("纸尿裤 拆封 了 还能 退 吗")
    assert (a["verdict"], a["parent"], a["intent"]) == ("ROUTE", "after_sales", "return_policy"), a

    # 断言 B：清关税费走 logistics，不是 delivery_eta
    b = route("奶粉 到 美国 要 交 关税 吗")
    assert (b["verdict"], b["parent"], b["intent"]) == ("ROUTE", "logistics", "customs_tax"), b

    # 断言 C：叶类置信度不足，但父类足够 —— 路由决策必须按父类量
    c = route("吸奶器 退货 还是 保修 怎么 算")
    assert c["leaf_posterior"] < 0.60, c          # 按叶门控会误升级
    assert c["parent_mass"] > 0.85 and c["margin"] > 0.80, c
    assert (c["verdict"], c["parent"]) == ("ROUTE", "after_sales"), c

    # 断言 D：父类后验质量与独立父类分类器冲突 → CLARIFY，而不是静默择一
    d = route("婴儿车 提篮 安装 关税")
    assert d["verdict"] == "CLARIFY" and d["reason"] == "HIERARCHY_CONFLICT", d
    assert d["parent"] == "spec_compat" and d["parent_mass"] > 0.80, d

    # 断言 E：词表外输入仍有高置信度 —— 必须靠覆盖率兜底，不能靠 softmax
    e = route("奶嘴 硅胶 材质 适配 贝亲 奶瓶")
    assert e["leaf_posterior"] > 0.95, e          # 过度自信
    assert e["coverage"] < COVERAGE_MIN, e
    assert e["verdict"] == "FALLBACK" and e["reason"] == "OOV_LOW_COVERAGE", e

    # 断言 F：结构不变式 —— 父类质量 ≥ 其下任一叶类后验（聚合只会增加证据，不会减少）
    for q in ["纸尿裤 拆封 了 还能 退 吗", "吸奶器 退货 还是 保修 怎么 算"]:
        leaf_post = LEAF_NB.posterior(tokenize(q))
        top_leaf = max(leaf_post, key=leaf_post.get)
        mass = sum(p for l, p in leaf_post.items() if LEAF_TO_PARENT[l] == LEAF_TO_PARENT[top_leaf])
        assert mass >= leaf_post[top_leaf] - 1e-12, (q, mass, leaf_post[top_leaf])

    # 断言 G：确定性 —— 同一输入两次调用结果一致
    assert route("奶粉 到 美国 要 交 关税 吗") == route("奶粉 到 美国 要 交 关税 吗")

    for q in ["纸尿裤 拆封 了 还能 退 吗", "吸奶器 退货 还是 保修 怎么 算",
              "婴儿车 提篮 安装 关税", "奶嘴 硅胶 材质 适配 贝亲 奶瓶"]:
        r = route(q)
        print(f"[信息] {q}\n        → {r['verdict']} {r['parent']}/{r['intent']} "
              f"mass={r['parent_mass']} margin={r['margin']} cov={r['coverage']} ({r['reason']})")
    print("[✓] Skill-Query-Intent-Classification-Routing 测试通过")


if __name__ == "__main__":
    run_demo()
```

**实测输出**（`python3 -B -I`，exit 0）：

```
[信息] 纸尿裤 拆封 了 还能 退 吗
        → ROUTE after_sales/return_policy mass=0.9959 margin=0.9932 cov=0.7895 (OK)
[信息] 吸奶器 退货 还是 保修 怎么 算
        → ROUTE after_sales/warranty_claim mass=0.8865 margin=0.8314 cov=0.7826 (OK)
[信息] 婴儿车 提篮 安装 关税
        → CLARIFY spec_compat/None mass=0.8041 margin=0.6301 cov=0.8824 (HIERARCHY_CONFLICT)
[信息] 奶嘴 硅胶 材质 适配 贝亲 奶瓶
        → FALLBACK spec_compat/None mass=0.9904 margin=0.9855 cov=0.3913 (OOV_LOW_COVERAGE)
[✓] Skill-Query-Intent-Classification-Routing 测试通过
```

**落地要点**（三条，与「打标签 + 阈值」的常规做法相反）：
1. **门控装在做决策的那一层**。handler 由父类定，就把阈值装在父类；叶类阈值只用来判断「handler 内部要不要追问」，
   不参与升级决策。否则会稳定地把「其实能自动处理」的单子转给人工。
2. **两层证据冲突要显式化**。父类后验质量与独立父类分类器是两种估计，冲突时输出 `CLARIFY` 而不是取其一。
   这条规则的价值不在准确率，在于把「猜错」变成「问一句」。
3. **覆盖率门必须独立于 softmax**。词表外输入不改变后验形状，却在真实流量里占比最高（新品类、新品牌、口语化问法）。
   覆盖率是唯一能在生成之前挡住它的信号；`FALLBACK` 必须带标注回流，否则兜底池会变成垃圾场。

---

## ④ 技能关联

- 前置：[[Skill-Adaptive-RAG-Query-Routing]]（按查询复杂度决定检索深度；本卡解决的是「先去哪个 handler」，两者串联成一个入口的两级路由）
- 可组合：[[Skill-AgentRouter-KG-Guided]]（本卡的父类可换成 Agent 路由表，用图谱里的实体类型做父类先验，减少小语料下的父类漂移）
- 可组合：[[Skill-Hierarchical-Search-Intent-Classification]]（同族但走 GCN + 对比学习；本卡是它的低成本基线，label hierarchy 正是本卡 taxonomy 的图结构版本）
- 可组合：[[Skill-Hybrid-Search-BM25-Vector]]（父类路由完成后，叶类检索可在词法与向量两路召回间切换，本卡的 `parent` 就是切换开关）
- 可组合：[[Skill-RAG-Reranking-CrossEncoder]]（交叉编码器适合做叶类重排；本卡的 `SUBINTENT_UNRESOLVED` 分支正是把「该重排还是该追问」的决定显式化）
- 可组合：[[Skill-Query2Doc-Query-Expansion]]（扩写应在父类确定后进行，否则扩写会把 query 从一个父类拉到另一个父类，放大 `HIERARCHY_CONFLICT`）
- 延伸：[[Skill-KG-RAG-Structured-Knowledge-Reasoning]]（父类确定后，实体链接可限定在该父类的子图内做，把开放式 KG 检索收窄为结构化查询）

---

## ⑤ 商业价值评估

- **ROI 预估**（算式与口径全列，全部系数为假设）：
  - 口径：站内搜索 + 客服入口合计 **12,000 条/月**（假设）；
  - 现状意图错配率按 **18%** 估 → **2,160 条/月**，其中 **60%** 需二次转接 = **1,296 条/月**；
  - 单条二次转接成本 **¥12**（转接 6 分钟 × ¥60/小时 = ¥6 + 信任/流失分摊 ¥6）；
  - 月期望损失 ≈ 1,296 × 12 = **¥15,552** → 年化 ≈ **¥18.7 万**；
  - 上线分层路由 + 三态兜底后错配率按 **6%** 估 → 二次转接降至 **432 条/月**，月损失 **¥5,184**；
  - 年化节省 ≈ (15,552 − 5,184) × 12 = **¥12.4 万**；
  - 一次性建设：语料标注 3,000 条 × 40 秒 × ¥60/小时 ≈ **¥2,000** + taxonomy 与阈值标定 5 人日 × ¥1,200 = **¥6,000**；
  - 运维：新增标注 200 条/月 × 40 秒 ≈ **¥133/月** → **¥1,600/年**；
  - **净年化 ≈ ¥11.4 万；保守区间 ¥4~12 万**（系数取下限时落在区间低端）。
- **口径说明**：以上全部为**内部估算，不是已测财务数据**；只量「意图错配导致的二次转接成本」这一项。
  不包含转化率提升、退货率下降、客服满意度——这些方向存在但未经 A/B 验证，混进来会虚高。
  也不把「CLARIFY 带来的一轮额外交互」算作纯成本：这类 query 在现状下本来就会转人工，口径上按已含处理。
- **未验证项**：
  - **12,000 / 18% / 6% / ¥12 四个系数均为假设**，未用真实 query 日志与工单回测；
  - ③ 语料仅 **24 条**、夹具仅 **4 条**，**本卡不测、也不主张任何准确率**；结构结论（父类质量 ≥ 叶类后验）是数学性质，与语料规模无关，但阈值 0.60/0.30/0.50/0.40 **全部未定标**；
  - **父类漂移风险未度量**：24 条语料的父类先验极不均匀时，NB 的父类后验会被先验主导，真实数据下的表现未知；
  - **`HIERARCHY_CONFLICT` 的两层估计器不独立**：两者共用同一份语料，冲突率与语料规模强相关，小语料下冲突率会偏高；
  - **覆盖率门只能用训练词表算**：新品牌/新品类上线时覆盖率天然偏低，会集中触发 `FALLBACK`，需要配一个「新词白名单」流程，否则新品冷启动期全部转人工。
- **实施难度**：⭐⭐⭐☆☆（分类器与路由逻辑本身很简单；难在 **taxonomy 治理**——父类必须等于 handler 边界，
  一旦有人按业务组织架构而非 handler 拆父类，路由表就会和代码结构脱节，这是组织问题不是算法问题）
- **优先级**：⭐⭐⭐⭐☆（所有检索入口都要经过这一层；它的错误是**静默**的——答得流畅但答错问题，
  没有它，下游 rerank / 生成做得再好也在为错误的 handler 服务）
- **评估依据**：③ 的确定性实测（`ROUTE` 0.9959 / `ROUTE` 0.8865（叶仅 0.4952）/ `CLARIFY` 0.8041 vs 0.6064 /
  `FALLBACK` 置信度 0.9840 对覆盖度 0.3913）+ 分层意图分类与朴素贝叶斯的通用做法
  + 与同族卡（[[Skill-Adaptive-RAG-Query-Routing]]、[[Skill-Hierarchical-Search-Intent-Classification]]）一致的
  「分层路由 + 非 ROUTE 必须带下一步动作」口径。
