---
title: Multilingual Product Spec KG QA — 多语产品规格知识图谱问答
doc_type: knowledge
module: 08-知识图谱
topic: multilingual-product-spec-kg-qa
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2305.09249
expert_seats: [AGT-036]
roadmap_phase: phase4
---

# Skill Card: Multilingual Product Spec KG QA — 多语产品规格知识图谱问答

> **论文**：xPQA: Cross-Lingual Product Question Answering across 12 Languages（**arXiv:2305.09249v1**，cs.CL，2023-05-16，13 页；Amazon Alexa AI + UW + Cambridge；ACL 2023 Industry Track，数据与代码 github.com/amazon-science/contextual-product-qa）| **桥梁**：08-知识图谱 ↔ 07-NLP-VOC ↔ 09-DataAgent-LLM | **画布机制**：`J-04 / C-031` | **席位**：`AGT-036`
> **反直觉来源**：翻译越彻底不等于越好——检索段运行时翻译最强（zero-shot P@1 AVG 54.2 vs 多语 50.1），生成段它最弱（fine-tuned BLEU AVG 15.4 vs 离线翻译 30.9）；把 MT 换成人工翻译，泰米尔 +9.6 P@1（44.6→54.2）、德语只 +0.1（48.7→48.8，Table 4），语言差只在低资源语才致命。
> **业务桥**：母婴跨境同一 SKU 的容量、耐温、月龄、材质常只在主语言主档齐全，多站点复用；跨语言规格问答的可答率、拒答阈值与收益都必须相对主语言单语基线（英语 P@1 70.7、BLEU 49.7）度量，答案只能落在归一后的属性候选上。

## ① 算法原理

**核心思想（实证锚点）**：xPQA 覆盖 12 语言 × 9 语系 × 11 市场，每语言 split 1000/400/100，test 答案对 1,277（KO）–1,961（ES），可答率 %Full 59.6–91.7、%Rel 70.5–98.4（Table 7）。检索单元直接落在商品字段上：标题与**每条属性各自一条候选**，数值归一到最多 2 位小数、统一小写去 emoji（§App.B.2）。排序器三 logits 过 softmax 后**取 P(fully answering) 作候选分数**、输入截断 128 子词（§App.C），一次前向同时给排序分与可答性分。英语单语基线 70.7 / 49.7，跨语最好平均只有 60.5 / 30.9（Table 2/3），差 10.2 pp 与 18.8 分。

**数学直觉**：动作 = `answer` 当 `P(fully) ≥ thr_lang`，否则按 `P(partial) ≥ 下限` 分 `handoff` / `refuse`；`thr_lang` 逐语言标定——零样本下 multilingual 路线对阈值最敏感、recall 掉得最快（§5.3 Fig.4），统一分位数会连带放过低资源语。分段延迟 rank 21.3 ms、generate 532.4 ms，生成占 74%（Table 5）。

**关键假设与迁移**：论文检索对象是商品候选条目，无 KG/SPARQL，「属性＝规格图边」是本卡侧改造；域差大于语差（XOR-TyDi 跨域多语普遍不如本域英语 ePQA，Fig.3）→ 先攒主语言本域标注再扩语种；候选池闭集抽样、答案只依赖单候选（Limitations），不可当全量证据。

实测锚点：检索段 zero-shot 运行时翻译最强（P@1 AVG 54.2 vs 多语路线 50.1），生成段它最弱（fine-tuned BLEU AVG 15.4 vs 离线翻译 30.9）；MT 换成人工翻译，泰米尔 +9.6 P@1（44.6→54.2）、德语只 +0.1（48.7→48.8，Table 4）——语言差只在低资源语才致命。

## ② 母婴出海应用案例

### 场景1：多站点售前规格问答复用

- **业务问题**：奶瓶/水杯 SKU 的容量、耐温、月龄、BPA 只在中文主档齐全，德/法/泰米尔站售前工单问同一条规格，主档没有该语种版本。
- **预期产出**：可追溯、带版本的商品规格资料包——每条答案回指属性候选 ID、归一值、本语言拒答阈值与动作（answer/handoff/refuse），并按与主语言单语基线的差值排站点优先级。
- **三轨验证**：成本是复用主语言主档、不逐站重写文案；合规上让月龄与致敏原宣称的取值链可审计；风险是低资源语 MT 差会把答案落在不成立的候选上，故阈值未标定时一律转人工。
### 场景2：低资源语人工兜底配额

- **业务问题**：泰米尔、阿拉伯语站点 MT 质量差，拒答率与人工兜底量同时高——论文单价里人工「答案搜索」最贵（0.65–2.15 USD/条，相关性判定只 0.09–0.38，Table 6）。
- **预期产出**：只在「基线差超阈值且 MT 不可用」的语种买人工翻译/人工答案，其余语种收紧阈值并把流量导向人工队列，输出每语言兜底预算与触发率。
- **三轨验证**：成本是按 %Full 分布预估兜底量再定价；合规上低资源语错答由人工签字；风险是 2023 年 MT 水平下的 +9.6 增益会随 MT 进步缩小，配额需按季重标。

## ③ 代码模板

```python
import math, re
DECIMALS = 2                                  # §App.B.2 属性数值归一到最多 2 位小数
LATIN = {"DE", "IT", "FR", "ES", "PT", "PL"}  # §5.2 脚本分组（TA/AR/HI/ZH/JA/KO 非拉丁）
PARTIAL_MIN, HT_GAP, GAP_ALERT = 1 / 3, 5.0, 8.0   # 部分证据下限/人工翻译买单线/站点告警线（业务假设，量级取 Table 4）
LATENCY = {"pre": 74.1, "rank": 21.3, "gen": 532.4, "post": 91.3}   # Table 5，AWS P3.16 单条实测
NUM = re.compile(r"\d+\.\d+|\d+")

def canon(name, raw):                         # 候选归一（§App.B.2）：小写、剔 emoji、数值截 ≤2 位小数并去尾零
    t = NUM.sub(lambda m: ("%.*f" % (DECIMALS, float(m.group()))).rstrip("0").rstrip("."), ("%s %s" % (name, raw)).lower())
    return " ".join("".join(c if (c.isalnum() or c.isspace() or c == ".") else " " for c in t).split())

def pool(edges, desc):                        # 规格图边 → 检索池：每条属性一个候选，长文本按句切，同值写法合并后再进池
    rows = [("attr:" + p, canon(p, o)) for _, p, o in sorted(edges)]
    rows += [("text:%d" % i, canon("", s)) for i, s in enumerate(x for x in re.split(r"[.!?\n]", desc) if x.strip())]
    seen, out = set(), []
    for cid, t in rows:
        if t and t not in seen: seen.add(t); out.append((cid, t))
    return out

def probs(x):                                 # ranker 三 logits → softmax（§App.C）
    e = [math.exp(v - max(x)) for v in x]
    return [v / sum(e) for v in e]

def score(x): return probs(x)[0]              # 候选分数 = P(fully answering)：部分相关不给分，弱证据不得顶上 top-1

def calibrate(rows, target):                  # 分语言标定拒答阈值：分数升序试阈值取首个满足精度的（放行量最大）；无解＝该语言不自动答
    for t in sorted({round(s, 6) for s, _ in rows}):
        kept = [g for s, g in rows if s >= t]
        if sum(1 for g in kept if g) / len(kept) >= target: return t
    return None

def decide(logits, thr):                      # 三分类 → 动作：P(fully) 过本语言阈值才自动答；阈值未标定一律转人工；有部分证据才转人工，否则拒答
    f, p = probs(logits)[0], probs(logits)[1]
    if thr is not None and f >= thr: return ("answer", round(f, 4))
    if thr is None or p >= PARTIAL_MIN: return ("handoff", round(p, 4))
    return ("refuse", round(f, 4))

def mt_plan(lang):                            # 检索段运行时 MT（Table 2 zero-shot 54.2 最高）、生成段离线/多语（Table 3 fine-tuned 30.9 最好）
    return {"rank": "runtime", "gen": "offline", "boost": "rank" if lang not in LATIN else "gen"}   # 离线增训段由脚本类型决定（摘要结论 3）

def route(budget, prof=LATENCY):              # 生成段占约 3/4 延迟（Table 5）：预算不足先砍生成只回候选原文，再砍两段 MT
    tot, lean = sum(prof.values()), sum(prof.values()) - prof["gen"]
    if tot <= budget: return ("full", round(tot, 1))
    if lean <= budget: return ("cite", round(lean, 1))
    return ("rank_only", round(lean - prof["pre"] - prof["post"], 1))

def spend(gap, mt_ok): return "buy" if (gap >= HT_GAP and not mt_ok) else "skip"   # 人工翻译只在低资源语致命：DE +0.1 不值、TA +9.6 值（Table 4）

def board(mono, cross):                       # KPI 用与主语言单语基线的差值而非绝对分（§5.2/§5.3：12 语题目互不相同）
    return [(l, g, "watch" if g > GAP_ALERT else "ok") for l in sorted(cross) for g in (round(mono - cross[l], 1),)]

SPEC = [("S", "capacity", "120.0 ml"), ("S", "capacity", "120.00 ml"), ("S", "weight_g", "156.789 g"), ("S", "age_grade", "6M+ \U0001F37C")]
P = pool(SPEC, "Glass bottle. Sterilize at 110 C. Not for microwave")
assert [c for c, _ in P] == ["attr:age_grade", "attr:capacity", "attr:weight_g", "text:0", "text:1", "text:2"]
assert dict(P)["attr:capacity"] == "capacity 120 ml" and dict(P)["attr:weight_g"] == "weight g 156.79 g" and dict(P)["attr:age_grade"] == "age grade 6m"
assert len(P) == 6 and len(pool(SPEC, "")) == 3 and [c for c, _ in pool([], "A. B")] == ["text:0", "text:1"]
assert pool([("S", "", "   ")], "x") == [("text:0", "x")] and [c for c, _ in pool([], "A. . B")] == ["text:0", "text:1"]
assert [c for c, _ in pool([], "A. A. B")] == ["text:0", "text:2"] and len(pool([("S", "cap", "12.9 ml"), ("S", "cap", "12.90 ml")], "")) == 1
assert abs(score((2.0, 1.0, 0.0)) - 0.665241) < 1e-6 and abs(score((0.0, 0.0, 0.0)) - 1 / 3) < 1e-9 and score((1.0, 5.0, 0.0)) < 0.1 and score((5.0, 1.0, 4.9)) > 0.5
G = [(0.95, True), (0.90, True), (0.80, False), (0.70, True), (0.30, False)]
assert calibrate(G, 0.90) == 0.9 and calibrate(G, 0.5) == 0.3 and calibrate([(1.0, False)], 0.90) is None
assert calibrate([(0.95, True), (0.90, False)], 0.90) == 0.95 and calibrate([(0.9, True), (0.1, False), (0.05, False)], 0.5) == 0.1
assert calibrate([(0.904, True), (0.901, False)], 1.0) == 0.904                   # 阈值不被粗化到 2 位小数并档
assert decide((2.0, 1.0, 0.0), 0.6) == ("answer", 0.6652) and decide((0.0, 0.0, 0.0), 1 / 3) == ("answer", 0.3333)
assert decide((2.0, 1.0, 0.0), 0.7) == ("refuse", 0.6652) and decide((-4.0, -6.0, 0.0), 0.6) == ("refuse", 0.0179)
assert decide((0.0, 2.0, 1.0), 0.7) == ("handoff", 0.6652) and decide((2.0, 1.0, 0.0), None) == ("handoff", 0.2447) and decide((0.0, 0.0, 0.0), 0.99) == ("handoff", 0.3333)
assert mt_plan("TA")["boost"] == "rank" and mt_plan("KO")["boost"] == "rank" and mt_plan("HI")["boost"] == "rank"
assert mt_plan("DE")["boost"] == "gen" and mt_plan("ES")["boost"] == "gen" and mt_plan("PL")["boost"] == "gen" and mt_plan("TA")["rank"] == "runtime" and mt_plan("TA")["gen"] == "offline"
CLEAN = {"pre": 70.0, "rank": 20.0, "gen": 500.0, "post": 90.0}
assert route(800) == ("full", 719.1) and route(300) == ("cite", 186.7) and route(100) == ("rank_only", 21.3)
assert route(679.9, CLEAN) == ("cite", 180.0) and route(680.0, CLEAN) == ("full", 680.0) and route(180.0, CLEAN) == ("cite", 180.0) and route(179.9, CLEAN) == ("rank_only", 20.0)
assert spend(9.6, False) == "buy" and spend(5.0, False) == "buy" and spend(4.9, False) == "skip" and spend(9.6, True) == "skip"
assert board(70.7, {"TA": 44.6, "ZH": 62.7, "DE": 68.0, "KO": 70.7}) == [("DE", 2.7, "ok"), ("KO", 0.0, "ok"), ("TA", 26.1, "watch"), ("ZH", 8.0, "ok")]
print(f"池={len(P)}（4 边→3 属性候选+3 句） 拒答阈值={calibrate(G, 0.9)} 未标定={decide((2.0, 1.0, 0.0), None)[0]} 降级={route(300)}")
print(f"mt_plan(TA)={mt_plan('TA')} 人工翻译={spend(9.6, False)}/{spend(0.1, False)} 看板={board(70.7, {'TA': 44.6, 'ZH': 62.7, 'DE': 68.0})}")
print("[✓] 多语产品规格知识图谱问答四判自检通过")
```

复现记录：卡内 ③ 代码原文抽出存 `tmp/scratch/card-code-Multilingual-Product-Spec-KG-QA.py`，`python3 -I -W error` 三跑退出码 0、stderr 0 字节、stdout 逐字节一致（md5 `cdc8e6502a294a16914b9c634e078d8c`，随机盐续跑到 8 次仍是同一 md5），补做真定盐组 `PYTHONHASHSEED=1/7/42 python3 -S -W error` 各跑一次，stdout 同为该 md5；`-I` 已含 `-E`，仅标准库、无随机与文件网络访问。口径纠正：原先写的 `-X hashseed=N` 钉不住哈希盐——本机 CPython 3.12.13 对 `-X hashseed` 与 `-X hash_seed` 均不识别（未知 `-X` 键只静默落进 `sys._xoptions`），加上 `-I` 隐含 `-E` 屏蔽 `PYTHONHASHSEED`，那三跑实际是三个随机盐独立进程；钉盐唯一有效写法是 `PYTHONHASHSEED=N python3 -S -W error script.py`（用 `-S` 替 `-I`，跳 site 但保留 env）。③ 无内建 `hash()`，set 只作去重与成员判定（`seen`、`LATIN`），入池、阈值扫描、看板序全 `sorted`，故六次同 md5 的结论是**输出与哈希盐无关**，不是「三颗种子一致」。变异实测 `tmp/scratch/mutants-Multilingual-Product-Spec-KG-QA.py`：**76 个变异体全部杀死、0 存活**，另 2 个 softmax 移位变异经验证与基线 stdout 相同（平移不变，不计杀死率）；覆盖归一化（小数位、尾零、大小写、标点白名单、数值正则）、入池（排序、逐属性成候选、空段编号、同值与同句合并、句切分隔符）、`P(fully)` 取位、分语言阈值（`>=/>`、精度比较、升序与反向、粗化到 2 位、无解 None）、三档动作（两处条件、常量、返回值配对）、MT 位置（脚本三元与拉丁集合成员、两段常量）、延迟降级（两处边界、砍生成/砍 MT）与看板（比较符、排序方向、差值方向与取整）；断言全为外部期望值比对，含边界样例（分数恰等阈值、精度恰等目标线、预算恰等总延迟），无自指测试。`SPEC`／`G`／`CLEAN` 与看板数值是教学 fixture，非论文测量值；只有 `LATENCY`、脚本集合与两条单价带取论文实测。

## ④ 技能关联

- **前置/可组合**：[[Skill-Product-Knowledge-Graph-Query]]：规格图内的属性查询与谓词映射由它承担，本卡只管跨语言问句落到哪条边、用什么语言作答。
- **前置**：[[Skill-AutoPKG-Multimodal-Product-Attribute-KG]]：属性抽取与归一决定候选粒度，抽取缺字段时本卡的属性候选池直接退化。
- **可组合**：[[Skill-BGE-M3-Multilingual-Embedding]]：多语表示选型（论文只到 mBERT/mT5 base 规模），可替换本卡的排序器桩。
- **对照**：[[Skill-KGQA-Question-Answering]]：主语言侧图谱问答；本卡补多语规格问答子项，不重复其图谱遍历。
- **边界**：[[Skill-PreSales-Grounded-Product-QA-Compatibility]]：售前边界承诺与兼容矩阵已由该卡覆盖，本卡不承接承诺类问答。
- **可组合**：[[Skill-Multilingual-Terminology-Context-Guard]]：07 侧术语与宣称一致性护栏，防止前后两段翻译把月龄、致敏原口径改坏。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：假设每 SKU 主档复用 3–8 个非主语言站点、每站月 2,000–8,000 条售前规格提问；用分语言拒答门把无据问题挡在人工外，省下的以论文实测的人工「答案搜索」单价 0.65–2.15 USD/条作成本代理，按 20–40% 拦截率（量级取 %Full 59.6–91.7 的带）组合出每站月省 260–6,900 USD——站点数、提问量与拦截率均为本项目假设，未经生产数据校准。
- **实施难度**：⭐⭐⭐☆☆；成本在规格主档的属性归一口径、逐语言阈值标定与候选池构建，模型端论文用 base 规模 encoder/seq2seq 即可跑通，不需要重写图谱。
- **优先级**：⭐⭐⭐☆☆；多站点已共享主语言主档、且低资源语工单占比高的项目优先，单语种站点不值得先上本卡。
- **证据边界**：论文是数据集与基线报告，无在线 A/B、无业务收益数字，且模型只到 base 规模（作者自陈未测 mT0/FlanT5）；上表的转化率与工时增益全部待自证。
