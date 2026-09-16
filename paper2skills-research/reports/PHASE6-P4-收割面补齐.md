# PHASE6 P4 · 收割面补齐（把「问了」与「问到了」分开记账）

- **批次**：PHASE6 P4（2026-09-14 起，2026-09-16 收口）
- **工单来源**：P3 收口时"刻意没动、但有明确代价"的那一条 ——
  > 补收割查询（＝重新收割，改的是**输入**不是判据）……74/180 的覆盖率意味着 §2 里那
  > 106 个正向词从来没被问过，而其中至少一条（`difference-in-differences`）已经实证害掉一篇论文。
- **一句话结论**：**那个 74 本身两处都错**，所以"补哪 106 个"这个问法也是错的。
  真实待补的是 **47** 个盲词（补了 30 条查询），另有 **34** 个词裸问实测 **0 产出**（登记，不补）。
  同一窗口换查询面：**+521 篇**（其中过滤后留下 **187** 篇）。

---

## 0. 先更正上一批的两个数

| P3 的说法 | P4 实测 | 为什么错 |
|---|---|---|
| §2 的 180 个正向词，**74 个**进过收割查询 | **36 个**有自己点名的查询 | 74 里 **38 个**只是"**词包含了某条查询短语**"（`recommendation system` ⊃ `recommendation`）。那不是一个为它写的查询，而是 `_covered()` 为容忍 `recommender/recommendation` 留的**宽容方向** —— 也正是 `--mutate` M2 那条「变异没施上力」的同一个机制（#121） |
| 「106 个正向词从来没被问过」 | 106 里 **45 个的词一直在进池** | "没写进查询串" ≠ "文献没进来"。它们靠同域**别的**查询捎进来了 |

⇒ 真正的缺口是**盲词**：

> **盲词 ＝ 没为它写查询（`asked != strict`）且 本域池子里零进池（`reached != yes`）**
>
> 实测 **61** 条（不是 106）。其中裸问窗口内有产出的 **47** 条 ⇒ 补查询；另 **34** 条裸问 **0 产出** ⇒ 登记。

⭐ 这一批的第一件事不是补查询，而是**把那个覆盖率数拆成两个正交、各自可解释的读数**：

| 读数 | 含义 | 谁在答 |
|---|---|---|
| `asked` ∈ `strict`/`loose`/`none` | 词**整段**出现在某条查询里 / 只是子串 / 没写 | 散文 §2 × `QUERY_GROUPS` |
| `reached` ∈ `yes`/`no`/`ambiguous` | **本域**池子里有没有带这个词的论文 | 池子（冻结） |
| **产出** | 这条查询 / 这个词**发出去过没有、有没有人答** | arXiv（`--probe-yield` 冻结证据） |

⚠️ `reached` 用**本域标签**而不是"池子里有没有"：一篇论文带哪个域标签，决定它**被哪张域表判**。
`heterogeneous graph` 在池子里有 6 篇，但全带别的域标签 ⇒ 对 `08-知识图谱` 来说这个词**没到过**。

⚠️ `reached` 用**双口径**（子串 ∧ 词边界含复数 `s?`）：两个口径**都会错，且错的方向不同** ——
子串会把 `dml` 匹配进别的词，边界会漏掉复数（实测 `data analysis agent` 子串 3 篇 / 边界 0 篇，
那 3 篇写的是 `agents`）。**不一致就不猜**，记 `ambiguous`、按保守方向当盲词处置。实测 **1 条**
（`13-广告分析::marketing mix model`）。

---

## 1. 六格：把 180 个词摊开

`asked` × `reached`，逐词落盘（`--report` 可复现）：

| | reached=yes | reached=no | ambiguous | 合计 |
|---|---:|---:|---:|---:|
| **strict**（为它写了查询） | 37 | 48 | 1 | **86** |
| **loose**（只是子串） | 15 | 12 | 0 | **27** |
| **none**（没为它写查询） | 47 | 20 | 0 | **67** |

补查询前后的两个读数：

| | P3（补之前） | P4（补之后） |
|---|---:|---:|
| strict | **36** | **86** |
| loose | 38 | **27** |
| 旧口径"覆盖"（strict+loose） | 74 | 113 |
| **盲词** | **61** | **20** |

> `loose` 掉下来是对的：11 个"只是子串"的词现在**真的**被查询点名了。
> 旧口径那个 74 之所以不能用，就是因为它把"点名"和"沾边"加在了一起。

---

## 2. ⭐ 机制：一条 OR 里，常见词会把罕见词**吃掉**，而总数看不出来

P3 观察到两条"**写了查询、本域却零进池**"：`06` 的 `customer lifetime value` 与 `07` 的 `opinion mining`。
当时的解释停在"收割面看不见它"。

P4 先验一个自然的假设 —— **是不是被 60 条上限截断了**？**证伪**：

```
abs:"churn prediction" OR abs:"customer lifetime value"   total=3   returned=3   truncated=no
abs:"aspect-based sentiment" OR abs:"opinion mining"       total=6   returned=6   truncated=no
```

窗口内这条查询**只返回 3 篇**，没有截断，而 `customer lifetime value` 一篇都没进来 ——
因为那 3 篇全是 `churn prediction` 的。**罕见 disjunct 的份额被同组的常见 disjunct 吃干净了。**

⇒ 于是"这个词有没有产出"**只能用它自己那条查询量**（`abs:"<词>"`）。实测这两个词裸问
**total = 0** ⇒ 它们在那条 OR 里贡献的**就是 0**，产量全来自同组的另一个短语。

这给了 P4 一个**第五种处置 `ABSORBED`（搭车）**：

> 词写在查询串里（`asked == strict`），但单独问它 **0 产出**。
> ⇒ 「词在查询串里」与「这个词在干活」**是两件事**。

实测 **2 条**，就是 P3 那两条 —— **一个悬了两批的读数，本批由实测闭合。**

---

## 3. 补了什么：30 条查询（49 → 79）

写查询的三条规矩（都是实测逼出来的，不是风格偏好），已写进 `arxiv_harvest.py` 的表头：

1. **不把"常见词"与"罕见词"放进同一条 OR** —— 理由见 §2。组内词的裸问产出要**同量级**。
2. **单查询上限 60 且按 `submittedDate` 倒序** ⇒ total > 60 的查询被砍掉的正是**尾部**，
   而罕见短语恰恰住在尾部。宽词宁可拆两条也不打满。实测 **11 条**被截断（`14-用户分析`
   那条 `cohort OR survival analysis AND user` total=**421**，只取 60）。
3. **裸问 0 产出的词一律不写进查询** —— 写进去只会让"覆盖率"好看，捞不到东西。
   那正是本仓库反复记过的**「写了等于没写」**（`10-MAS` 的约束表就是这一态）。

补的 30 条（逐条理由与实测产出见 `data/harvest-query-yield.json`）：

| 域 | 补的查询 |
|---|---|
| 00-电商Agent | `agentic commerce` · `catalog enrichment OR product information` |
| 01-因果推断 | `difference-in-differences` · `instrumental variables` · `synthetic control OR mediation analysis` · `causal discovery` |
| 02-A_B实验 | `variance reduction` · `experiment design OR CUPED OR switchback experiment` |
| 04-供应链 | `inventory optimization OR order fulfillment` · `safety stock OR last-mile delivery` · `warehouse allocation OR supply chain resilience` |
| 05-推荐系统 | `session-based recommendation OR catalog enrichment` |
| 06-增长模型 | `survival analysis AND (customer OR churn OR retention OR subscription)` · `RFM OR LTV` · `repurchase OR user lifecycle OR early warning system` |
| 07-NLP-VOC | `intent classification AND (customer OR e-commerce OR conversational OR dialogue)` · `aspect extraction OR LLM-as-annotator` · `voice of customer` |
| 08-知识图谱 | `heterogeneous graph AND (recommendation OR e-commerce OR user)` · `hyperbolic embedding` · `entity linking` |
| 09-DataAgent-LLM | `dashboard generation` |
| 10-MAS | `role assignment OR agent handoff` |
| 11-AI人文 | `prompt tuning OR knowledge editing` |
| 13-广告分析 | `marketing mix model OR geo experiment` |
| 14-用户分析 | `user segmentation OR behavioral analytics OR session analysis OR path analysis` |
| 15-营销投放分析 | `DML OR double machine learning` · `causal machine learning OR promotion effectiveness` |
| 16-智能体工程 | `agent observability` · `agent safety` |

> **大小写也对齐了 §2**：`DML`（§2 写大写）、`LLM-as-annotator`（§2 写大写）。
> 首版写成小写会让 S4 的正向词表里出现 `dml` 与 `DML` 两个条目 —— 一处**同名两写法**。

---

## 4. 登记了什么：34 条"不为它单独写查询"+ 2 条"搭车"

`data/word-disposition.json`，**87 条**（由 `--probe-yield` 的读数**生成**，不手打）：
`QUERY` **51** · `NOT_HARVESTABLE` **34** · `ABSORBED` **2**。

五种处置各有**双向**断言（J6）—— 登记与事实**任一方向**不符都判红：

| 处置 | 断言（正） | 断言（反） |
|---|---|---|
| `QUERY` | 该词事后 `asked == strict` | 且 `query` 真的在查询表里（**登记了没落地 = 空承诺**） |
| `REWORD` | 查询在表里 | 该词仍**不是** strict（已经是 ⇒ 登记与事实不符） |
| `ALIAS` | `of` 指向的词 `asked == strict` | —— **别名指向没人问的词 = 别名也不成立** |
| `NOT_HARVESTABLE` | 证据 `bare_total == 0` **且** 该词非 strict | 已被问到 ⇒ **过期登记**（#84） |
| `ABSORBED` | `asked == strict` **且** 证据 `bare_total == 0` | 没写进查询 ⇒ 那不是搭车，是没问 |

34 条 `NOT_HARVESTABLE` 集中在 **07-NLP-VOC（8 条）· 15-营销投放分析（5 条）· 14-用户分析（4 条）·
03-时间序列（3 条）· 04-供应链（4 条）**。它们的共同点：**散文用的是业务语言，不是 arXiv 语言** ——
`nps prediction`（arXiv 写 `net promoter score`）、`voice of customer`（写 `voice of the customer`）、
`sales lift` / `trade promotion` / `price promotion` / `markdown optimization` / `discount elasticity`
（这几个词在 arXiv 摘要里本窗口**一次都没有**）。

> ⚠️ **登记不等于"这些词没用"** —— 它们是 §2 的**业务侧正向词**，过滤器仍然用得上。
> 登记说的是**「为它单独写一条收割查询是无效的」**：实测裸问 0 产出。
> 到期条件是"该词裸问 `bare_total > 0`"，届时 J6 判红并提示删登记。

---

## 5. ⭐ 产出证据：让「查询写了但从没发出去」不可能静默

`data/harvest-query-yield.json`（由 `check_keyword_tables.py --probe-yield` 生成，**联网**）。
它存在的唯一理由是挡 #113 那一类故障：**门禁从没跑过它守的东西**。

四条判据（J7），**每条都能打红**：

| 判据 | 触发条件 | 结果 |
|---|---|---|
| 证据完整性 | 某条查询没有产出证据（改了表没重跑） | **exit 2**（**没测到 ≠ 通过**） |
| 查询指纹 | 证据记的查询集合 ≠ 现表 | 判红（**过期**） |
| 池子指纹 | 证据量的不是这个池子 | 判红 |
| **同尺** | 证据的窗口与池子的窗口不一致 | 判红（**两个读数不可比**） |
| 零产出登记 | 0 产出的查询没登记 / 登记了但已有产出 | 判红（**过期豁免，#84**） |

- **证据缺失 ⇒ exit 2 是有意的高耦合**：改了 `QUERY_GROUPS` 就必须重跑 `--probe-yield`。
- **窗口不给默认值**：默认窗口是滚动的（`--days`），产出的证据与冻结池子**不同尺** ——
  与其产出注定被判红的证据，不如在入口停住。
- **记的是 `opensearch:totalResults` 而不是返回条数**：返回 60 而 total 更大才是截断。

### 第一次跑就抓出三条"写了等于没写"的查询（**全是 P4 之前就有的**）

| 域 | 查询 | 读数 |
|---|---|---|
| 00-电商Agent | `abs:"cross-border" AND abs:"commerce"` | total=**0** |
| 06-增长模型 | `abs:"conversion rate prediction" AND abs:"e-commerce"` | total=**0** |
| 07-NLP-VOC | `abs:"customer review" AND (abs:"LLM" OR abs:"large language model")` | total=**0** |

第三条尤其有信息量：它是该域**唯一**一条带 LLM 的查询 ⇒
**07-NLP-VOC 在本窗口完全没有 LLM 方向的产出**（不是查询写坏了，是文献还没有）。

> 处置是**登记 + 写到期条件**，而**不是**照这一次窗口的实测把它们改写成别的查询 ——
> 「本窗口没有」不等于「以后也没有」，照一次测量改写＝**过拟合一份 92 天的快照**。

---

## 6. 有明确代价：同一窗口、只换查询面

用补齐后的 79 条查询在**冻结窗口**（`202606111938 → 202609111938`）上真收割一次。
**本批不换底**（换底会级联 `recommendations` / `shortlist` / `registry`，按 #103 纪律是独立工单），
产物落 `/tmp`，只留读数在 `data/harvest-coverage-probe.json`。

```
旧查询面（池子，2026-09-11 收割）: 1046 篇
补齐后查询面（本次）             : 1539 篇
**新增（旧面看不见的）**         :  521 篇
其中过滤后**留下 187 篇**（判据未改动一行）
```

逐域新增（前六）：`01-因果推断 +178` · `02-A_B实验 +72` · `16-智能体工程 +67` ·
`11-AI人文 +37` · `06-增长模型 +32` · `15-营销投放分析 +28`。

⇒ **收割面此前漏掉的，是候选池的约 1/3；其中 187 篇过得了过滤器**（772 → 约 959，+24%）。
这条数就是 P3 说的"有明确代价"。

### ⚠️ 顺带撞出一件更要紧的事：**带上限的收割不是可复现的**

同一窗口、同一批查询，**五天后重跑少 28 篇**（1046 的 **2.7%**）：

| | |
|---|---|
| `14-用户分析` | −7（丢的全是医学论文：sepsis / radiotherapy / cardiovascular —— 正是 `cohort OR survival analysis AND user` 那条 **total=421 取 60** 的尾部） |
| `16-智能体工程` | −7 |
| `12-ML基础` | −4 |
| 其余 6 域 | −10 |

机制：单查询按 `submittedDate` 倒序取 60，而**窗口末尾投稿的论文会延迟进索引** ——
五天后头部多出几篇，尾部就被挤掉。**28 篇里 27 篇落在被截断的查询上。**

📌 结论：**"那 60 篇"是一个移动靶**。池子里被挤出过一轮的尾部论文，本来就不该被当成稳定资产；
而**任何"池子逐字节可复现"的假设都是错的**（实测漂移 2.7%）。这条对本项目所有"冻结快照"纪律都成立。

---

## 7. 判据（J1–J7）与验收面

| # | 判据 | 新增/变更 |
|---|---|---|
| J1 | §2 域集合 ↔ 规范域**双向**相等 | P3 |
| J2 | 覆盖率锁 —— **拆成 strict / loose 两个数分开锁**（+ `queries_total`） | **P4 改** |
| J3 | 无约束表的域必须登记（条件不成立 ⇒ 过期判红） | P3 |
| J4 | 无表域的实测后果**现算**不写死 | P3 |
| J5 | §2 里未归属的反引号词不静默 | P3 |
| **J6** | **盲词处置**：五种处置各有双向断言 + 裸问 0 产出的词必须登记 | **P4 新** |
| **J7** | **产出证据**：完整性(exit 2) · 双指纹 · 同尺 · 零产出登记 | **P4 新** |

- `--selftest` **44/44**（P4 新增 19 条：五种处置各自的**正反**两向、缺证据 exit 2、
  指纹过期、不同尺、`ABSORBED` 两头都要对）
- `--mutate` **6/6**（新增 M5「§2 新加一个没人问过的词 ⇒ J6 判红」、M6「加查询不重跑证据 ⇒ exit 2」）
- 验收面 **L20a/L20b/L20d** 覆盖 J1–J7；L20c（274 条裁决）不变

---

## 8. 本批自己撞出来的仪器缺陷

| # | 缺陷 | 怎么发现的 |
|---|---|---|
| **#124** | **局部变量覆盖参数**：J4 里那句 `pool_path = REPO/...` 把 `audit()` 的**同名参数**覆盖掉了 ⇒ 夹具传进来的池子被静默换成本仓库真池子（1046 篇），J6 的 `reached` 全按真池子算，而夹具还以为自己测的是构造样本。**同一个名字两种含义时，覆盖不报错** | **夹具里"`D1` 的 gamma 应该 reached=yes"那条断言当场抓住**（读数说 `reached=no`） |
| **#125** | **判据读全局、输入走参数**：`judge_yield` 一半从参数拿证据、一半直接读模块级 `WORD_DISPOSITION` ⇒ 夹具传进来的处置表**判据根本看不见**，「`NOT_HARVESTABLE` 的理由与证据不符」这条用例当场判不出红 | selftest 里那条用例**该绿却红不了** |
| **#126** | **两把尺混用**：`query_phrases()` 给的是**短语**、`query_groups_raw()` 给的是**原串**；首版拿短语去要产出证据 ⇒ 四条全报"没有产出证据"。判定"登记的那条查询有没有落地"必须查原串 | 夹具第一次跑就**四条全红** |
| **#127** | **变异没施上力（第三次同型）**：M6 首版把新查询写成**再插一个同名键**，而 Python 重复键**后者胜** ⇒ `QUERY_GROUPS` 逐字节没变，用例却打印"该 exit 2 却没有"（读起来像判据没劲）。修法：改成往已有域追加 + **注入后现场断言查询集合真的变了** | 输出的 `issues=0` 与常识矛盾 |
| **#128** | **长跑仪器不可中断**：`--probe-yield` 首版只在全部跑完时写一次文件 ⇒ 进程被中途信号打断一次，**43/79 条查询的网络往返全部作废**（一趟 15 分钟）。改为**逐步落盘 + 可续跑**，且续跑前提是"尺逐项相等"（指纹/窗口/上限），否则从头重跑并说明原因 | 实测被打断一次 |
| **#129** | **证据文件被 `.gitignore` 挡住，而门禁全绿**：`.gitignore:93` 是 `data/**/*.json` ⇒ 三个新证据文件**从没进过仓库**，但本机 `--check` 全过 —— 换台机器就是 `exit 2`。**与台账 #12（`k1_l5.json` 被同一条规则忽略）同源同形** | 提交前 `git status` 里那三个文件**没出现** |
| **#129b** | 修它时**判据自己会停止工作**：`git check-ignore` **默认跳过已跟踪文件** ⇒ 一旦证据入库，这条判据会**因为被修好了而恒绿**，永远不再测任何东西（读数看起来一切正常）。加 `--no-index` 改成问**规则** | 拿一个**已跟踪**的 `data/*.json` 当反向控制探针，它报"不被忽略" |

### #128 的续跑是真的用上了

本批在收口前又被打断一次，此时已跑完 **159/180** 个词。重跑同一条命令：

```
↻ 续跑：复用 79 条查询 / 159 个词的既有证据（尺逐项相等）
→ 查询 79（0 产出 3 · 截断 11） · 词 180（裸词 0 产出 36）
```

> 📌 一条跑 15 分钟的仪器不许是"打断了就从头再来"。
> 但**续跑的代价是"文件可能是两次测量的拼接"** —— 所以复用的前提不是"文件存在"，
> 而是**"尺逐项相等"**：一份混了两次测量的证据比没有证据更坏，**它长得和完整证据一模一样**。

---

## 9. 级联：S4 缺口驱动检索式

`build_search_queries.py` 的 `terms_of()` 从 `QUERY_GROUPS` 取检索词 ⇒ **收割面一改，S4 的检索式跟着变**。
这是设计使然（唯一事实源），但必须量出来：

| | 补之前 | 补之后 |
|---|---:|---:|
| 正向词总量 | 958 | **993**（+35，+3.7%） |
| 全向量相似度 max | 0.9118 | 0.9118（不变） |
| 全向量相似度 mean | 0.103 | 0.1049 |
| 最相似对（`22:履约异常` ↔ `31:履约跟踪`） | 0.3846 | **0.3636**（**更分得开**） |

- 判据 J1–J10 **全部照旧通过**，只有 `ARTIFACT`（产物一致性）判红 —— **这正是它该做的**：
  "产物滞后了，重跑生成器"，且**判据不写盘**。
- 重跑后 `--check` 全绿、产物与上游逐字节一致。

⚠️ 但顺带暴露一处**同名两写法**：S4 的正向词表里同时出现 `dml`（来自新查询）与 `DML`（来自词库）——
`terms_of()` 与 `kw_positive_terms()` 都**不做大小写归一**。本批按 §2 的写法对齐了我新加的查询
（消除了新引入的两处），但**残留的分歧属于 S4 的判据，不在本批范围**，如实登记。

---

## 10. 仍未做（登记，不动手）

| # | 事项 | 为什么不做 |
|---|---|---|
| 1 | **换底**：把 1046 换成 1539 | 级联 `recommendations` / `shortlist` / `registry` / 卡片靶区；且 §6 已证**池子本身不可复现**（±2.7%）⇒ 换底前先要一个"怎么处理尾部漂移"的决定。独立工单 |
| 2 | **重写那三条 0 产出查询** | 「本窗口没有」≠「以后也没有」；照一次 92 天快照改写＝过拟合。已登记 `DECLARED_DEAD_QUERIES` 带到期条件 |
| 3 | **274 条被丢弃论文的"收割面可达性"** | 它要用一个**查询匹配器**回答"这篇论文该不该被某域的查询捞到"。而**补查询会改变它的答案** ⇒ 应当在**换底之后**问一次，否则要判两遍 |
| 4 | **`10-MAS` / `11-AI人文` 的约束表** | 改 `judge()` ⇒ 改 772 ⇒ 独立工单（P3 已登记） |
| 5 | **S4 的 `dml`/`DML` 大小写归一** | 改 `terms_of()` 会动 S4 全部产物与读数，属 S4 的判据范围 |
| 6 | **#103 时间源**、8 条 `DECISIONS` 的 DOI 不一致 | 更早批次登记的欠账 |

---

## 11. 复现命令

```bash
# 判据（离线，含 J1–J7）
python3 paper2skills-research/scripts/check_keyword_tables.py --check
python3 paper2skills-research/scripts/check_keyword_tables.py --selftest   # 44/44
python3 paper2skills-research/scripts/check_keyword_tables.py --mutate     # 6/6

# 只出读数（六格 / 逐词处置 / 零产出与截断名单）
python3 paper2skills-research/scripts/check_keyword_tables.py --report

# 产出证据（**联网**，~15 分钟；可中断续跑）
python3 paper2skills-research/scripts/check_keyword_tables.py --probe-yield \
  --since 202606111938 --until 202609111938
```

⚠️ `--probe-yield` 的窗口**必须显式给**，且必须与池子的 `window` 同日 ——
J7 会逐项比对"同尺"，不同尺的证据一律判红。
