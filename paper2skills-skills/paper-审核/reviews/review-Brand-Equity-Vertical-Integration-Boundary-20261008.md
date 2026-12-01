# 审核报告（首轮）· Skill-Brand-Equity-Vertical-Integration-Boundary

- **卡片**：`archive/p47-audit-blocked/Skill-Brand-Equity-Vertical-Integration-Boundary.md`（522 行，未发布，不在 vault）
- **论文**：arXiv:2508.06824 = The impact of brand equity on vertical integration in franchise systems, *Journal of Retailing* 101 (2025) 197–216（`paper2skills-vault/papers/04-供应链/2508.06824/`）
- **台账**：同目录 `claim-ledger.json`（candidate_id `p2s-2508.06824-brand-equity-vertical-integration-boundary-v1`，11 条：6 PAPER_RESULT / 3 SIMULATION / 2 BUSINESS_ASSUMPTION）
- **审核身份**：独立复核者，**本卡首轮全查**
- **审核日期**：2026-10-08

---

## 总体评分

| 维度 | 权重 | 分数 | 加权 |
|---|---|---|---|
| 证据门禁（Step 2） | 门禁 | **pass-with-content-defects**（validator 已过；11 条里 9 条内容成立，2 条有缺陷，见 §3） | — |
| 算法原理 | 25% | 8/10 | 2.00 |
| 应用案例 | 25% | 8/10 | 2.00 |
| 代码模板 | 25% | 8/10 | 2.00 |
| 技能关联 | 10% | 9/10 | 0.90 |
| 商业价值 | 15% | 7/10 | 1.05 |
| **总分** | | **7.95/10** | |

**代码维单项**：8/10 ✅ ≥ 7。**总分 7.95** ✅ ≥ 7。

## 结论：**放行（附 4 项「同步前必修」，不得带病上线）**

本卡是这两张里质量更高的一张，而且**不是靠话术**：③ 用站点同一抽取器跑通、三个 `PYTHONHASHSEED` 逐字节一致、23 条真断言；**①②⑤ 的 74 个数值 token 全部可回指（③ stdout ∪ 论文原文 ∪ ③ 代码字面量），未溯源数 = 0**——严格 token 边界复测只挑出 **1 个** `0.58`，它出自 ②「品牌词搜索份额从 0.14 做到 0.58」且同句已写「**口径示例，非企业实测**」，属已声明的商业假设而非漏锚数字（同尺复测卡 A = 4 处真未溯源：`965 / 4072 / 6,059×2 / 463`）。第一轮对卡 A 的四类指控，本卡**独立地都没有犯**：没有把 Granger 当因果（并用一个能失败的实验证明它不是）；没有把「品牌越硬越该直营」的常识当结论（那正是论文被反驳的 H1）；`B*` 那套治理求解**明确声明是本卡自加**且逐处标注口径示例；「实测」全部指 ③ 自己的合成夹具。

阻断级问题没有。**但 §3 的两条台账缺陷属于「论文报告值」的定性错误，其中一条是引文错名——它们不会改变结论方向，却会让下游把本卡的推导当成论文的度量，所以必须在同步前修掉。**

---

## 1. 实跑验收（站点同一抽取器）

| 项 | 读数 |
|---|---|
| ③ 抽取块 | **372 行** / 16,085 字符；`CS.code3_block(text) == BP 块` → **True** |
| rc（`PYTHONHASHSEED=0/1/7`） | 全部 **rc=0**，stderr 0 字节 |
| stdout 逐字节一致 | **True**，md5 `f0cc613631c7…`，3,619 字节，1 个 distinct |
| `[✓]` 位置 | 在**被执行块**内（`main()` 末行）并在 stdout 出现 ✅ |
| 真 assert 条数（`ast`） | **23**，无重复测试表达式 |
| 单遍耗时 | **0.1 s**（纯 numpy + 标准库，无外部依赖、无下载） |
| 内建 `hash()` | AST 判定 **0 处** ✅ |
| `header_only_numbers` | **[]** ✅ |
| 与台账回执比对 | 我的 stdout 与 `verification_report.md` 内嵌 stdout **完全相等（3619 == 3619 字节）** ⇒ 3 条 SIMULATION 台账的回执是真的 |

## 2. 五维逐项判据

**算法原理 8/10**
- **是不是论文机制？是，且逐字对得上。** ③ Part 1 硬编码的 15 个系数与论文 **Table 4 Panel A（Dependent Variable: Vertical Integration）** **逐个逐字相同**：VI 滞后 `0.0004 / 0.0019 / 0.0003 / −0.0001 / −0.0046`；ΔAd `−0.0003 / −0.0217 / −0.0391 / −0.0253 / 0.0100`；ΔMedia `−0.0632 / −0.2353 / −0.2855 / −0.3210 / −0.1005`（extract.txt line 706–722）。被解释变量确为**前向（下游）直营占比**——论文 line 172 明写 "VI: **Downstream** vertical Integration"，line 677 "percentage of company-owned outlets"。
- **有没有把 Granger 当因果？没有，而且做了反向证伪。** ①「识别强度」节直言「**Granger 因果是预测性因果，不是识别**」，并给出可失败的实验：③ Part 3 植入「结构系数恰为 0、两者只被同一宏观驱动推动」的夹具，实测正向 Wald **802.08** / 反向 **6.49**（两个方向同时拒绝），假阳性自带合理负号 **−0.9160**；把驱动放进控制后合计塌到 **−0.0152**、卡方 **0.16** → 假阳性消失。这与论文自己的口径一致（line 745: "Granger causality is a form of **predictive** causality"）。这一条是我见过同类卡里最诚实的写法。
- **有没有把常识当结论？没有。** 卡片抬头写的反直觉结论（品牌越硬越该**少**自营）正是论文对 H1 的否定：论文 line 653 "strong empirical support for hypothesis **H1(alt)** over its rival H1"，line 986 "As brand equity increases, franchisors rely **less** on downstream vertical integration"。传统答案（交易成本、代理、所有权重定向）被当作**被反驳对象**列出。
- 四条边界条件与论文逐条对齐：H2 line 409 预测更弱、line 793 "contrary to the theorized effect (H2) … the effect is **stronger**"；H3 line 424/811 支持；H5 line 462/809 支持；H4 line 436/812 "did not find any moderating effect for chain size"。调整 R² **9.26%** ✅ line 740 逐字。
- 扣分：见 §4 的三处措辞/技术瑕疵。

**应用案例 8/10**：两个场景都具体（品牌词份额 0.14→0.58 后要不要收三家授权经销；进德国能不能搬美国的零自营结论）；数据要求四件（B 代理、事故率→L、自营年化增量成本→c、与品牌无关的地板→F）**可获取且与本卡方法一一对应**；产出规定三个字段的**决策写法**并禁止只出前两个；`UNKNOWN_BRAND_INDEX` 作为拒判分支真实存在且被断言托住。三轨验证把「主要产出是不做什么」这一特殊性说清了。扣分：场景二的业务价值句「识别的是重叠客群、价格冲突与资源挤占」是 SP-02 节点的交付原文，与本卡自己的产出（自营边界）不是同一件事，属**用节点口径冒充卡片产出**。

**代码模板 8/10**：见 §1 表 + §4 两条技术瑕疵。

**技能关联 9/10**：6 条链接全部**在 vault 恰好 1 个文件、11,705–28,494 字节 >3000** ✅；且逻辑不只是装饰——把 `Skill-DiD-Difference-in-Differences` 作前置是**用来照出本卡弱点**（DiD 要求可指认的外生处理，Granger 只要求先发生），`Skill-Sensitivity-Analysis-Causal` 与本卡 Part 3 配成一对（一个问「多大混淆能翻结论」，一个演示「混淆存在时检验给出什么读数」）。**④ 没有引用卡 A**（任务预警的悬挂情形不存在，已核）。

**商业价值 7/10**：ROI 写成**算式 + 口径标注**，形状取自 ③（0.4545 vs 0.1331、B\* 0.7895 / 0.4044），并**明确不承诺金额**（L/F/c/γ 全为口径示例）；优先级只给 ⭐⭐⭐ 并给出理由（可验证性低）。扣分在 §4 第 4 条（公式在自己预测的顶角处无定义）。

## 3. 台账 locator 逐条核实（11 条：9 条成立，2 条缺陷）

**PAPER_RESULT 6 条**

| claim_id | 判定 | 证据 |
|---|---|---|
| `franchise-sample` | ✅ 内容真、locator 含糊可接受 | 论文 line 119 "9151 observations from North American"、line 470 "2001 to 2009 … unbalanced panel"、line 860/985/1071 "44 industries"。注：论文写作 **9151** 无千分位；locator 写「§Data / 摘要（前部样本段）」可解析 |
| `low-r2` | ✅ 逐字 | Table 4 line 740 "Adjusted R-square 9.26 %" |
| `forward-only-integration` | ✅ | line 172 "VI: Downstream vertical Integration"；line 1082 "future research could examine whether the same effect holds for **backward** vertical integration"；line 1083 "anecdotal evidence … **Walmart and Amazon**"——卡片「后向自制/外包没有证据、仅轶事证据」逐字成立 |
| `no-causal-design` | ⚠️ **内容真，locator 章节号错** | 论文 line 745 "predictive causality"，且 §5.5 的稳健性全是**换设定**（换代理 / two-regime switching / Wishart→Minnesota 先验 / L=5→L=3 / 平衡子面板 / 去 0% 与 100% 顶角 / ±5、±10 分位缩尾 / BPVAR vs BPVARX 去控制），**全文无 IV、无断点、无实验** ✅。但 locator 写「**§3 方法** 与 §5 稳健性」——本文 §3 是 *Data and measurements*，方法是 **§4 Econometric modeling**（off-by-one） |
| **`irf-direction`** | ❌ **证据类型错标（本轮主要缺陷）** | 该条把 **−1.0071 / −1.0034 / 100.37% / 6.30% / 29.75% / 58.23%** 记为 `PAPER_RESULT` / `L1-public-or-runtime`，locator「Table 4 Panel A 与 Figure 1」。我在 extract.txt 里逐个搜：**这些数字一个都不在论文里**（Table 4 只有 ARDL β 与 SE；Figure 1 是图，正文无可比数值）。它们是**本卡 `irdl()` 递推对论文系数的推导输出**。类型应为 SIMULATION/推导，或新增 `PAPER_COEFFICIENT_DERIVED`。卡片正文自己是诚实的（print 写「系数=论文报告值」，① 写「实测」）——**错在台账，不在正文** |
| **`second-proxy-magnitude`** | ❌ **第三个代理引文错名 + 同为推导值错标** | 「方向相同、量级差 13.15 倍、第 5 年翻正、累计 −0.0865→−0.0766」四个数**全部不在论文**，是本卡递推值 ⇒ 类型应改。更重要的是「第三个品牌代理（**期初加盟**）」：论文 line 821-822 的替代代理是 **Franchise Fee / Upfront Franchise Fee**（"the initial one-time payment paid by the franchisee to the franchisor"，footnote 18 取**自然对数**）；line 870 footnote 19 "Evidence of Granger causality was not detected for this proxy (**Franchise Fee**)"。**「期初加盟」漏了「费」字，把一个金额变量（ln 加盟费）写成了时点/身份概念**，读者按卡片措辞回原文检索会找不到 |

**SIMULATION 3 条：全部成立 ✅**——`fe-controls-static-heterogeneity`（Wald 113.59 / 偏差 +0.0132 / +0.3751 / 28.4 倍 / T=9 偏差 +0.0732 而 Wald 50.81）、`common-driver-breaks-it`（802.08 / 6.49 / −0.9160 / −0.0152 / 卡方 0.16）、`governance-solve-boundary`（B\* 0.7895 / 0.4044 / 1.0455 / cov 序列 / 0.4545 vs 0.1331 / 差 0.00e+00）**逐条可在回执 stdout 里找到**，且回执与我实跑逐字节相等。两条 assumptions 也到位（「Wald 在 VAR 残相关设定下不按名义卡方分布」「角点截断解释 H2 反常属本卡推论」）。

**BUSINESS_ASSUMPTION 2 条** ✅：均 `supports_candidate_verification: false` + `next_evidence` 具体（分开构造两个品牌代理以测 B\* 对代理选择的敏感度；把 c 换成人力+海外仓+平台费差分项）。定级合规。

**未验证项与话术**：①「未验证项」六条全部可回原文核对（残差一个标准差 = line 667 逐字；机制链未检验 = line 1077 "we do not test the underlying process"；分组检验局限 = footnote 17 line 866；另一种行业口径测不出效应 = footnote 16 line 863-864 "a three-category classification into accommodation, food, and others … and an 8-industry categorization … **did not yield any industry-level effects**"；非特许外推与短面板 = line 921、1071）。**通篇「实测」都指 ③ 自己，且与「论文报告值」分栏标注——这一条做到了。**

## 4. 本卡首轮实质问题（4 条，都在「必修」里给修法）

1. **① line 66 的机制句被自家 stdout 推翻（唯一一处正文与数据冲突）**：「资源紧张的体系**在任何品牌水平都已被顶角钉在 0**」。③ Part 4 实际打印 `自营昂贵/国内服务：B=0.10→0.1753、B=0.20→0.1331、B=0.45→0.0000…`。括号里的限定「B≥0.45 全为 0.0000」是对的，主句是错的；「本来就没有可降的幅度」也过头——B:0.20→0.70 仍有 0.1331 的降幅，只是被顶角**压缩**了。截角重读本身是本卡有价值的原创推论，但必须改成「**在 B≥0.45 段**被顶角钉住，因而该段无可降幅度」。
2. **台账两条「论文报告值」实为本卡推导**（§3 的 `irf-direction`、`second-proxy-magnitude`）：类型降级 + 补一句「由论文 Table 4 Panel A 系数经本卡 MA(∞) 递推得到，**不是论文报告的 GIRF 数值**」。附带一条同源提醒：③ 的递推是**单方程 ARDL** 的脉冲响应，而论文 Fig. 1 的 GIRF 来自含反馈的 BPVARX 系统——两者是不同的对象，卡片现在只说「复算脉冲响应」，读者可能把它当作对 Fig. 1 的重算。
3. **`合计效应 SE` 少算了两个滞后系数之间的协方差**（`panel_wald`: `tot_se = sqrt(sum(se_i**2))`）。我核过**不影响任何已打印结论**（Part 3 的控制后卡方 0.16 远小于 5.99，SE 被低估只会把卡方**抬高**，所以「假阳性消失」是 a fortiori 成立；Part 2 的 Wald 用的是 RSS 型统计量，不走这条 SE），但这是一处会被下一个读者当真的技术不精确，应改成 `sqrt(b' V b)`。
4. **⑤ 的 ROI 算式在本卡预测的顶角处无定义**：`年避资本占用 ≈ 计划新增自营门店数 × 单店年占用资本 × (1 − a*(B_新)/a*(B_旧))`，分母 `a*(B_旧)` 恰在本卡主打交付 `CORNER_NO_OWNERSHIP = 0.0000` 时为 0。应改写为差值形式或显式规定顶角分支。

另两处**登记不阻断**：① 的 `cov(B)` / γ=2.2 / BASE_EXPOSURE 全为口径示例（卡内已声明），所以 Part 4 的 B\* 只能当**结构形状**用——①②⑤ 已经用「口径示例」这个词重复了 6 次，够了；② 场景二的价值句借用了节点交付原文而非本卡产出（见 §2 应用案例扣分理由）。

## 5. 结构契约

- 五个 `## ①…⑤` **全部二级标题** ✅；③ 标题文字 = **「③ 代码模板」** ✅；frontmatter `title/doc_type/module/topic` 齐，`source: arxiv:2508.06824`。
- ④ **6 条** wikilink：`Skill-Multivariate-Cointegration` / `Skill-DiD-Difference-in-Differences` / `Skill-Sensitivity-Analysis-Causal` / `Skill-Brand-Penetration-Modeling` / `Skill-Contribution-Margin-By-Channel` / `Skill-Marketing-Mix-Modeling` —— 逐个在 vault **恰好 1 个文件、全部 >3000 字节** ✅。**未引用卡 A**，所以任务预警的「卡 A 不在 vault」问题在本卡不存在。
- 正文反引号 ALL_CAPS 判定码 **5 个**（`CORNER_NO_OWNERSHIP` / `BRAND_ALONE_INSUFFICIENT` / `UNKNOWN_BRAND_INDEX` / `AT_OWNERSHIP_CAP` / `OWNERSHIP_JUSTIFIED`）**全部在 ③ 真实出现**（缺席集 = `[]`）✅。`header_only_numbers = []` ✅。
- ⚠️ **同步前需处理（非内容缺陷）**：frontmatter `module: 01-因果推断`，而论文 bundle 在 `papers/04-供应链/2508.06824/`。本项目既有实测规则是「`module` 等于目录名」（1275/1313），故同步时卡片必须落 `paper2skills-vault/01-因果推断/`，而台账/回执路径仍指 04-供应链——需在同步步骤显式确认，不要靠脚本猜。

## 6. 放行条件（4 条必修，均可在半小时内完成）

1. 改 ① line 66 的「任何品牌水平」为「B≥0.45 段」，并把「没有可降的幅度」改为「该段无可降幅度、0.20→0.45 段仍有 0.1331」。
2. 台账 `irf-direction` 与 `second-proxy-magnitude` 的 `evidence_type` 由 `PAPER_RESULT` 降级为推导/SIMULATION 类，并在 statement 里写明「由论文 Table 4 Panel A 系数经本卡 MA(∞) 递推得到，非论文报告数值；与 Fig. 1 的 BPVARX GIRF 不是同一对象」。
3. 台账与 ① 的「第三个品牌代理（期初加盟）」改为 **「期初加盟费 Upfront Franchise Fee（论文取其 ln）」**，locator 补到 line 821-822 与 footnote 19（line 870）；顺带把 `no-causal-design` 的「§3 方法」改「§4 Econometric modeling」。
4. ③ 的 `tot_se` 改为含协方差的 `sqrt(b'Vb)`（改后必须重跑并**确认 23 条断言与全部打印值不变**——我已实测：Part 3 控制后卡方 0.16、Part 2 的 Wald 113.59 都不受影响，所以这条不会改变结论，只是去技术不精确）；⑤ 的 ROI 算式改成顶角安全的写法。

**不需要重做的**：五维评分、③ 的运行与复现性、论文系数抄录（15/15 逐字正确）、Granger 识别边界的实验设计、台账 3 条 SIMULATION 回执（真实且可逐字节复现）。这张卡的问题都在**标签与措辞层**，不在方法与数据层。
