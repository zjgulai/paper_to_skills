# 第二轮独立复核 · Skill-Brand-Equity-Vertical-Integration-Boundary

- 被审卡片：`archive/p47-audit-blocked/Skill-Brand-Equity-Vertical-Integration-Boundary.md`
- 台账：`paper2skills-vault/papers/04-供应链/2508.06824/claim-ledger.json`
- 回执：`paper2skills-vault/papers/04-供应链/2508.06824/verification_report.md`
- 原文：`paper2skills-vault/papers/04-供应链/2508.06824/extract.txt`（1295 行，按 `\n` 计）
- 首轮审核：`review-Brand-Equity-Vertical-Integration-Boundary-20261008.md`（放行 + 4 条「同步前必修」）
- 本轮方式：只读。全部结论由现场 grep / 实跑 / 差分产生，不采信卡片与回执的自述。
- 复核时间：2026-10-08

## 总判（先说结论）

| 必修项 | 判定 |
|---|---|
| F1 ① 的顶角机制句与 stdout 对齐 | **部分修**（① 已对齐；**同一句假话仍在 ③ 的 print 里**，并被打印出来） |
| F2 两条台账降级 + 标注为推导值 | **部分修 + 引入新缺陷**（类型/标注/GIRF 区分都做到，但**改后台账写进三个论文里不存在的输入系数**） |
| F3 第三代理错名「期初加盟」+ §3/§4 定位 | **部分修**（台账 locator 的 11 个行号**逐个正确**；**① line 73 仍是「期初加盟」**，`no-causal-design.scope.subject` 仍写「§3 方法」） |
| F4 `panel_wald` 少算协方差 + ⑤ ROI 顶角无定义 | **已修**（实测确有 6 个打印值移动，无结论翻转；⑤ 改差值式且显式解释顶角） |

**整体：不可同步。** 4 条里有 3 条只改了一半，且 F2 的「半改」新造了一处伪造的溯源指针——这正是本项目清理过 53 张假 arXiv 号的那一类病。三条残留都是分钟级字面修改，修完即可复审放行。

---

## 0. 实跑与复现性（先立地基）

站点同一抽取器 `card_structure.code3_block()` 取 ③ 首块 = **376 行**（与回执自述一致），仓库根 cwd + `PYTHONPATH=仓库根`：

```
SEED 0 rc 0 len 3619 md5 f36e229f81ada89fcc48d53196527fc1
SEED 1 rc 0 len 3619 md5 f36e229f81ada89fcc48d53196527fc1
SEED 7 rc 0 len 3619 md5 f36e229f81ada89fcc48d53196527fc1
```

→ 三个 `PYTHONHASHSEED` 下 stdout **逐字节一致**，rc=0。

回执内嵌 stdout 与新鲜运行比对：

```
fresh len 3619 md5 f36e229f81ada89fcc48d53196527fc1
embed len 3619 md5 f36e229f81ada89fcc48d53196527fc1
identical: True
```

→ **回执是本次真实运行的产物**，不是抄来的。`[✓]` 在被执行块的末行（stdout 第 67 行）。

结构契约（全部现场核）：

```
H2 headings: ['## ① 算法原理', '## ② 母婴出海应用案例', '## ③ 代码模板', '## ④ 技能关联', '## ⑤ 商业价值评估']
frontmatter: title / doc_type: knowledge / module: 01-因果推断 / topic / source: arxiv:2508.06824
scan_card: {'invisible_modules': [], 'missing_modules': [], 'frontmatter_missing': [], 'hash_call_lines': [], 'code3_unmapped': False, 'header_only_numbers': []}
integrity: ('ok', '')   hash_calls_in_code3: ([], False)
```

④ 的 6 条 wikilink（已排除代码块）逐个解析：

```
Skill-Multivariate-Cointegration          files=1 sizes=[24471] OK  integrity=ok
Skill-DiD-Difference-in-Differences       files=1 sizes=[20361] OK  integrity=ok
Skill-Sensitivity-Analysis-Causal         files=1 sizes=[14160] OK  integrity=ok
Skill-Brand-Penetration-Modeling          files=1 sizes=[11705] OK  integrity=ok
Skill-Contribution-Margin-By-Channel      files=1 sizes=[14240] OK  integrity=ok
Skill-Marketing-Mix-Modeling              files=1 sizes=[28494] OK  integrity=ok
```

正文反引号里的 ALL_CAPS 判定码 5 个（`AT_OWNERSHIP_CAP`/`BRAND_ALONE_INSUFFICIENT`/`CORNER_NO_OWNERSHIP`/`GAMMA_OWN`/`UNKNOWN_BRAND_INDEX`）**全部在 ③ 真实出现**（缺席集 `[]`）。

围堵仍成立：`find` 只有归档那一份；`skill_biz_map.yaml` / `skill_ps_override.yaml` 对本卡名的命中均为 **0**；`playbook/` 无引用。**线上从未包含它，本轮也没有东西泄漏。**

---

## F1 · 顶角机制句 —— **部分修**

**① 这一侧确实改对了。** 新鲜 stdout（Part 4，行 49）：

```
    自营昂贵/国内服务            B=0.10→0.1753  B=0.20→0.1331  B=0.45→0.0000  B=0.70→0.0000  B=0.85→0.0000
```

卡片 line 66 新文案：

> 资源紧张的系统在 **B≥0.45 这一段**已被顶角钉在 0（该段全为 0.0000）……但顶角是**压缩**降幅而不是把它清零——③ 打印自营昂贵/国内服务在 B=0.10 时为 **0.1753**、B=0.20 时为 **0.1331**，到 B=0.45 才落到 0.0000。

三个数字与 stdout 逐字相等；「任何品牌水平」在 ① 里已 grep 不到。

**但同一句假话被留在了 ③ 里面，而且它会被打印出来。** `grep -n` 现场输出：

```
66   **资源方向为什么反了？③ 给出的机制是截角……（①，已改对）
440      print("    资源紧张的系统在各品牌水平都已被顶角钉在 0，本来就没有可降的幅度")
```

它出现在 stdout 第 58 行：

```
57  论文 H2 预测『资源多则效应更弱』，实测方向相反；模型给出的成因是截角：
58  资源紧张的系统在各品牌水平都已被顶角钉在 0，本来就没有可降的幅度
```

也就是说，**stdout 自己第 49 行（0.1753 / 0.1331）在 9 行之内推翻自己第 58 行**。而且降幅 0.1331 之所以不为 0，正是因为 B=0.20 不在角点上——这句 print 同时还抵消了它上面第 56 行刚打印的那个 3.41 倍的算法基础。

严重性判断：本项目已于批 22 把 ③ 的显示上限改为**无上限**（`CODE_PREVIEW_MAX_LINES = 0`），所以这一段**逐字上页面**，就在被打脸的表格下方。首轮审核把它当作「唯一一处正文与数据冲突」（§4.1），这个前提是错的——冲突有两处，只修了一处。修法：把该行 print 改成与 ① 同一口径（「B≥0.45 段已被顶角钉在 0」）。

---

## F2 · 台账降级与「推导值」标注 —— **部分修，并新造一处伪造溯源**

### (1) 六个数确实不在论文里 —— 已核实

```
1.0071     hits=0      0.0865     hits=0
1.0034     hits=0      0.0766     hits=0
100.37     hits=0      0.0099     hits=0
6.30       hits=0      3.41       hits=0
29.75      hits=0      0.4545     hits=0
58.23      hits=0      0.1331     hits=0
```

台账「论文正文与 Table 4 里这六个数一个都不出现，已逐个 grep 核实」= 真。

### (2) 新类型可辩护，校验器我跑了

`paper2skills_common/evidence.py` 读得：`LOCAL_REPRO` 固定 `L2-fixture-or-dry-run` + `scope.environment="local"` + `receipt.mode="local"`，并要求 `receipt.path` 是仓库内真实文件。现场运行：

```
target_state=None            claim_count=11 valid=True errors=0
target_state=extracted       claim_count=11 valid=True errors=0
target_state=code_created    claim_count=11 valid=True errors=0
target_state=verified        claim_count=11 valid=True errors=0
target_state=reviewed        claim_count=11 valid=True errors=0
target_state=synced          claim_count=11 valid=True errors=0
```

11 条逐条 valid。**errors=0**。这些数是把论文公布的系数在本机做确定性递推得到，`LOCAL_REPRO`（L2 本地）比 `PAPER_RESULT`（L1 公开源）严格低一级，**降级方向正确、非装饰性**；receipt 指向的文件真存在且内含打印这些数的 stdout。

「显式声明为推导值」「区分单方程 ARDL 响应 vs 论文 Fig.1 的 BPVARX GIRF」两条都做到：statement 明写「不是论文报告的 GIRF 数值……两者不是同一对象，本条不构成对 Fig. 1 的复算」，assumptions 再列一次；卡片 ① line 90 也独立说明 Fig.1 冲击单位是「残差一个标准差」（论文 line 667 逐字：`A positive shock of magnitude equal to one standard deviation of the residuals of the variable being shocked`；line 643/675 确认 Fig.1 是 generalized GIRF）。

### (3) ★ 阻断：改后的台账写进了三个论文里不存在、也不是代码所用的输入系数

`irf-direction` 的 statement 现在说数字来自

> 论文 Table 4 Panel A 的 ARDL 系数（β₁ = −0.0627、β₂ = −0.1054、φ₁ = 0.3877）

现场核：

```
### coefficients cited in ledger ===
0.3877   hits=0
0.0627   hits=0
0.1054   hits=1     -> 第 710 行：VIt−3 … 0.1054 (0.1454)  ← 这是 **Panel C（被解释变量=Media）**，不是 Panel A
### close-match sweep
"0.387" hits=0   "0.062" hits=0   "3877" hits=0   "0627" hits=0
```

而代码**真正使用**的是 Panel A 的那一列，逐个在论文里命中：

```
0.0004 hits=2  0.0019 hits=2  0.0046 hits=1  0.0632 hits=1  0.2353 hits=1  0.2855 hits=1
0.3210 hits=1  0.1005 hits=1  0.0217 hits=1  0.0391 hits=1  0.0253 hits=1  0.0100 hits=1
```

照抄论文第 704–738 行的 Panel A 可见 `VIt−1…VIt−5 = 0.0004 / 0.0019 / 0.0003 / −0.0001 / −0.0046`、`ΔMedia t−1…5 = −0.0632 / −0.2353 / −0.2855 / −0.3210 / −0.1005` —— 与代码里的 `PHI_VI` / `G_ME` **逐项一致**（首轮审核也核过「论文系数抄录 15/15 逐字正确」，这一条至今成立）。

反证很干净：

```
card code: long-run = -1.0034           （与 stdout 的 −1.0034 相等）
ledger-cited (beta1=-0.0627,beta2=-0.1054,phi1=0.3877): 5y cum = -0.2698  long-run = -0.2745
```

即：**按台账给的「输入」去复算，得不到台账声明的那六个数**（差 3.7 倍）。这条 statement 修好了「数字不在论文里」，却在同一句里塞进三个**论文里查无此数**的系数当作溯源指针。台账是本项目唯一的溯源面，这属实质缺陷而非措辞问题；本项目刚花一整轮清理过 53 张伪造 arXiv 号，同一把尺应当量它。修法：把括号里的三个数换成代码真实使用的 Panel A 系数（或直接删掉括号、只留「Table 4 Panel A 的 ΔMedia 1–5 阶与 VI 自身 1–5 阶，见 extract.txt 第 699 行起」）。

---

## F3 · 第三代理错名与章节定位 —— **部分修**

### (1) 台账 locator 的 11 个行号，逐个正确

按 `sed -n "Np"` / `grep -n`（`\n` 语义，`wc -l`=1295）现场打印：

```
  464| 3. Data and measurements
  496|     … In the robustness checks section, we replace this proxy with “Franchise Fee” as an alternative proxy of brand equity.
  556| 4. Econometric modeling
  691| 5.2. Granger causality
  699| Table 4
  756| 1969). Granger causality is a form of predictive causality that relies on a set of Wald tests …
  760| (see Table 4, Panel A). The results reveal that both proxies of brand equity - Advertising Fee (F = 2.34; p < 0.1; n = 1822) and Media
  817| 5.5. Robustness checks
  822| also serves as an indication of brand equity, Franchise Fee or the Upfront Franchise Fee,18 which is the initial one-time payment paid by
  868|     The natural logarithm of the upfront franchise fee in USD.
  870|     Evidence of Granger causality was not detected for this proxy (Franchise Fee).
```

台账里写的每一个行号都命中：`irf-direction`→699；`second-proxy-magnitude`→760 / 822 / 868 / 870 / 496；`no-causal-design`→556（§4）+ 464（并显式澄清 §3 是 Data and measurements）+ 691/756（§5.2 与其起于 756 的 predictive causality）+ 817（§5.5）。**没有一处偏移。** 第 496 行确实就是那句「在稳健性一节里换用 Franchise Fee」的前向引用（它在 §3 内预告稳健性），描述可接受。footnote 18/19 的转述逐字。

⚠ **给下一个复核者的量尺警告（我自己先踩了一次）**：`extract.txt` 含 **20 个换页符 0x0c**，`python str.splitlines()` 因此得到 **1315** 行而非 1295 行，按它取 `L[463]` 会读出完全无关的内容（我第一次就这样误判过 464/496/817「全错位」）。行号一律按 `\n` 语义用 `grep -n`/`sed -n` 取，别用 splitlines。

### (2) ★ 阻断：① 里的错名一个字没改

首轮 §6.3 明写「台账**与 ①** 的『第三个品牌代理（期初加盟）』改为『期初加盟费 Upfront Franchise Fee（论文取其 ln）』」。实测：

```
card line 73：…第三个品牌代理「期初加盟」**没有检出 Granger 因果（论文报告值）**…
grep -c 期初加盟  card=1   ledger=2（均为「期初加盟费」，正确）
```

台账改成了 `Franchise Fee（期初加盟费）` 并补了 ln 口径，**卡片 ① 仍是「期初加盟」**——而 ① 是整节渲染上页面的那一段。这正是首轮要根治的后果：读者拿「期初加盟」去论文里找，找到的是「加盟商身份/初始加盟」而不是那笔**金额**（ln 后的 upfront franchise fee in USD），概念直接错一位。

### (3) ★ 阻断（一处字面，秒改）：`no-causal-design` 只改了一半

`source.locator` 已改为「§4 Econometric modeling（第 556 行起；§3 是 Data and measurements，第 464 行）…」，但同一条记录的 **`scope.subject` 仍写 `"§3 方法 与 §5 稳健性"`**。论文里没有叫「方法」的 §3；这是同一个被裁定为缺陷的说法的第二个落点。

---

## F4 · `panel_wald` 协方差 + ⑤ ROI 顶角 —— **已修**

### (1) 代码确实用了完整协方差矩阵

卡片 line 230–233（=代码 line 104–108）：

```python
    # 合计是系数的线性组合，SE 必须含滞后系数之间的协方差；sum(se_i^2) 只在正交时成立
    cvec = np.zeros(Fu.shape[1])
    cvec[idx] = 1.0
    tot_se = float(np.sqrt(max(cvec @ V @ cvec, 0.0)))
```

`V = pinv(Fᵤᵀ Fᵤ)·(rss_u/dof)` 是完整的系数协方差矩阵，`c` 是对两个滞后系数取 1 的指示向量 → 是 `sqrt(cᵀVc)`。

### (2) 影响面：我把旧行原样装回 /tmp 的副本，逐行 diff

```
=== LINE DIFF (OLD -> NEW) ===   （仅 6 个 hunk，其余逐字相同）
25  - 合计效应 = -0.4768 (SE 0.0329) …                 + …(SE 0.0332)…
29  - T=18  … 偏差 +0.0132  SE 0.0329                  + …  SE 0.0332
30  - T=9（论文量级） … 偏差 +0.0732  SE 0.0494        + …  SE 0.0522
31  - T=6  … 偏差 -0.0757  SE 0.0614                  + …  SE 0.0677
39  - 假阳性合计效应 = -0.9160 (SE 0.0328)             + -0.9160 (SE 0.0300)
40  - 品牌滞后合计 = -0.0152 (SE 0.0374)，卡方 = 0.16  + -0.0152 (SE 0.0386)，卡方 = 0.15
```

两版 rc 都是 0。移动的只有 SE 与那一个卡方：**Wald（113.59 / 224.72 / 50.81 / 38.15 / 802.08 / 6.49）、点估计、偏差、Part 4 全部顶角读数一个都没变**。注意第 39 行的 SE 是**变小**（0.0328→0.0300）——那里的滞后系数协方差为负，说明旧公式既会低估也会高估，不是单向保守。

### (3) 三项确认

- **(a) ①②⑤ 引用的值仍与 NEW stdout 或论文一致。** 关键的一条：① line 71 现写「塌到 **−0.0152**、卡方 **0.15**」→ 与新 stdout 逐字相等，**没有残留 0.16**。全库扫 `0.0329 / 0.0374 / 0.0328 / 0.0494 / 0.0614` 在卡片/回执/台账中命中 **0**；`0.16` 在卡片命中 0（台账命中 1 处，是 `common-driver-breaks-it` 的 assumption 里「只加方差时该卡方读数为 0.16」这句**有意的对照说明**，实测 (−0.0152/0.0374)²=0.1652→打印 0.16，说法成立）。①②⑤ 没有引用任何 SE 数字。
- **(b) 23 条断言，条数不变、全部通过。** `assert` 计数 = **23**，两版 rc 均 0。（首轮说「确认 23 条断言与全部打印值不变」——**打印值不变**这半句是首轮自己写错的验收标准：实测确有 6 个打印值移动。作者按新值同步了正文，这才是正确处置。）
- **(c) 无结论翻转。** 对照代码自己打印的临界值 5.991/9.210：新 0.1551 / 旧 0.1652 都 ≪ 5.991 → 「假阳性消失」不变；Wald 113.59、50.81 ≫ 9.210；802.08、6.49 均在 5.991 同侧。

### (4) ⑤ 的 ROI 算式：顶角处有定义

```
算式：年避资本占用 ≈ 门店总数 × 单店年占用资本 × (a*(B_旧) − a*(B_新))（差值式）。
为什么不用比值式 (1 − a*(B_新)/a*(B_旧))：本卡主打的交付正是 a*(B_旧)=0 的 CORNER_NO_OWNERSHIP 顶角，
比值式在那里分母为 0 而无定义；差值式在顶角自然给出 0，即「已经没有自营可避」，与 ③ Part 4 的读数一致。
```

不是悄悄除零，而是**显式点名顶角并解释其含义**；量纲自洽（`a*`∈[0,1] 是自营份额，门店总数×单店年占用资本=资本总量，×Δ份额=避开的资本占用）。并配了「单店年占用资本必须用本卡 `c` 换成企业口径重算后才有金额；本卡不承诺金额」——与本卡 `L/F/c/γ` 全为口径示例的事实一致。形状引用值（0.4545 / 0.1331 / B*=0.7895 / 0.4044）逐项对上 stdout 第 56、48、50 行。**F4 判已修。**

---

## 数字可溯源性（①②⑤ 全量扫）

164 个（节, 数值, 行）三元组，按「在 stdout / 在代码里是字面量 / 在论文里」分类：

```
①  stdout 39 · stdout+code 4 · stdout+code+paper 19 · stdout+paper 3 · code 1 · paper 4
②  stdout 14 · stdout+code 4 · stdout+code+paper 10 · paper 1 · （三者皆无）1
⑤  stdout 9  · stdout+code 1 · stdout+code+paper 8  · paper 1
```

**未溯源清单：只有 1 项** —— ② line 103 的 `0.58`（与它同句的 `0.14` 属同一处，被论文的 `(0.1454)` 巧合命中）。该句自标「**口径示例，非企业实测**」，不构成数字承诺，可接受。

仅来自论文的值全部逐条核到：`9.26%`（line 740 `Adjusted R-square 9.26 %`）、`9151`（line 119/471）、`2001–2009`（line 470）、`44 industries`（line 860/1071）。① 的四条边界条件也全部对上原文：`H2 : The negative effect … is weaker in franchise systems with more resources.`（line 409）+「contrary to the theorized effect (H2), firm resources positively…amplify」（line 793/807）、H3「weaker in international franchises than in domestic … in support of H3」（line 812）、H5「weaker in retail franchises than in services franchises」（line 811）、H4「did not find any moderating effect for chain size (H4)」（line 813）。首轮列的六条「未验证项」逐字可回原文（残差标准差=667；机制链=1077；分组检验局限=866 footnote 17；另两种行业口径无行业效应=863-864 footnote 16；后向整合+沃尔玛/亚马逊轶事=1082-1083）。

---

## 缺陷表

### 阻断（同步前必须关闭，共 4 条，全部为字面级）

| # | 位置 | 缺陷 | 证据 | 修法 |
|---|---|---|---|---|
| B1 | 卡片 ③，card line 440 → stdout line 58 | 「资源紧张的系统在各品牌水平都已被顶角钉在 0」被同一次运行的 stdout line 49（0.1753 / 0.1331）当场推翻；F1 只改了 ① | diff 两行同现于 stdout | print 改为「B≥0.45 段已被顶角钉在 0」，与 ① 同口径 |
| B2 | 卡片 ① line 73 | 第三代理仍名「期初加盟」，正确概念是 **Franchise Fee / Upfront Franchise Fee（ln of USD）**；首轮 §6.3 要求台账**与 ①** 双改，只改了台账 | `grep -c 期初加盟 card=1 ledger=2`，台账两处均为「期初加盟费」 | ① 改为「期初加盟费（Upfront Franchise Fee，论文取 ln）」 |
| B3 | 台账 `irf-direction`.statement | 溯源指针写了三个论文里不存在的输入系数 β₁=−0.0627 / φ₁=0.3877（0 hits）、β₂=−0.1054（唯一命中在 **Panel C** 第 710 行）；按这三个数复算得 −0.2698/−0.2745，得不到本条声明的 −1.0071/−1.0034 | `grep -c -F` + 现场递推 | 换成代码真实使用的 Panel A 系数（VI 1–5 阶 0.0004/0.0019/0.0003/−0.0001/−0.0046；ΔMedia 1–5 阶 −0.0632/−0.2353/−0.2855/−0.3210/−0.1005，extract.txt 第 699 行起） |
| B4 | 台账 `no-causal-design.scope.subject` | 仍写「§3 方法」；论文 §3 是 Data and measurements（464），模型在 §4（556）。locator 已改，subject 未改 | 同区两次 `grep -n` | 同改为「§4 Econometric modeling 与 §5.5 Robustness checks」 |

### 非阻断（登记，不拦同步）

| # | 位置 | 事项 |
|---|---|---|
| N1 | ① / ③ Part 4 | 「资源充裕」=自营单位成本 45、「资源紧张」=成本 120，是**本卡把成本参数翻译成资源丰裕度**的建模选择；① 关键假设与台账 `governance-solve-boundary` 的 assumptions 只声明 `L/F/c/γ` 为口径示例，未列这条映射。建议在关键假设补一句 |
| N2 | frontmatter `module: 01-因果推断` vs bundle `papers/04-供应链/2508.06824/` | 首轮 §5 已提，属同步步骤而非内容缺陷；同步时必须显式把卡落 `01-因果推断/`，台账/回执路径留在 04，别让脚本猜 |
| N3 | ② line 103 `0.14 / 0.58` | 未溯源，但同句自标「口径示例，非企业实测」，可接受 |
| N4 | 台账 `LOCAL_REPRO` 语义 | 「repro」字面暗示复现论文结果，而论文从未报告该数；现有 statement+assumptions 已三次声明非论文值，类型分级（L1→L2）实质正确，不必再动 |
| N5 | 工具链 | `extract.txt` 含 20 个 0x0c，`str.splitlines()` 读出 1315 行会造成假「行号全错位」。行号一律按 `\n` 用 `grep -n`/`sed -n` 取（本轮我自己先中一次） |

---

## 逐条必修判定（复述）

- **F1：部分修。** ① 的措辞与 stdout 逐字对齐（0.1753 / 0.1331 / B≥0.45 全 0.0000），这一半是真的；但同句假话仍在 ③ 的 print 里并被打印（B1），在 ③ 现已完整渲染的站点上是用户可见面。
- **F2：部分修，且改出新的实质缺陷。** 六个数确实 0 命中、类型确实降级且校验器 `errors=0`、确实写了「推导」并区分了 ARDL 响应与 Fig.1 GIRF；但新写的输入系数是查无此数（B3）。
- **F3：部分修。** 台账 11 个行号全部正确（含 §3/§4 澄清与 footnote 18/19），① 的错名与 scope.subject 的「§3 方法」未改（B2/B4）。
- **F4：已修。** 协方差项真实生效（6 个打印值移动，含一处 SE 反而变小），正文与台账按新值同步（0.16→0.15 已入 ①，旧值只作对照说明保留），23 条断言全通过、无结论翻转；⑤ ROI 改差值式并在正文点名顶角，量纲自洽。

## 最终结论

**不可同步** —— 4 条必修中 F1/F2/F3 各留一条残留、且 F2 新造一处伪溯源（B1–B4）；四条均为字面级修改，改完需重跑 ③ 三种子复现 + 台账校验 + ①/③ 与 stdout 的逐串回读后复审，预计仍可放行。
