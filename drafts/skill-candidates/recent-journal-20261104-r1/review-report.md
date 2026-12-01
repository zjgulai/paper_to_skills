# 审核报告（首轮）· Skill-Returnless-Partial-Refund-Policy

- **卡片**：`drafts/skill-candidates/recent-journal-20261104-r1/project-root/paper2skills-vault/23-运营财务/Skill-Returnless-Partial-Refund-Policy.md`
- **代码**：`drafts/skill-candidates/recent-journal-20261104-r1/project-root/paper2skills-code/operations_finance/returnless_partial_refund_policy/`（`model.py` / `example.py` / `test_model.py` / `__init__.py`）
- **论文**：Fang, Wu, Yuan & Zhang (2026), "Returnless Partial Refunds: A Large-Scale Field Experiment in E-Commerce", *Marketing Science*, DOI 10.1287/mksc.2025.0618；冻结主文提取文本 78,837 字符；原始 PDF 与在线附录 A–D 未取得
- **台账**：同目录 `claim-ledger.json`（`candidate_id: recent-journal-20261104-r1`，20 条：11 PAPER_RESULT / 1 LOCAL_REPRO / 1 SIMULATION / 2 BUSINESS_ASSUMPTION / 5 UNKNOWN）
- **审核身份**：独立复核者，未参与本卡萃取；本轮首查
- **审核日期**：2026-11-05
- **被审快照哈希**（均已与 `bundle-manifest.json` 逐项比对一致）：
  - 卡片 `1c6d223a199c23f256bc717a4e113ec5103801e2f37066a17962275778dfcc03`
  - `model.py` `41140c4f11bed95ae0e696a6ac8a660ba0a374c4b9fbae424a7635da9a9ba0c5`
  - `test_model.py` `e2fec90eca079093da7c02efee52345d9dd53f9e4d01c66ac43a981d59fbbe99`
  - `claim-ledger.json` `8b03ec46130bbb541791061c9e32b5fa17bdff55d157baaec154ac7aef468085`
- **证据门禁**：`pass`（validator 结构性通过；内容层 caveats 见 §1.4）

---

## 总体评分

| 维度 | 权重 | 分数 | 加权 |
|---|---|---|---|
| 证据门禁（Step 2） | 门禁 | **pass**（`valid: true`, `gate_status: pass`, 20 claims, `errors: []`） | — |
| 算法原理 | 25% | **7/10** | 1.75 |
| 应用案例 | 25% | **7/10** | 1.75 |
| 代码模板 | 25% | **7/10** | 1.75 |
| 技能关联 | 10% | **7/10** | 0.70 |
| 商业价值 | 15% | **7/10** | 1.05 |
| **总分** | | **7.00/10** | |

**代码维单项**：7/10，达到 ≥7 硬门，但没有余量。**总分 7.00**，达到 ≥7。**各维均 ≥6**。

## 结论：**通过（擦线，有条件）**

五维门槛全部满足，但这是**阈值上的通过，不是干净通过**：代码 7/10 恰好压线，§4 的 5 项 P1 必须在同步前修完。若把 MasterPrompt 强制项「① 必须写明原学科/领域与降维理由」按缺项扣到 6/10，则总分为 6.75，应阻断；本审核按五维核心判据给 7/10，并把该缺项列为 P1，因此结论是**有条件通过**。本报告不改变卡片、代码、台账，不执行同步或发布。

---

## 1. 实跑验收（不采信既有回执）

### 1.1 单元测试

在 `project-root` 下执行：

```bash
python3 -B paper2skills-code/operations_finance/returnless_partial_refund_policy/test_model.py
```

结果：**rc=0，34 项全部通过**，`Ran 34 tests in 0.030s`，仅标准库，无网络、无外部依赖。`test_` 方法数经 `grep -c` 复核为 **34**，与卡片 ③ 的「34 项单元测试」一致。

### 1.2 演示

```bash
python3 -B paper2skills-code/operations_finance/returnless_partial_refund_policy/example.py
```

结果：**rc=0**，关键输出：

| 项 | 值 |
|---|---|
| 合成客户数 | 4,000 |
| 真实 ITT（总 NTV） | 0.7185 |
| 估计 ITT | 0.5412 ± 0.4166（95% CI −0.2753 ~ 1.3576） |
| `NTV 是否等于利润` | `False` |
| 阶段效应 high / low | −0.0695 ± 0.5713 / 1.1506 ± 0.6063 |
| Wald 比（示意） | −1.0259 |
| 校准 | `best_alpha=0.333`, `best_payoff=21.757708`, `baseline_payoff=22.564`, `gain_vs_baseline=-0.806292`, `boundary_optimum=False` |
| 计入 0.80 元/单核验成本后的收益 | 21.4913 |

`example.py` 的 stdout 与 `receipts/simulation-itt-recovery.json` 的 `output_sha256=59dad16188b1fb1edfa035ba0e71758cd8744497a0874aedc3a645472baa757b` **逐字节一致**（我复算的 SHA256 完全相同）。

### 1.3 卡片 ③ 首个 python 代码块

从 `## ③ 代码模板` 抽出唯一一个 python 代码块（73 行 / 2,389 字符），保存到 `/tmp/review_card_code_block_20261105.py` 后独立执行：

```text
传统退货 NTV/单 : 7.34
部分退款 NTV/单 : 12.02
差额/单         : +4.68（NTV，不是利润）
路由示例        : human_review policy_eligible
[✓] 最小内核自检通过
```

**rc=0**，无占位符、无外部依赖，块本身可运行。该块的 7.34 / 12.02 / +4.68 与卡片 ⑤ 表格的单均 NTV 一致。

### 1.4 证据台账门禁

在仓库根 `/Users/pray/project/paper_to_skills` 执行：

```bash
python3 paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py \
  --root /Users/pray/project/paper_to_skills/drafts/skill-candidates/recent-journal-20261104-r1/project-root \
  --ledger "paper2skills-vault/papers/23-运营财务/10.1287-mksc.2025.0618/claim-ledger.json" \
  --expected-candidate-id recent-journal-20261104-r1 \
  --target-state reviewed --json
```

结果：

```json
{
  "schema_version": "paper2skills.claim-ledger.v1",
  "valid": true,
  "gate_status": "pass",
  "target_state": "reviewed",
  "claim_count": 20,
  "errors": []
}
```

RC=0。结构性门禁通过，但有三条内容层 caveat：

1. **测试回执的 `output_sha256` 不可复现**。`receipts/local-repro-unit-tests.json` 记录 `a16644b9...`（`Ran 34 tests in 0.032s`）；我实跑 0.030s，哈希 `5f91f7d7...`；连续 5 次运行的哈希随 `Ran 34 tests in X.XXXs` 行变化（0.029–0.035s）。测试本身 34/34 通过是事实，但回执哈希不是稳定证据。`example.py` 回执的哈希稳定，且与我实跑一致。
2. **两条 locator 的字符区间略短**。`r1-immediate-ntv` 的 `char 32647-32907` 只覆盖 Table 2 标题与表头，系数 0.633 / −0.352 / −0.277 在 @32976 之后；`r1-subsequent-30d` 的 `char 47951-48211` 只覆盖 Table 5 标题与表头，系数 1.916 / 0.251 / −0.046 / 1.711 在 @48231 之后。表名正确，区间需放宽。
3. **完整资源 G0 仍为 blocked**。`bundle-manifest.json` 的 `source_freeze.g0_status: blocked`、`freeze-audit.json` 的 `resource_readiness: blocked`、`original_pdf_verified: false`、`appendices_verified: false` 均未改变；台账的 5 条 UNKNOWN（附录 A–D、数据、作者代码）都正确设置 `supports_candidate_verification: false`，没有用于通过结论。本审核的通过只覆盖冻结主文可核对的部分，不覆盖附录依赖项。

### 1.5 论文数字与说法抽查（对 `paper-text.txt`）

我没有采信 `verification_report.md` 的结论，逐项在冻结文本中复核：

| 声明 | 卡片/台账位置 | 论文文本 | 判定 |
|---|---|---|---|
| NTV = V[1 − r_a·α − r_s(1+c−s)] | 卡片 ① | @25191–25226 式 (1)(2)；@27038–27833 符号说明 | 成立 |
| NTV 不含商品成本、不是利润 | 卡片 ①/⑤；台账 `r1-ntv-definition` | @58465–59498 Table 8 注释与正文「net transaction value does not account for the margin on incremental spending」 | 成立 |
| 853,521 名客户 | 台账 `r1-design-randomized` | @19733 | 成立 |
| 当期 NTV −0.277 | 台账 `r1-immediate-ntv` | @33000 Table 2 Panel A | 成立（表值；0.633−0.352=0.281，因四舍五入不等于 0.277，台账未强行相加，正确） |
| 30 天合计 1.44 | 台账 `r1-total-30d`；卡片 ⑤ | @4041 / @58076 | 成立 |
| 90 天合计 4.41 | 台账 `r1-horizon-90d` | @4077 / @63562 | 成立 |
| 后续 30 天 1.711，由 1.916 / 0.251 / −0.046 构成 | 台账 `r1-subsequent-30d` | @48231–48264 Table 5 | 成立 |
| 15.5% 后续退货请求 | 台账 `r1-strategic-behavior` | @10647 | 成立 |
| 41% 校准值、仅看当期 6% | 台账 `r1-calibration-41` | @62482（41%）、@62104（6%） | 成立 |
| ITT 分母为全部被分配客户 | 卡片 ①；台账 `r1-estimand-itt` | @25236「averaged across treatment group customers who do and do not receive an offer」 | 成立 |
| 阶段作工具仅限收到 offer 的处理组 | 卡片 ①；台账 `r1-iv-scope-treated-offer` | @39428「restricted to treated customers who received a returnless partial refund offer」 | 成立 |
| 35% 毛利率下 0.19 美元利润 | 台账 `r1-total-30d`；卡片 ⑤ | @58076–58188 Table 8 row (4) 与注释 | 成立（是论文的 back-of-the-envelope 值，不是 NTV 的直接折算） |

**没有发现把论文结果说大、说成复现、或把 NTV 说成利润的表述。** 卡片 ③ 明写「独立实现，不是论文复现」；台账 `r1-author-code` 为 UNKNOWN；卡片 ①/⑤ 两处明写 NTV 不是利润；卡片 ⑤ 说「本卡不给出利润数值」；台账 `skill-roi-maternal-baby-example` 与 `skill-safety-claim-routing` 都是 `BUSINESS_ASSUMPTION` / `L0-unverified`。这一点是实打实的优点。

---

## 2. 五维逐项判据

### 2.1 算法原理 7/10

**成立的部分**

- **不是复制摘要**：① 用自己的话把退货写成「可评估的收益结构」，用 NTV + LCV 组织，公式与论文式 (2) 结构一致。
- **数学直觉清楚**：`NTV = V[1 − r_a·α − r_s(1+c−s)]` 后逐符号解释 `V/α/r_a/r_s/c/s`，并给出「α 越高，接受率越高、寄回越少，但退款支出与策略性索赔也越高」的三方权衡。
- **关键假设有写**：分配可随机、裁定规则稳定、个体间无干扰。
- **通俗性**：业务人员能理解「把退货当收益结构而不是客服话术」。
- **ITT 分母**：明确写「分母为全部被分配客户，而不是收到或接受 offer 的人」，与论文 @25236 一致。
- **IV 范围**：明确写「仅限收到 offer 的处理组」，与论文 @39428 一致。
- **NTV ≠ 利润**：① 末尾明写「不含商品成本，不等于利润」，这是本卡最关键的防误导句。

**扣分点（3 分）**

1. **缺 MasterPrompt 强制项：原学科/领域 + 对母婴跨境的「降维」理由。** `MasterPrompt.md` 的「质量要求 / 算法原理 / 【新增规范】非共识与跨学科迁移」明确要求写明该算法原本属于哪个学科/领域，以及为什么能对母婴跨境形成「降维打击」或「反直觉解法」。卡片 ①（line 17）全文没有出现「营销科学 / 服务运营 / 收益管理 / 运筹 / 跨学科 / 降维」等任何字样；我用 `grep` 检查 `① 算法原理` 段，命中集合为空。① 恰好 300 个非空白字符，已经顶格，说明作者把预算全给了公式，没给这条强制项。
2. **缺 IV 的排除性假设。** ① 写了「阶段作工具变量」「仅限收到 offer 的处理组」，但没写「阶段只通过退款比例 α 影响结果（exclusion restriction）」这一工具变量成立的核心条件。论文 @39428 与 @47443 明确说「Under the instrumental variables identifying assumptions」；代码 `model.py:358-362` 的 `wald_ratio` docstring 反而写了「只有当工具与 α 相关、且只通过 α 影响结果时才成立」。卡片正文缺，代码注释有，属于正文与实现的假设披露不一致。
3. **「NTV 只扣退款与处理成本」的措辞略粗**：公式里有残值 `s`（`− r_s(1+c−s)`），这句话容易被读成「不扣残值」。不是实质错误，但应改成「NTV 扣退款、处理成本并计入残值，不含商品成本」。

**为什么不是 6**：① 的四项核心检查（非复制、数学直觉、关键假设、通俗）都成立，且 ITT/IV/NTV 三个易错点写对了。缺的是 MasterPrompt 的附加项，不是核心解释失败。7/10 是「良好但有强制缺项」，不是「勉强及格」。

### 2.2 应用案例 7/10

**成立的部分**

- **场景一具体且与母婴强相关**：硅胶辅食勺、奶瓶密封圈，单价 30–60 元，回运+质检接近残值；业务痛点具体（固定损失、客户打包麻烦、差评来自体验）。这不是「可应用于用户增长」式泛泛之谈。
- **数据要求可执行**：脱敏订单号、随机分组、退款比例与退款额、处理/回运/残值成本、初始退货原因与证据类型、30/90 天后续成交与随后退款、随访截止日；并强调金额单位与归因窗口全表一致。
- **预期产出有量化字段**：政策 ITT 与 95% 区间、退款支出与处理成本分解、后续净交易价值、策略性索赔分层、每张订单的「自动政策 / 转人工」路由。
- **三轨验证齐全**：成本（回运、质检、折旧、客服工时）、合规（法定退货权、平台政策、数据授权；部分退款不能替代法定权利）、风险（安全缺陷、召回、卫生与污染、疑似假冒一律转人工；高频索赔单独标记但不直接拒赔）。风险轨是母婴品类特有的，写得好。

**扣分点（3 分）**

1. **场景二不够母婴、不够跨境**：`Skill-...md:28-33` 只写「大促后集中退货」「客服凭经验给补偿」「按原因与价格带校准」，没有出现任何母婴品类、跨境平台（Amazon / TikTok Shop / 独立站）、跨境物流或海外仓。按评分口径「场景相关性」只能给 6 左右。场景一拉高了均分，但场景二本身是通用电商场景。
2. **② 的业务价值没有量化**：场景一写「把固定损失变成两种可比较方案」，场景二写「让补偿预算与后续客户价值挂钩」，都没有金额、比例、区间或决策阈值。⑤ 有量化，但 ② 的评分项「业务价值量化」本身是空的。
3. **「策略性索赔分层」是空头支票**：②（line 25）把「策略性索赔分层」列为预期产出，④（line 125）说「本卡输出策略性索赔分层」；但代码里只有 `route_claim`（安全/证据不清/30 天 ≥3 次转人工），没有任何按原因、价格带、时间间隔分组计算批准率/索赔率的函数。`grep -Rni "strateg|分层|approval|tier|price"` 在代码里只命中 `prior_claims_30d` 的路由判断，没有分层实现。这是 ②/④ 与代码的直接不一致。
4. **② 的数据要求漏了 IV 需要的字段**：① 说 IV 仅限收到 offer 的处理组，但 ② 只写「退款比例与退款额」，没有「是否收到 offer」和「首次 offer 的退款比例（不是实际退款额/订单额）」。按这份数据清单采数，无法复现论文的 IV 口径。

**为什么不是 6**：场景一的质量、数据要求的颗粒度、三轨验证的完整性都在 7 以上；场景二和「分层」缺口把它拉到 7。若把场景二单独评分，是 6；整体 7 是合理的。

### 2.3 代码模板 7/10

**成立的部分**

- **完整可运行**：`model.py` 604 行、`test_model.py` 442 行、`example.py` 213 行、`__init__.py` 35 行；34 项测试全过；仅标准库；`python3 -B` 直接跑。
- **测试不是凑数**：覆盖 NTV 定义、数据校验（重复 ID、负金额、退款超额、非布尔 treated、未知阶段、空输入）、ITT 恢复已知真值、ITT 分母（100 处理 + 100 对照、仅 40 人收到退款仍 200 观测）、per-protocol 高估、HC1 尺度、阶段效应精确恢复与阶段主效应控制、Wald 比精确线性关系、常数/弱工具拒绝、校准内点/边界/区间外拒绝、核验成本扣除、安全/证据不清/高频索赔路由、固定种子确定性。测试设计有真实断言，不是恒真。
- **输入输出定义清楚**：`CustomerRecord`、`Interval`、`ResponsePoint`、`CalibrationResult` 都是 dataclass；`to_dict()` 输出字段明确；`validate_records` 在估计前拒绝结构性错误，不静默修补。
- **代码风格一致**：全量类型注解、`from __future__ import annotations`、命名清晰、无外部依赖。
- **关键注释解释「为什么」**：例如 `model.py:454` 说明「论文的 NTV 不含逐单核验成本，本地若有人工/模型核验成本，必须传入 `claim_handling_cost` 显式扣除」；`model.py:358-362` 说明 Wald 比成立条件；`_interpolate` 明确「不做区间外外推」。这些是有价值的注释。
- **卡片 ③ 内联块可独立运行**，且与 ⑤ 的单均 NTV 数字一致。

**扣分点（3 分）**

1. **`example.py` 的控制组 DGP 不是论文的传统退货模型（最实质）**。`example.py:71-72` 写 `control_refund = 0.0`，`:88` 写 `outcome_control = order_value - control_refund - control_processing + subsequent_base`。论文的传统退货 NTV 是 `V[1 − r_s(1+c−s)]`：客户寄回时平台退全额 `V`、 incur `cV`、拿回残值 `sV`，净额为 `V(s−c)`；代码的控制组在寄回分支只扣 `cV`，没有扣 `V`、也没有加 `sV`，等于把控制组高估了 `V(1−s)`。处理组未接受 offer 的分支（`:76-80`）同样只扣 `cV`，没有按传统退货退全额。`traditional_payoff` / `policy_payoff` 本身是对的，但 `simulate_study` 没有用它们。结果是 `true_itt_total_ntv=0.7185` 不是论文口径的 NTV ITT；`test_itt_recovers_simulated_potential_outcome_truth` 只证明「OLS 能恢复这个 DGP 的真值」，不能证明 DGP 符合论文的经济模型。`simulate_study` 的 docstring 还写「按主文的三个结果分支生成客户级观测」，与实现不符。
2. **`offered_refund_ratio` 名不副实，IV 示例用错了变量**。`model.py:90-95` 的 `offered_refund_ratio` 实际是 `refund_amount / order_value`，即**已实现退款比例**；论文的 IV 用的是**首次 offer 的退款比例 α_i**（@39428），对未接受 offer 的处理组客户，offer 比例仍是 50%/30%，而不是 0。`example.py:167` 用 `record.offered_refund_ratio` 作为 endogenous，`example.py:165` 只筛 `record.treated`，没有 `received_offer` 字段；因此示例的「Wald 比」不是论文的 IV 口径。卡片 ① 写对了「仅限收到 offer 的处理组」，代码数据模型却无法表达「收到 offer 但未接受」的 α_i。`CustomerRecord` 需要新增 `received_offer: bool` 与 `offered_refund_ratio: float | None`，并将现有属性改名为 `realized_refund_ratio`。
3. **内联最小内核缺 LCV**。卡片 ① 明写「期望收益 = NTV + LCV」，但 ③ 的 `policy_payoff`（line 65-75）只返回 NTV，`traditional_payoff`（line 78-82）也不含 LCV；块名却叫 `policy_payoff`，与 `model.py:439-471` 的完整 `policy_payoff`（含 `long_term_value`）同名不同义。读者只跑 ③ 会把决策停在 NTV 上，而论文的核心结论恰恰是 LCV 把即期损失翻正。完整代码有 LCV，但第一段可运行代码没有，这是可预见的误用。
4. **测试回执哈希不稳定**（见 §1.4）；另外 `test_model.py` 没有一条测试直接校验「DGP 控制组 = `traditional_payoff`」，所以上面的 DGP 缺陷没有被测试抓住。

**为什么不是 6**：核心模型、34 项测试、输入输出、风格、注释都在 7–9 分区间；DGP/IV/LCV 是 demo 与数据模型层的问题，不是核心估计器错误。7/10 是「代码质量合格，但 demo 与论文口径有实质偏差，必须在同步前修」。

### 2.4 技能关联 7/10

**成立的部分**

- **数量达标**：3 条 wikilink，达到「≥3 个真实存在的 Skill」的最低要求。
- **三条都真实存在且非空卡**（在 live vault 中逐个核对）：
  - `paper2skills-vault/23-运营财务/Skill-Refund-Rate-Financial-Impact.md`，8,024 字节
  - `paper2skills-vault/04-供应链/Skill-Return-Value-Recovery-Auction.md`，8,152 字节
  - `paper2skills-vault/19-风控反欺诈/Skill-Return-Fraud-Detection.md`，13,058 字节
- **前两条逻辑强**：
  - 前置 `Skill-Refund-Rate-Financial-Impact` 提供退货率成本结构，正好是本卡 `c`、`s` 的输入；该卡 ① 有「全链路退款成本分解」（FBA 退货处理费、折旧、跨境运费、BSR 等），不是装饰性链接。
  - 延伸 `Skill-Return-Value-Recovery-Auction` 处理「已经退回的货怎么变现」，与本卡「是否让客户留下」边界清楚，互补关系成立。
- **第三条方向对**：`Skill-Return-Fraud-Detection` 用 GNN 做退货欺诈识别，与本卡「策略性索赔」主题相邻；卡片还写了「以本卡预算约束为上限，不以识别结果直接拒赔」，这条治理约束是好的。

**扣分点（3 分）**

1. **第三条链接的「本卡输出策略性索赔分层」不成立**（同 §2.2 第 3 点）。`route_claim` 只输出 `human_review` / `policy_eligible` 两个路由值，不是分层；④ 的关联逻辑建立在一个未实现的输出上。逻辑方向可以保留，但措辞必须改成「本卡输出高风险索赔标记」，或者补一个真正的分层函数。
2. **只有 3 条，且没有把 `Skill-Refund-Rate-Financial-Impact` 与本卡的「处理成本 c / 残值 s」做成字段级映射**。该卡有成本分解，本卡有 `processing_cost_rate` / `salvage_rate`，可以写一句「把该卡的成本项映射到本卡的 `c`、`s`」，现在只是「先能算出成本结构」的泛化表述。
3. **关联没有给出组合时的输入输出契约**：例如 `Skill-Return-Fraud-Detection` 输出什么字段、本卡如何用它做分层、阈值谁定；现在只有一句「组合时以本卡的预算约束为上限」。按「前后置合理性」只能给 7。

**为什么不是 6**：3 条真实链接、前两条逻辑扎实、第三条方向不反，最低要求满足；扣在第三条的 overclaim 和契约缺失。

### 2.5 商业价值 7/10

**成立的部分**

- **ROI 有算式，不是形容词**：`Skill-...md:133-137` 的表格可逐项复算：
  - 传统单均 NTV = 45×(1−0.62×1.35) = 7.335 ≈ 7.34
  - 部分退款单均 NTV = 45×(1−0.55×0.40−0.38×1.35) = 12.015 ≈ 12.02
  - 月 NTV = 7.34×1,200 = 8,808；12.02×1,200 = 14,424；差额 4.68×1,200 = 5,616
  - 后续 LCV +0.30/单 × 1,200 = 360；合计 5,616+360 = 5,976
  全部算术正确。
- **口径标注清楚**：标题写「示例假设，不是论文结果，也不是已验证的客户收益」；末尾写「本卡的商业数字全部标记为 `BUSINESS_ASSUMPTION`，不能用于对外承诺」；台账 `skill-roi-maternal-baby-example` 是 `BUSINESS_ASSUMPTION` / `L0-unverified`，`supports_candidate_verification: false`，有 `next_evidence`。
- **不把 NTV 当利润**：⑤ 明写「这不是利润」「本卡不给出利润数值」「论文 Table 8 在 35% 毛利率下把 1.44 美元 NTV 折成 0.19 美元利润，折算关系并非直接相乘」。这句话是加分项，很多同类卡会在这里过度外推。
- **实施难度与优先级有理由**：3/5 的理由是「经济式与估计都不复杂，难点在随机分组、成本拆分与 30/90 天随访同口径」；4/5 的理由是「退货成本是确定发生的损失，可先小流量随机验证；母婴品类有安全/卫生边界，不能全自动放量」。评分与依据一致。
- **实施成本有量级**：3–5 人日开发；3% 转人工 × 1,200 单 × 8 分钟 ≈ 4.8 小时/月 ≈ 5 小时。数字自洽。

**扣分点（3 分）**

1. **这是「NTV 增量预估」，不是「ROI」**：⑤ 没有把 3–5 人日开发成本和每月 5 小时人工复核成本货币化，也没有把 NTV 乘毛利率折成利润；标题叫「ROI 预估」但表里是毛 NTV 增量。卡片自己说「净收益必须用自家毛利率与人力成本重算」，所以不是误导，但按「ROI 预估依据」只能算部分成立。
2. **正例与代码演示的符号相反，且没有解释**：卡片 ⑤ 的示例是 +5,976 元/月；`example.py` 的校准输出是 `gain_vs_baseline=-0.806292`（部分退款的最优 payoff 21.76 低于传统 22.56）。两组参数不同（45 元/α=0.40/接受率 0.55/寄回率 0.38 vs 28 元/α=0.333/接受率 0.333/寄回率 0.575/LCV 18），但卡片没有说明差异，读者跑代码会看到「政策更差」，读卡片会看到「政策更赚」。这不是数据造假，是示例选择与口径披露不足。
3. **示例参数没有锚到论文的阶段结果**：论文的即期 NTV 总体是 −0.277 美元（高退款阶段 −0.90，低退款阶段 +0.10），而卡片示例的即期 NTV 差额是 +4.68 元/单；这是不同市场、不同品类、不同参数的假设，但卡片没有写「本示例的即期为正，与论文总体即期为负不矛盾，因为参数不同」，容易被误读成论文结果的本地化。
4. **「1.44 美元 NTV 折成 0.19 美元利润」措辞略松**：论文原文是「Because net transaction value does not account for the margin on incremental spending, we also provide an illustrative profit calculation: assuming a 35% gross margin ... 0.19」，不是「把 1.44 折成 0.19」。卡片后半句「折算关系并非直接相乘」已经纠偏，但前半句仍可更准确。

**为什么不是 6**：算式、口径标注、NTV≠利润、实施难度/优先级理由都到位；扣在「毛 NTV vs 净 ROI」「正负例不一致」「参数未锚定」。7/10 是「有依据但需要补敏感性/口径」的水平。

---

## 3. 亮点

1. **证据纪律是这张卡最强的部分**。卡片 ③ 明写「独立实现，不是论文复现：论文平台数据与作者代码均未取得」；①/⑤ 两处明写 NTV 不是利润；⑤ 明写「本卡不给出利润数值」；台账 5 条 UNKNOWN 都有 `blocker` + `next_evidence`，且 `supports_candidate_verification: false`。在本仓库的候选里，这种「不把论文结果说成自己的复现」的自觉是稀缺的。
2. **台账结构完整，validator 0 错误**。20 条声明覆盖 11 条 PAPER_RESULT、1 条 LOCAL_REPRO、1 条 SIMULATION、2 条 BUSINESS_ASSUMPTION、5 条 UNKNOWN；`r1-iv-scope-treated-offer`、`r1-ntv-definition`、`r1-horizon-90d` 这些容易出错的边界都单独立条。
3. **34 项测试是真实断言**，不是「assert True」。ITT 分母测试（100 处理 + 100 对照、仅 40 人收到退款）、per-protocol 高估测试、阶段主效应不平衡单元测试、弱工具拒绝测试、校准边界/区间外拒绝测试，都能失败，也都能解释为什么。
4. **三轨验证的风险轨是母婴品类特有的**：安全缺陷、召回、卫生与污染、疑似假冒一律转人工；高频索赔单独标记但不直接拒赔。这条把「退款政策」与「母婴安全」的边界说清了，不是模板话术。
5. **卡片 ③ 内联块可独立运行**，输出与 ⑤ 的单均 NTV 一致；没有占位符，没有外部依赖。
6. **⑤ 的算术全部正确**，且明确说「净收益必须用自家毛利率与人力成本重算」。

---

## 4. 问题列表

### P1（同步前必修）

1. **① 缺 MasterPrompt 强制项**：没有写原学科/领域（营销科学/服务运营/收益管理）与对母婴跨境的「降维」理由；也没有写 IV 的排除性假设。位置：`Skill-...md:17`。
2. **`example.py` 控制组 DGP 不是论文的传统退货模型**：`control_refund = 0.0`，寄回分支没有退全额 `V`、没有加残值 `sV`；`true_itt_total_ntv` 不是论文口径。位置：`example.py:71-93`；`simulate_study` docstring 与实现不符。
3. **`offered_refund_ratio` 实际是 realized ratio，IV 示例用错变量**：`model.py:90-95` 的 property 是 `refund_amount/order_value`；`example.py:165-169` 用它做 endogenous，且没有 `received_offer` 字段。论文 IV 用首次 offer 的 α_i，仅限收到 offer 的处理组。位置：`model.py:90-95`、`example.py:165-169`。
4. **「策略性索赔分层」没有实现**：② line 25 与 ④ line 125 都声称输出分层，代码只有 `route_claim` 二值路由；`grep` 无按原因/价格带/间隔分组的批准率函数。位置：`Skill-...md:25,125`；`model.py:550-568`。
5. **③ 内联最小内核缺 LCV**：`policy_payoff` 只返回 NTV，`traditional_payoff` 不含 LCV；卡片 ① 说期望收益 = NTV + LCV。位置：`Skill-...md:65-82`；完整实现见 `model.py:439-471`。

### P2（同步前建议修）

6. **② 场景二不够母婴/跨境**：没有具体品类、平台、物流或合规场景；② 的业务价值两句都没有数字。位置：`Skill-...md:28-33`。
7. **② 数据要求漏 IV 字段**：没有「是否收到 offer」和「首次 offer 的退款比例」；只有「退款比例与退款额」，会把 realized ratio 当 offer ratio。位置：`Skill-...md:24`。
8. **⑤ 的正例与 `example.py` 的负校准不一致**：卡片 +5,976 元/月，代码 `gain_vs_baseline=-0.806292`；参数不同但未解释，也没有敏感性区间。位置：`Skill-...md:129-141`；`example.py:173-186`。
9. **测试回执 `output_sha256` 不稳定**：`receipts/local-repro-unit-tests.json` 的 `a16644...` 对应 0.032s；实跑 0.030s 得到 `5f91...`；哈希随 `Ran 34 tests in X.XXXs` 变化。位置：`receipts/local-repro-unit-tests.json`。
10. **frontmatter 与 live vault 约定不一致**：卡片 `doc_type: skill`、`module: operations_finance`；live vault 的 `Skill-Refund-Rate-Financial-Impact.md` 用 `doc_type: knowledge`、`module: 23-运营财务`；`bundle-manifest.json` 的 `vault_dir` 是 `23-运营财务`。位置：`Skill-...md:3-4`。
11. **bundle manifest 状态机与审核目标不一致**：`bundle-manifest.json` 的 `allowed_next_statuses` 只有 `verified`，而本次审核的 `target_state` 是 `reviewed`；validator 对 `reviewed` 通过，但 manifest 没有 `reviewed`。位置：`bundle-manifest.json`。
12. **两条 locator 字符区间略短**：`r1-immediate-ntv` 的 32647-32907 与 `r1-subsequent-30d` 的 47951-48211 停在表头，系数在其后；表名正确，区间需放宽。位置：`claim-ledger.json`。

### P3（可记录，不阻断）

13. **① 「NTV 只扣退款与处理成本」措辞略粗**：公式含残值 `s`；建议改成「扣退款、处理成本并计入残值，不含商品成本」。位置：`Skill-...md:17`。
14. **⑤ 「把 1.44 美元 NTV 折成 0.19 美元利润」措辞略松**：论文是另按 35% 毛利率给出的粗略利润估计，不是 1.44 的直接折算；后半句已纠偏，前半句可更准确。位置：`Skill-...md:140`。
15. **④ 只有 3 条链接，未给组合输入输出契约**：达到最低要求，但 `Skill-Return-Fraud-Detection` 的输出字段、阈值归属、组合边界没有写。位置：`Skill-...md:121-125`。

---

## 5. 修改建议

### 5.1 ① 重排（P1-1）

在 300 个非空白字符内重排为四句，优先保留强制项，压缩公式解释：

1. **领域/降维（约 70–80 字）**：该方法来自营销科学/服务运营的退款与收益管理（revenue management / service recovery）；对母婴跨境的降维点是「低值高频配件的回运+质检成本接近残值，传统全额退款是固定损失，部分退款把退货从成本中心变成可定价的服务补救」。
2. **公式与符号（约 100–120 字）**：`R = NTV + LCV`；`NTV = V[1 − r_a·α − r_s(1+c−s)]`；`V/α/r_a/r_s/c/s` 一行解释；α 上升的接受率↑、寄回↓、退款支出/策略性索赔↑ 三方权衡。
3. **关键假设（约 60–80 字）**：客户级随机分配、裁定规则稳定、无个体干扰；以阶段作工具时还需**排除性**（阶段只通过 α 影响结果）且仅限收到 offer 的处理组。
4. **NTV≠利润（约 30–40 字）**：NTV 扣退款、处理成本并计入残值，不含商品成本，不等于利润。

如果压不进 300 字，优先删「α 越高，接受率越高……」的展开，保留领域/降维、公式、ITT 分母、IV 范围与排除性、NTV≠利润这五项。

### 5.2 修 DGP（P1-2）

`example.py:71-93` 改为用 `traditional_payoff` / `policy_payoff` 生成潜在结果，至少让控制组满足论文式 (1)。建议：

```python
control_refund = order_value if ships_back else 0.0
control_processing = processing_cost_rate * order_value if ships_back else 0.0
control_salvage = salvage_rate * order_value if ships_back else 0.0
outcome_control = (
    order_value - control_refund - control_processing + control_salvage + subsequent_base
)
```

处理组未接受 offer 的分支也应回到同一传统退货结果；接受分支用 `policy_payoff` 的 NTV+LCV 形式。加一条测试：

```python
def test_simulated_control_matches_traditional_payoff(self):
    # 同一 V、r_s、c、s 下，DGP 的控制组 NTV 应等于 traditional_payoff 减去 baseline_lcv
    ...
```

如果不想改 DGP，就把 `simulate_study` 的 docstring 从「按主文的三个结果分支」改为「简化夹具，仅用于估计器恢复，不代表论文的传统退货口径」，并在 `verification_report.md` 明写这一限制；但更好的做法是修 DGP，因为卡片 ③ 说「完整的 ITT 估计」见该目录。

### 5.3 修 IV 数据模型（P1-3）

- `model.py`：把现有 `offered_refund_ratio` 改名为 `realized_refund_ratio`；新增字段：

```python
received_offer: bool = False
offered_refund_ratio: float | None = None
```

- `example.py`：IV 示例改为：

```python
treated_with_offer = [r for r in study.records if r.treated and r.received_offer]
outcome = [r.total_ntv for r in treated_with_offer]
endogenous = [r.offered_refund_ratio for r in treated_with_offer if r.offered_refund_ratio is not None]
instrument = [1.0 if r.phase == "high" else 0.0 for r in treated_with_offer]
```

- 加测试：同一 offer 比例 0.50 的接受者与未接受者都应以 0.50 进入 endogenous；未收到 offer 的处理组/对照组不得进入。这样才与论文 @39428 的「initial offer refund ratio」和「restricted to treated customers who received an offer」对齐。
- 卡片 ② 数据要求补「是否收到 offer」「首次 offer 的退款比例」。

### 5.4 落地或降级「策略性索赔分层」（P1-4）

二选一：

- **落地**：加 `summarize_claim_strata(records)`，按 `reason_code`、价格带（可从 `order_value` 分箱）、`prior_claims_30d`（0 / 1–2 / ≥3）、`ambiguous_evidence` 分组，输出每组索赔数、批准/转人工率、后续退款率；加测试。这正好接上 `Skill-Return-Fraud-Detection` 的行为图识别。
- **降级**：把 ② line 25 改成「策略性索赔标记」，把 ④ line 125 改成「本卡输出高风险索赔标记（`route_claim`），该卡提供行为图上的滥用识别；完整分层需组合两卡数据」。这样至少不虚假声称。

### 5.5 内联内核补 LCV（P1-5）

最小改法：给 `PolicyInputs` 加 `baseline_lcv: float = 0.0` 与 `lcv_delta: float = 0.0`，`policy_payoff` 返回 `NTV + baseline_lcv * (1 + lcv_delta)`；`traditional_payoff` 加 `baseline_lcv`。或者把函数改名为 `policy_ntv`，并在 docstring 明写「这里只算 NTV；含 LCV 的完整 payoff 见 `model.py` 的 `policy_payoff`」。前者更符合卡片 ① 的「期望收益 = NTV + LCV」，建议前者。

### 5.6 ⑤ 的 ROI 口径（P2-8 / P3-14）

- 标题从「ROI 预估」改为「NTV 增量预估（未扣实施成本）」。
- 加一句「论文的即期 NTV 总体为 −0.277 美元（高退款阶段 −0.90，低退款阶段 +0.10）；本示例的即期为正，是因为 α/接受率/寄回率与论文阶段不同，不能当作论文结果的本地化」。
- 加一个 3×3 敏感性小表（α = 0.30/0.40/0.50 × 接受率 = 0.45/0.55/0.65），至少给出区间，不要只给单点 +5,976。
- 把 `example.py` 的负校准（`gain_vs_baseline=-0.806292`）作为一个「参数不利时政策可能不划算」的对照案例写进 ⑤ 或 ③ 的说明，避免读者以为正例是唯一结果。
- 把「把 1.44 美元 NTV 折成 0.19 美元利润」改成「论文 Table 8 另按 35% 毛利率给出 0.19 美元的粗略利润估计；它与 1.44 美元 NTV 不是同一口径，也不是直接相乘」。

### 5.7 回执、frontmatter、manifest、locator（P2-9/10/11/12）

- **测试回执**：把 `output_sha256` 改为对「去掉 `Ran 34 tests in X.XXXs` 行后的 stdout」做哈希，或存测试 ID 列表 + `test_count` + `OK` 的稳定摘要；同时保留 `summary_line`。
- **frontmatter**：`doc_type: knowledge`（或 metadata 规范允许的值，`skill` 不在允许列表）；`module: 23-运营财务`（与 live vault 的 `Skill-Refund-Rate-Financial-Impact.md` 和 `bundle-manifest.json` 的 `vault_dir` 一致）。如果项目决定保留英文 domain slug，则同步脚本必须显式做 `operations_finance → 23-运营财务` 映射，不能靠猜。
- **manifest**：把 `allowed_next_statuses` 与审核目标对齐（加 `reviewed`，或明确 `verified` 是审核后的状态），并在 `verification_report.md` 写清状态机。
- **locator**：把 `r1-immediate-ntv` 的区间放宽到包含 Table 2 Panel A 的 Treatment 行（约 @32976–33046）；`r1-subsequent-30d` 放宽到包含 Table 5 的 Treatment 行（约 @48231–48264）。或者把 locator 写成「Table 2 Panel A, row: Treatment」+ 近似字符，避免字符区间短一截。

### 5.8 ② 场景二（P2-6）

把「大促后退货潮」具体到母婴品类与跨境平台，例如「婴儿推车/安全座椅/吸奶器在 Prime Day / 黑五后的退货潮，Amazon FBA 退货处理费 + 海外仓质检 + 跨境回运」。业务价值补一个量化：例如「月退货 300 单、平均订单价值 800 元、处理成本率 0.35、残值率 0.15，若 α 从 0.20 调到 0.35，按 ⑤ 的同一算式，月 NTV 增量为 X 元；用真实数据重算前只作示例」。同时把 offer ratio/received offer 加进数据要求。

---

## 6. 结构契约与治理

- 五个二级标题 `## ① 算法原理` / `## ② 母婴出海应用案例` / `## ③ 代码模板` / `## ④ 技能关联` / `## ⑤ 商业价值评估` 齐全；`## ③ 代码模板` 标题文字精确。
- frontmatter 必填键齐全，但 `doc_type: skill` 不在 metadata 规范允许的 `prd | workflow | api | architecture | knowledge | analysis | other` 中；`module: operations_finance` 与 live vault 目录名 `23-运营财务` 不一致（live vault 的同类卡用 `module: 23-运营财务`）。这是 P2-10，同步前修。
- ④ 的 3 条 wikilink 在 live vault 中各存在 1 个文件、均大于 3KB；候选 bundle 的 `paper2skills-vault` 只有本卡与论文目录，链接解析要以 live vault 为准。
- ③ 只有 1 个 python 代码块，块内无 `TODO`、无外部依赖、可独立运行；卡片没有 `hash()` 调用。
- 卡片 `status: draft`；bundle manifest `status: code_created`、`allowed_next_statuses: ["verified"]`；本次审核的 `target_state` 是 `reviewed`。三者需要状态机对齐（P2-11）。
- 证据门禁的完整性受限于 `source_freeze.g0_status: blocked`：原始 PDF、附录 A–D、研究数据、作者代码均未取得；台账已把相关依赖登记为 UNKNOWN，卡片没有使用 41% 作为本地阈值，没有把 4.41/1.23/1.89 写成自己的复现。通过结论只覆盖冻结主文。

---

## 7. 审核结论

- **总分 7.00/10；算法原理 7、应用案例 7、代码模板 7、技能关联 7、商业价值 7。**
- **通过（擦线，有条件）**：总分 ≥7、代码 ≥7、各维 ≥6，三项硬条件均满足；但代码 7/10 是下限，没有余量。
- **阻断原因**：无硬门失败。需要明确记录一个判断：如果按 MasterPrompt 的强制项把 ① 的「原学科/领域 + 降维理由」缺项计为 6/10，则总分为 6.75，应阻断；本审核按五维核心判据给 7/10，并把该缺项列为 P1，因此结论是**有条件通过**，不是无条件放行。
- **放行条件**：§4 的 5 项 P1 必须在同步前修完；P2 的 7 项建议同批处理，尤其是 ⑤ 的正负例不一致与测试回执哈希。修完后重跑：

```bash
cd drafts/skill-candidates/recent-journal-20261104-r1/project-root
python3 -B paper2skills-code/operations_finance/returnless_partial_refund_policy/test_model.py
python3 -B paper2skills-code/operations_finance/returnless_partial_refund_policy/example.py
```

  以及仓库根的 `validate_evidence_ledger.py --target-state reviewed`；重新生成快照哈希并更新 `bundle-manifest.json`。
- **不需要重做的**：五维评分框架、34 项测试的核心断言、证据台账的 20 条结构与 UNKNOWN 处理、卡片 ① 的 NTV/ITT/IV 范围表述、卡片 ⑤ 的算术与「NTV≠利润」声明。
- **本次审核边界**：只新建本报告；未修改卡片、代码、台账；未同步、未发布、未写图谱。原始 PDF 与附录 A–D 未取得，所有论文数字均基于第三方冻结提取文本，未做版面核对。

---

*审核者：独立复核（未参与萃取）。审核时间：2026-11-05。*