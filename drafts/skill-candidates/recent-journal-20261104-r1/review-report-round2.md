# 审核报告（第二轮·独立复核）· Skill-Returnless-Partial-Refund-Policy

- **卡片**：`drafts/skill-candidates/recent-journal-20261104-r1/project-root/paper2skills-vault/23-运营财务/Skill-Returnless-Partial-Refund-Policy.md`
- **代码**：`drafts/skill-candidates/recent-journal-20261104-r1/project-root/paper2skills-code/operations_finance/returnless_partial_refund_policy/`（`model.py` / `example.py` / `test_model.py` / `__init__.py`）
- **论文冻结文本**：`drafts/skill-candidates/recent-journal-20261104-r1/project-root/paper2skills-vault/papers/23-运营财务/10.1287-mksc.2025.0618/paper-text.txt`（78,837 字符；原始 PDF 与在线附录 A–D 未取得）
- **台账**：同目录 `claim-ledger.json`
- **审核身份**：第二轮独立审核者；未参与本卡萃取，未参与上一轮修复；本轮只读被审文件
- **审核日期**：2026-11-05
- **被审快照哈希**（已自行计算并与 `bundle-manifest.json` 逐项比对一致）：
  - 卡片 `66e22ff16e1ffe4a4bde4846512e74287593b0463f56af463e279e9da429b931`
  - `model.py` `7008a2d1888f3ac5ca42edab226a7356a3eeb89e4e581cf3112bef8a0b872d5e`
  - `test_model.py` `b93a98ea4141e472d8df3a336e9de09838c52b34824c066adc93aa2269c2bff5`
  - `claim-ledger.json` `d61b5311222ff443dc69d0ca6f68c681683d7774eff599c7ae163e06b599205e`
  - 附加：`example.py` `a282d6b0a9f99cfa9015d1b4f94a022c8c188fddd4f7141838e6b68e7eb8bebf`；`paper-text.txt` `85ff7659c1f30b72dd9ea92d6981422665e0a2d6af106eefc391af27b63c5bca`
- **证据门禁**：`pass`（`valid: true`，`gate_status: pass`，`target_state: reviewed`，`claim_count: 20`，`errors: []`）。内容层有 3 项 caveat：两条 locator 区间偏短、测试回执哈希不稳定、完整资源 G0 仍 blocked。
- **完整资源 G0**：`blocked`（`source_freeze.g0_status: blocked`；主文 PDF 直连 403、在线附录 A–D 未取得、公式符号/版面未核对）。本轮通过只覆盖冻结主文可核对的部分，不覆盖附录依赖项。

---

## 总体评分

| 维度 | 权重 | 分数 | 加权 |
|---|---|---|---|
| 证据门禁（Step 2） | 门禁 | **pass** | — |
| 算法原理 | 25% | **7.5/10** | 1.875 |
| 应用案例 | 25% | **7.5/10** | 1.875 |
| 代码模板 | 25% | **8.0/10** | 2.000 |
| 技能关联 | 10% | **7.5/10** | 0.750 |
| 商业价值 | 15% | **7.0/10** | 1.050 |
| **总分** | | **7.55/10** | |

**代码维单项**：8.0/10，达到并高于 ≥7 硬门，有 1.0 分余量。**各维均 ≥6。**

## 结论：**通过**

五维硬门全部满足：总分 7.55 ≥ 7、代码 8.0 ≥ 7、各维 ≥ 6。上一轮 6 项阻断问题已逐项核验并确认实质修复（§3），不是改措辞。MasterPrompt 三项强制项（① 原学科/降维理由、② 三轨验证、④ ≥2 真实 Skill 关联）均已出现。

剩余 3 项 P1 内容/契约问题（§5）应在同步前修完：`+5,976` 的口径标签、② 的 IV 数据字段、DGP 控制组的回归测试。它们不构成本轮五维硬门阻断，但前两项会直接影响对外可解释性与复盘可执行性，不能带入同步。

---

## 1. 实跑验收（不采信既有回执）

### 1.1 单元测试

在 `project-root` 下执行：

```bash
python3 -B paper2skills-code/operations_finance/returnless_partial_refund_policy/test_model.py
```

真实结果：**rc=0**，`Ran 39 tests in 0.033s`，`OK`；`grep -c "    def test_"` 复核为 **39**，与卡片 ③ 的「39 项单元测试」一致。仅标准库，无网络、无外部依赖。

### 1.2 演示

```bash
python3 -B paper2skills-code/operations_finance/returnless_partial_refund_policy/example.py
```

真实结果（rc=0）的关键输出：

| 项 | 值 |
|---|---|
| 合成客户数 | 4,000 |
| 真实 ITT（总 NTV） | 5.6186 |
| 估计 ITT | 6.1453 ± 0.7618（95% CI 4.6522 ~ 7.6384） |
| `NTV 是否等于利润` | `False` |
| 阶段效应 high / low | 6.7120 ± 1.0529 / 5.5796 ± 1.1014 |
| Wald 比（仅收到 offer 的处理组，n=1,318） | 11.1483 |
| 校准 | `best_alpha=0.333`，`best_payoff=21.757708`，`baseline_payoff=22.564`，`gain_vs_baseline=-0.806292`，`boundary_optimum=False` |
| 计入 0.80 元/单核验成本后的收益 | 21.4913 |

`example.py` 的 stdout SHA256 为 `6a02a41a3a907fc95430d82255a88952692d87b4bad374efc162fa315fb1311f`，与 `receipts/simulation-itt-recovery.json` **逐字节一致**。

### 1.3 卡片 ③ 首个 python 代码块

从 `## ③ 代码模板` 抽出首个（也是唯一一个）python 代码块，保存到 `/tmp/skill-returnless-card-block-20261105.py` 后独立执行。块 91 行，rc=0：

```text
传统退货/单 : 22.34
部分退款/单 : 27.32
差额/单     : +4.98（NTV+LCV，不是利润）
路由示例    : human_review policy_eligible
[✓] 最小内核自检通过
```

块内 `policy_payoff` 已含 `baseline_lcv * (1 + lcv_delta)`（卡片 81 行），`traditional_payoff` 已含 `baseline_lcv`（卡片 95 行），与卡片 ① 的「期望收益 = NTV + LCV」一致。

### 1.4 证据台账门禁

在仓库根执行：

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

RC=0。结构性门禁通过。内容层 caveat：

1. **两条 locator 区间偏短**：`r1-immediate-ntv` 的 `char 32647-32907` 停在 Table 2 表头，`0.633/0.352/0.277` 在 `32976/33000` 之后；`r1-subsequent-30d` 的 `char 47951-48211` 停在 Table 5 表头，`1.711` 在 `48264`。数字本身正确，但 locator 未覆盖被引系数。validator 只校验 locator 存在，不校验区间内容。
2. **测试回执 `output_sha256` 不稳定**：回执记录 `05868d15...`（对应 `Ran 39 tests in 0.032s`）；本次实跑得到 `6b59dd34...`（`0.033s`）。哈希随 unittest 的耗时行变化。示例回执的哈希稳定且与实跑一致。
3. **完整资源 G0 仍 blocked**：主文 PDF、附录 A–D、原始版面均未取得；台账 5 条 `UNKNOWN` 均正确设置 `supports_candidate_verification: false`，没有用于通过结论。

### 1.5 论文数字与口径抽查（对 `paper-text.txt`，78,837 字符）

| 声明 | 卡片/台账位置 | 冻结文本证据 | 判定 |
|---|---|---|---|
| `NTV = V[1 − r_a·α − r_s(1+c−s)]`，`R = NTV + LCV` | 卡片 ① | `paper-text.txt` 176 行式 (1)、200 行式 (2)；符号说明在 180 行 | 成立 |
| 残值 `s` 在论文设定中「effectively zero」 | 卡片 ③ 代码注释；台账 `r1-ntv-definition` 未提 | 231 行：「We retain salvage value s for completeness and generality; in our setting, it is effectively zero」 | 卡片公式保留 `s` 正确；但卡片 ⑤ 用 `s=0.10` 是本地示例假设，不是论文参数（见 P3） |
| 853,521 名客户 | 台账 `r1-design-randomized` | 104 行、285 行 | 成立 |
| 当期 NTV −0.277 美元 | 台账 `r1-immediate-ntv` | 282 行 Table 2 Panel A `−0.277***`；33000 字符处 | 成立；0.633−0.352=0.281 因四舍五入不等于 0.277，台账未强行相加，正确 |
| 30 天合计 1.44 美元 | 台账 `r1-total-30d`；卡片 ⑤ | 54 行摘要、558 行 Table 8、59124 字符 | 成立 |
| 90 天合计 4.41 美元 | 台账 `r1-horizon-90d`；卡片 ⑤ | 54 行摘要、598 行结论、62259/63562 字符 | 成立 |
| 后续退货请求 +15.5% | 台账 `r1-strategic-behavior` | 402 行、488 行 Table 6 | 成立 |
| 校准最优退款比例约 41%；仅看当期 6% | 台账 `r1-calibration-41` | 54 行摘要、596 行；62482 字符 | 成立 |
| ITT 分母为全部被分配客户 | 卡片 ①；台账 `r1-estimand-itt` | 190 行：「averaged across treatment group customers who do and do not receive an offer」；25317 字符 | 成立 |
| 阶段工具仅限收到 offer 的处理组 | 卡片 ①；台账 `r1-iv-scope-treated-offer` | 346 行：「restricted to treated customers who received a returnless partial refund offer」；39495 字符 | 成立 |
| 35% 毛利率下 0.19 美元利润 | 卡片 ⑤；台账 `r1-total-30d` | 578 行、59634 字符；Table 8 行 (4) | 数值成立；卡片「把 1.44 美元 NTV 折成 0.19 美元利润」措辞略松（见 P3） |

**结论**：关键数字与口径没有发现说大、说成复现或把 NTV 说成利润的表述。卡片 ③ 明写「独立实现，不是论文复现」；台账 `r1-author-code` 为 `UNKNOWN`；卡片 ①/⑤ 两处明写 NTV 不是利润；`skill-roi-maternal-baby-example` 是 `BUSINESS_ASSUMPTION` / `L0-unverified`，`supports_candidate_verification: false`。

### 1.6 第 2 条专项核验（控制组与传统退货、NTV 残值、IV 变量）

| 检查点 | 代码证据 | 结果 |
|---|---|---|
| 控制组寄回时 `refund_amount == order_value` | `example.py:79-88`：`if ships_back: traditional_refund = order_value`；`example.py:129-142` 控制组记录写入 `refund_amount=traditional_refund` | 成立 |
| 控制组寄回时含 `salvage_recovery` | `example.py:83`：`traditional_salvage = salvage_rate * order_value`；`example.py:138`：`salvage_recovery=traditional_salvage` | 成立 |
| 控制组潜在结果按式 (1) 计残值 | `example.py:102-105`：`order_value - traditional_refund - traditional_processing + traditional_salvage + traditional_subsequent` | 成立 |
| `immediate_ntv` 含残值 | `model.py:74-85`：`order_value - refund_amount - processing_cost + salvage_recovery` | 成立 |
| `wald_ratio` 调用方用 `offer_refund_ratio` 而非已实现比例 | `example.py:184-193`：先筛 `treated and received_offer and offer_refund_ratio is not None`，再 `offer_ratio = [record.offer_refund_ratio ...]`，最后 `wald_ratio(outcome, offer_ratio, instrument)` | 成立 |
| offer 比例与已实现比例已分离 | `model.py:70-71`：`received_offer` / `offer_refund_ratio`；`model.py:101-106`：`realized_refund_ratio = refund_amount / order_value`；`model.py:621-631`：`iter_offer_ratios` 只收 `treated and received_offer` | 成立 |

**结论**：第 2 条已实质修复，不是改注释。控制组现在是「寄回则全额退款 + 处理成本 + 残值回收」，`immediate_ntv` 含残值，IV 用 offer 比例。残留问题只有一个：**没有回归测试直接锁住这条 DGP 控制路径**（见 P1-3）。

---

## 2. 五维逐项判据

### 2.1 算法原理 7.5/10

**成立的部分**

- **非复制重述**：①（卡片 17 行）用自己的话把退货政策定义为「定价与契约设计问题，非客服话术」，不是摘要复写。
- **数学直觉**：`NTV = V[1 − r_a·α − r_s(1+c−s)]`，逐符号解释 `V/α/r_a/r_s/c/s`，并写出「α 越高接受率越高、寄回越少，但退款支出与策略性索赔也升，最优 α 即此权衡」。
- **通俗性**：业务人员能理解「把退货从客服话术变成可定价的收益结构」。
- **MasterPrompt 强制项已出现**：① 明写「出自市场营销学与服务运营的收益管理」，并给出「母婴跨境降维点：单值低、退货成本由运费与质检主导，『先寄回再全退』的固定损失可被可校准的比例替换」。① 非空白字符 **299**，未超 `≤300` 限制。
- **ITT 与 IV 范围写对**：① 明写「分母为全部被分配客户」「限收到 offer 的处理组」，与论文 190/346 行一致。

**扣分点（2.5 分）**

1. **缺 IV 的排除性假设**：① 没有写「阶段只通过 α 影响结果」。`model.py:386-387` 的 `wald_ratio` docstring 写了「只有当工具与 α 相关、且只通过 α 影响结果时才成立」，正文与实现披露不一致。位置：卡片 17 行。
2. **关键假设不完整**：① 只写了随机分配、ITT 分母、IV 范围；没有写「裁定规则稳定」「个体间无干扰」等论文识别条件。① 已经顶到 299 字符，说明为了塞入学科/降维项牺牲了假设披露。
3. **「策略性索赔也升」的方向是定性综合**：论文对策略行为的证据主要是处理组 vs 对照组的后续退货请求 +15.5%，以及「overly generous」时的校准讨论；没有把「α 越高策略性索赔越高」估成一条响应曲线。措辞可以更保守，写成「作者提示过度慷慨会诱发策略行为」。

**为什么不是 7 以下**：四项核心检查（非复制、公式直觉、关键假设、通俗）都有实质内容，ITT/IV/NTV 三个易错点写对了，强制项也已补。7.5 是「良好，但识别假设仍缺一条核心条件」。

### 2.2 应用案例 7.5/10

**成立的部分**

- **场景一强相关且具体**：硅胶辅食勺、奶瓶密封圈，单价 30–60 元，回运+质检接近残值；痛点是固定损失、客户打包麻烦、差评来自体验而非商品。这是可执行的母婴跨境场景，不是「可应用于用户增长」式泛泛之谈。
- **三轨验证完整**：成本（回运、质检、折旧、客服工时计入 c）、合规（法定退货权、平台政策、数据授权；部分退款不能替代法定权利）、风险（安全/召回/卫生/污染/疑似假冒转人工；高频索赔标记但不直接拒赔）。风险轨是母婴品类特有的，写得好。
- **数据要求颗粒度高**：脱敏订单号、随机分组、退款比例与退款额、处理/回运/残值成本、退货原因与证据类型、30/90 天后续成交与随后退款、随访截止日；金额单位与归因窗口全表一致。
- **预期产出可验收**：ITT + 95% 区间、退款支出与处理成本分解、后续 NTV、高风险索赔标记、每张订单的自动/人工路由。
- **场景二已补母婴品类**：预期产出里出现「奶瓶配件、辅食器具、洗护用品」，比上一轮更贴题。

**扣分点（2.5 分）**

1. **② 数据要求仍缺 IV 所需字段**：卡片 24 行只写「退款比例与退款额」，没有「是否收到 offer」与「首次 offer 的退款比例（不是已实现退款额/订单额）」。代码已经支持 `received_offer` / `offer_refund_ratio`（`model.py:70-71`），但按 ② 的数据清单采数，无法复现 ① 描述的 IV 口径。这是 P1-2。
2. **② 的业务价值仍未量化**：场景一「把固定损失变成两种可比较方案」、场景二「让补偿预算与后续客户价值挂钩」都没有金额、比例、区间或决策阈值。⑤ 有量化，但 ② 的「业务价值量化」评分项本身是空的。
3. **场景二的跨境元素仍弱**：有母婴品类，但没有具体平台（Amazon / TikTok Shop / 独立站）、海外仓、跨境物流或合规场景；场景一拉高了均分，场景二单独看仍是通用大促退货场景。

**为什么不是 7 以下**：场景一、三轨验证、数据颗粒度、预期产出都在 7 以上；场景二已比上一轮改进。7.5 是「场景与验证强，但数据契约和业务价值量化还差一口气」。

### 2.3 代码模板 8.0/10

**成立的部分**

- **完整可运行**：`model.py` 631 行、`test_model.py` 480 行、`example.py` 238 行、`__init__.py` 37 行；39 项测试全过；仅标准库；`python3 -B` 直接跑。
- **测试是真实断言**：覆盖 NTV 定义与残值、数据校验（重复 ID、负金额、退款超额、非布尔 treated、未知阶段、空输入、control 带 offer）、ITT 恢复潜在结果真值、ITT 分母（100 处理 + 100 对照，仅 40 人收到退款仍 200 观测）、per-protocol 高估、HC1 尺度、阶段效应精确恢复与阶段主效应控制、Wald 比精确线性关系、常数/弱工具拒绝、校准内点/边界/区间外拒绝、核验成本扣除、安全/证据不清/高频索赔路由、固定种子确定性。
- **输入输出定义清楚**：`CustomerRecord`、`Interval`、`ResponsePoint`、`CalibrationResult` 都是 dataclass；`validate_records` 在估计前拒绝结构性错误，不静默修补；`to_dict()` 字段明确。
- **关键注释解释「为什么」**：`model.py:479-480` 说明论文 NTV 不含逐单核验成本、本地必须显式传入 `claim_handling_cost`；`model.py:386-387` 说明 Wald 比成立条件；`_interpolate` 明确不做区间外外推；`model.py:624-625` 说明 IV 不能用已实现退款比例。
- **上一轮三项代码缺陷均已修复**：控制组 DGP、offer/realized 比例分离、最小内核 LCV。
- **卡片 ③ 内联块可独立运行**，输出与 ⑤ 的单均 NTV/LCV 结构一致。

**扣分点（2 分）**

1. **DGP 控制组修复没有回归测试**：`simulate_study` 现在按式 (1) 生成控制组（`example.py:79-88`），但 `test_model.py` 没有一条测试断言「模拟控制组寄回时 `refund_amount == order_value` 且 `salvage_recovery > 0`」，也没有断言其 `immediate_ntv` 等于 `traditional_payoff` 的传统 NTV。上一轮的 bug 正好在这里；现在的测试 `test_itt_recovers_simulated_potential_outcome_truth` 只证明 OLS 能恢复该 DGP 的真值，不能证明 DGP 符合论文经济模型。这是 P1-3。
2. **数据校验仍有两个小口子**：`validate_records` 允许「treated 但 `received_offer=False` 且 `offer_refund_ratio` 非 None」的记录通过（`model.py:202-213` 只检查 received_offer → ratio 和 control 不带 offer，不检查反向）；也允许「accepted offer（refund_amount=αV）却带 salvage_recovery>0」的不一致记录。不是主路径错误，但会放过脏数据。
3. **测试回执哈希不稳定**（见 §1.4），属于证据层问题，不是代码本身。

**为什么不是 8.5/9**：代码质量、测试覆盖、I/O 定义、风格都在 8.5–9 区间；扣在「上一轮修过的关键路径没有回归测试」和两个校验口子。8.0 是「优秀，但关键修复未被测试锁住」。

### 2.4 技能关联 7.5/10

**成立的部分**

- **数量达标**：3 条 wikilink，达到 MasterPrompt「≥2 个已有 Skill」的要求。
- **三条都真实存在且非空卡**（已在 live vault 逐个核对）：
  - `paper2skills-vault/23-运营财务/Skill-Refund-Rate-Financial-Impact.md`（`status: stable`，有全链路退款成本分解）
  - `paper2skills-vault/04-供应链/Skill-Return-Value-Recovery-Auction.md`（`status: stable`，有四级处置/回收率）
  - `paper2skills-vault/19-风控反欺诈/Skill-Return-Fraud-Detection.md`（`status: stable`，GNN 退货欺诈识别）
- **逻辑成立**：前置卡提供 c、s 的成本结构；延伸卡处理「已经退回的货怎么变现」；组合卡提供行为图上的滥用识别。三条不是装饰性链接。
- **第三条的措辞已修正**：卡片 143 行现在写「本卡输出高风险索赔标记」，不再声称「策略性索赔分层」，与 `route_claim` 的二值路由一致。

**扣分点（2.5 分）**

1. **没有字段级 I/O 契约**：④ 只说「先能算出成本结构」「以本卡的预算约束为上限」，没有写前置卡输出哪些成本项映射到本卡的 `processing_cost_rate` / `salvage_rate`，也没有写组合卡的输出字段、阈值归属、谁做最终拒赔决定。
2. **第三条的关联深度仍浅**：`Skill-Return-Fraud-Detection` 是 GNN 行为图识别，本卡是二值路由；两者可以组合，但卡片没有说明「高风险标记」如何进入该卡、该卡的分数如何回到本卡的人工复核队列。
3. **只有 3 条**：达到 MasterPrompt「≥2 个已有 Skill」的最低要求，但在 SKILL.md 的「关联数量」10 分档里只是 ≥3 的起点；没有把 `Skill-Refund-Rate-Financial-Impact` 与本卡的成本字段做成显式映射。

**为什么不是 7 以下**：3 条真实链接、前两条逻辑扎实、第三条方向不反且措辞已修正。7.5 是「合格偏好，但组合契约未落地」。

### 2.5 商业价值 7.0/10

**成立的部分**

- **ROI 有算式，可逐项复算**：45×(1−0.62×1.35)=7.335≈7.34；45×(1−0.55×0.40−0.38×1.35)=12.015≈12.02；8,808 / 14,424 / 差额 5,616；LCV +0.30×1,200=360；5,616+360=5,976。算术全部正确。
- **口径标注清楚**：标题写「示例假设，不是论文结果，也不是已验证的客户收益」；末尾写「本卡的商业数字全部标记为 `BUSINESS_ASSUMPTION`，不能用于对外承诺」；台账 `skill-roi-maternal-baby-example` 是 `BUSINESS_ASSUMPTION` / `L0-unverified`，`supports_candidate_verification: false`，有 `next_evidence`。
- **不把 NTV 当利润**：⑤ 明写「这不是利润」「本卡不给出利润数值」「论文 Table 8 在 35% 毛利率下把 1.44 美元 NTV 折成 0.19 美元利润，折算关系并非直接相乘」。
- **实施难度与优先级有理由**：3/5 的理由是经济式与估计不复杂、难点在随机分组/成本拆分/30-90 天随访同口径；4/5 的理由是退货成本确定发生、可小流量验证、但母婴品类有安全/卫生边界不能全自动放量。
- **已补「与示例脚本的差异」说明**：⑤ 160 行明确说 `example.py` 用另一组参数，两者都是示意计算。这直接回应了上一轮第 6 条。

**扣分点（3 分）**

1. **`+5,976` 被误标为「NTV 增量」**：表格 155 行的 5,616 是 NTV 差额；157 行的 360 是 LCV 增量；158 行把 5,976 写成「合计 NTV 增量」，实际是 **NTV+LCV 增量**。台账 `skill-roi-maternal-baby-example` 的 statement 也写「净交易价值增量约 5,976」，同一口径错误。这是 P1-1。
2. **没有扣减逐单核验成本**：`model.py:479-480` 明确警告「论文的 NTV 不含逐单核验成本；本地若有人工或模型核验成本，必须传入 `claim_handling_cost` 显式扣除，否则会高估政策收益」。⑤ 的 +5,976 没有扣这项；`example.py` 用 0.80 元/单核验成本，说明这是现实成本。⑤ 只写了「一次性开发与校验 3–5 人日」和「3% 人工复核 5 小时/月」，没有把逐单 AI/人工核验成本计入或声明排除。这是 P2。
3. **与示例脚本的差异说明不精确**：⑤ 160 行列的是 `α=0.41` 的响应点（接受率 0.41、寄回率 0.545），不是 `example.py` 的校准最优点（`best_alpha=0.333`）；没有写 `lcv_delta=0.05`、实际 `gain_vs_baseline=-0.806292`，也没有给敏感性区间。方向差异有了定性解释，但读者仍无法从卡片复算「为什么那里是负的」。这是 P2。
4. **「把 1.44 美元 NTV 折成 0.19 美元利润」措辞略松**：论文原文是「net transaction value does not account for the margin on incremental spending, we also provide an illustrative profit calculation: assuming a 35% gross margin ... 0.19」，不是 1.44 的直接折算。后半句「折算关系并非直接相乘」已纠偏，但前半句仍可更准确。这是 P3。

**为什么不是 6.5 或 8**：算式、口径标注、NTV≠利润、难度/优先级理由都到位；扣在「NTV+LCV 标签错误」「逐单核验成本未计入」「负例解释不精确」。7.0 是「有依据，但口径还需一次校正」。

---

## 3. 上一轮 6 项问题核验结论

| # | 上一轮问题 | 本轮证据 | 结论 |
|---|---|---|---|
| 1 | ① 缺 MasterPrompt 强制项「原学科/领域 + 对母婴跨境的降维理由」 | 卡片 17 行已写「出自市场营销学与服务运营的收益管理」与「母婴跨境降维点：单值低、退货成本由运费与质检主导……可被可校准的比例替换」；① 非空白字符 299 | **确认修复** |
| 2 | `example.py` 控制组曾是 `control_refund=0.0`（等于完全不退款），不是传统退货；NTV 缺式 (1) 残值项 | `example.py:79-88` 控制组寄回时 `traditional_refund=order_value`、`traditional_processing=c·V`、`traditional_salvage=s·V`；`example.py:129-142` 写入 `refund_amount`/`salvage_recovery`；`model.py:74-85` `immediate_ntv` 含 `+salvage_recovery`；实跑真实 ITT 5.6186、估计 6.1453（CI 覆盖真值） | **确认修复**；残留：无回归测试（P1-3） |
| 3 | `offered_refund_ratio` 混用 offer 比例与已实现退款比例，被当工具变量 | `model.py:70-71` 新增 `received_offer`/`offer_refund_ratio`；`model.py:101-106` 单列 `realized_refund_ratio`；`example.py:184-193` 先筛 `received_offer`，再用 `offer_refund_ratio` 进 `wald_ratio`；`model.py:621-631` `iter_offer_ratios` 同样只收 offer 比例 | **确认修复**；残留：② 数据清单未列这两个字段（P1-2） |
| 4 | 卡片 ②④ 声称「策略性索赔分层」，代码只有二值路由 | 卡片 25 行改为「高风险索赔标记（证据不清或短期高频索赔转人工）」与「自动政策 / 人工」路由；卡片 143 行改为「本卡输出高风险索赔标记」；`model.py:576-594` `route_claim` 返回 `human_review`/`policy_eligible`，与措辞一致 | **确认修复** |
| 5 | 卡片 ③ 最小内核只算 NTV，不含 LCV | 卡片 56-64 有 `baseline_lcv`/`lcv_delta`；81 行 `NTV + baseline_lcv*(1+lcv_delta)`；95 行传统收益含 `baseline_lcv`；实跑差额 +4.98 且输出注明「NTV+LCV，不是利润」 | **确认修复** |
| 6 | 卡片 ⑤ +5,976 元/月与示例脚本校准的负增益方向相反，无解释 | 卡片 160 行新增「与示例脚本的差异」说明；实跑 `example.py` 的 `gain_vs_baseline=-0.806292`、`best_alpha=0.333`；两组参数确实不同 | **确认修复**（有解释）；残留：解释参数引用不精确、未给实际负值与敏感性（P2）；5,976 标签错误（P1-1） |

**总计**：6/6 实质修复。第 2 条是我本轮重点复核项，控制组 `refund_amount == order_value`、`salvage_recovery`、`immediate_ntv` 残值、`wald_ratio` 用 `offer_refund_ratio` 四项全部成立。

---

## 4. 亮点

1. **上一轮 6 项阻断问题是真修，不是改措辞**。控制组 DGP 从「完全不退款」改成「寄回全额退款 + 处理成本 + 残值」；`immediate_ntv` 补了残值；offer/realized 比例拆成两个字段；最小内核补了 LCV；②④ 的「分层」改成与二值路由一致的「标记/路由」；⑤ 补了负例差异说明。每一条都能在代码或卡片原文里找到对应。
2. **代码质量有实质提升**。39 项测试全过，标准库，dataclass，`validate_records` 拒绝脏数据，`wald_ratio` 拒绝弱工具，校准拒绝区间外外推，`claim_handling_cost` 显式提示。测试不是恒真，覆盖了 ITT 分母、per-protocol 高估、阶段主效应、边界解、弱工具等真实失败模式。
3. **证据纪律仍然是最强项**。卡片 ③ 明写「独立实现，不是论文复现」；①/⑤ 明写 NTV 不是利润；台账 5 条 `UNKNOWN` 都有 `blocker` + `next_evidence`，且 `supports_candidate_verification: false`；商业数字全部 `BUSINESS_ASSUMPTION`。没有把论文结果说成自己的复现。
4. **论文数字引用准确**。853,521、−0.277、1.44、4.41、15.5%、41%、ITT 分母、阶段工具仅限收到 offer 的处理组，逐项在冻结文本中找到对应；没有发现说大或口径漂移。
5. **① 在 299 非空白字符内补上了强制项**。既写了学科来源，也写了母婴跨境的降维理由，没有超 `≤300` 限制。
6. **三轨验证是母婴品类特有的**。安全缺陷、召回、卫生与污染、疑似假冒一律转人工；高频索赔单独标记但不直接拒赔。这条边界比通用退货卡更有业务价值。

---

## 5. 问题列表

### P1（同步前必修；不改变本轮五维硬门结论）

1. **⑤ 与台账把 NTV+LCV 的 +5,976 元/月标成「NTV 增量」/「净交易价值增量」**。位置：卡片 158 行；台账 `skill-roi-maternal-baby-example`。表格 155 行的 5,616 是 NTV，157 行的 360 是 LCV；两者相加才是 5,976。应改为「合计收益增量（NTV+LCV）」或分别列「NTV +5,616 / LCV +360 / 合计 +5,976」。
2. **② 数据要求仍缺 IV 所需字段**。位置：卡片 24 行。需要补「是否收到 offer（received_offer）」与「首次 offer 的退款比例（offer_refund_ratio，不是 refund_amount/order_value）」，否则按 ② 采数无法复现 ① 的 IV 口径，也无法构造校准所需的响应点。
3. **DGP 控制组修复没有回归测试**。位置：`example.py:79-88`；`test_model.py` 无对应测试。建议新增：

```python
def test_simulated_control_matches_traditional_payoff(self) -> None:
    # 同一 V、r_s、c、s 下，控制组寄回记录应满足 refund_amount == V
    # 且 immediate_ntv == V * (s - c)。
    ...
```

### P2（同步前建议修）

4. **⑤ 的负例解释参数不精确**。位置：卡片 160 行。`example.py` 的最优 `best_alpha=0.333`，不是 0.41；实际 `gain_vs_baseline=-0.806292`；`lcv_delta` 在 α=0.41 时为 0.05。建议直接写「示例最优 α=0.333、gain=-0.81 元/单；差异来自订单价值 28、LCV 18、响应点 δ 0.02–0.05」，并给一个敏感性区间。
5. **⑤ 没有扣减逐单核验成本**。位置：卡片 158-159 行；`model.py:479-480`。`example.py` 用 `verify_cost=0.80`，说明这是现实成本。建议在 ⑤ 加一行「若按 0.80 元/单 × 55% 接受率，约 −0.44 元/单，月增约 −528 元」，或明确声明「本表按论文口径不含逐单核验成本」。
6. **两条台账 locator 区间偏短**。位置：`claim-ledger.json` 的 `r1-immediate-ntv`（32647-32907）与 `r1-subsequent-30d`（47951-48211）。建议放宽到覆盖系数行：Table 2 约 32647-33100；Table 5 约 47951-48300。
7. **测试回执 `output_sha256` 不稳定**。位置：`project-root/receipts/local-repro-unit-tests.json`。unittest 的耗时行每次不同，哈希不可复现。建议在计算哈希前剥离 `Ran ... in ...s` 行，或改为记录 `test_count=39`、`exit_code=0`、`summary_line` 而不把整段 stdout 哈希当证据。
8. **frontmatter 与仓库约定不一致**。位置：卡片 3-4 行。`doc_type: skill` 不在全局 CLAUDE.md 允许的 `prd|workflow|api|architecture|knowledge|analysis|other` 中；`module: operations_finance` 与 live vault 的 `module: 23-运营财务` 不一致。建议同步时改为 `doc_type: knowledge`、`module: 23-运营财务`（或先统一仓库约定）。
9. **manifest 状态机与审核目标不一致**。位置：`bundle-manifest.json` 的 `allowed_next_statuses: ["verified"]`，而本轮 `target_state: reviewed`。validator 对 `reviewed` 通过，但 manifest 没有 `reviewed`。建议修生成器或显式记录例外。
10. **② 的业务价值仍未量化**。位置：卡片 26、33 行。建议各加一句可验收的量级，例如「按 ⑤ 的假设，月退货 1,200 单时 NTV+LCV 增量约 5,976 元/月；若计入 0.80 元/单核验成本，约 5,448 元/月」，并注明这是 `BUSINESS_ASSUMPTION`。

### P3（可记录，不阻断）

11. **③ 代码 docstring 说「NTV 扣的是退款与处理成本」，漏了残值**。位置：卡片 70 行；公式本身含 `- r_s(1+c-s)`。建议改成「NTV 扣退款、处理成本并计入残值，不含商品成本」。
12. **① 缺 IV 排除性假设**。位置：卡片 17 行；`model.py:386-387` 已有正确表述。若 299 字符压不下，可删「α 越高接受率越高……」的展开，保留「阶段只通过 α 影响结果」。
13. **① 缺「裁定规则稳定」「个体间无干扰」**。论文的 AI prompts/parameters 固定、客户级随机分配支持这两条；建议在 ① 补半句，或至少引用论文 §2.2。
14. **⑤「把 1.44 美元 NTV 折成 0.19 美元利润」措辞略松**。位置：卡片 158 行。建议改为「论文另按 35% 毛利率给出 0.19 美元利润的示意值；NTV 不是利润，二者不是直接相乘」。
15. **论文的 salvage 在设定中「effectively zero」，卡片 ⑤ 用 s=0.10 是本地假设**。位置：卡片 149 行；论文 231 行。建议在 ⑤ 明写「论文设定 s≈0；本表示例用 s=0.10 以覆盖母婴配件的残值回收，属于本地假设」。
16. **`validate_records` 的反向校验可再严一格**。位置：`model.py:202-213`。建议拒绝「treated 且 `received_offer=False` 但 `offer_refund_ratio` 非 None」的记录。

---

## 6. 修改建议（按优先级）

1. **先改 ⑤ 的口径标签与成本项**（P1-1 + P2-5）：把 +5,976 拆成「NTV +5,616 / LCV +360 / 合计 +5,976」，并加一行逐单核验成本。这样对外解释时不会再出现「NTV 增量」与「收益增量」混用。
2. **再补 ② 的 IV 数据字段与 DGP 回归测试**（P1-2 + P1-3）：② 的数据清单加 `received_offer` / `offer_refund_ratio`；`test_model.py` 加一条控制组 DGP 测试。前者让卡片可执行，后者让上一轮的 bug 不会回归。
3. **最后修证据层与元数据**（P2-6/7/8/9）：放宽两条 locator、稳定测试回执哈希、统一 frontmatter 与 manifest 状态机。这些不影响五维分数，但影响同步后的可审计性。

---

## 7. 审核结论

**五维硬门结论：通过。**

- 总分 **7.55/10** ≥ 7；代码 **8.0/10** ≥ 7；各维 ≥ 6。
- 上一轮 6 项阻断问题 **6/6 确认实质修复**；第 2 条（控制组传统退货 + 残值）与第 3 条（offer/realized 比例分离）已逐行核对并通过实跑验证。
- MasterPrompt 三项强制项（① 原学科/降维理由、② 三轨验证、④ ≥2 真实 Skill 关联）均已出现，不构成契约阻断。
- 剩余 3 项 P1 是内容/契约修正，不是五维硬门失败；其中 `+5,976` 的口径标签与 ② 的 IV 数据字段应在同步前修完。
- 证据门禁：validator **pass**；完整资源 G0 仍 **blocked**，本轮通过只覆盖冻结主文可核对部分，不覆盖在线附录 A–D、平台数据与作者代码。

**一句话**：这版已经不再是上一轮的「擦线有条件通过」——代码维度有 1 分余量，6 项阻断项全部落地；但商业价值的 `+5,976` 口径和 ② 的 IV 数据契约还需一次校正，修完即可同步。

---

## 8. 增量复核（2026-11-05，第二轮补审）

**范围**：只复核协调者列出的 3 条残留修复与新增改动；不重打五维全部分。被审文件只读，本节追加，不覆盖 §1–§7。

### 8.1 新快照

| 文件 | 新哈希（前 16 位） | 与 `bundle-manifest.json` 一致 |
|---|---|---|
| 卡片 | `76468b0b0662227d` | 是 |
| `model.py` | `7008a2d1888f3ac5` | 是（未变） |
| `test_model.py` | `36b2ded108d41fc5` | 是 |
| `claim-ledger.json` | `e330b335805aa977` | 是 |
| `example.py` | `a282d6b0a9f99cfa` | 是（未变） |

### 8.2 增量核验

| 项 | 证据 | 结论 |
|---|---|---|
| ⑤ 算术 `5,616+360=5,976` | 卡片 155-158 行；实算 NTV 差 4.68×1,200=5,616，LCV 0.30×1,200=360 | 自洽 |
| ⑤ 净额 `5,976−528=5,448` | 卡片 159 行；0.80×1,200×0.55=528 | 自洽 |
| ⑤ 示例差异 `α=0.333`、`−0.806` | 卡片 162 行；`example.py` 实跑 `best_alpha=0.333`、`gain_vs_baseline=-0.806292` | 与实跑一致 |
| DGP 控制组回归测试 | `test_model.py:470-480` `test_simulator_control_arm_models_full_refund_on_ship_back`：筛 control 且 `refund_amount > 0`，断言 `refund_amount == order_value`、`salvage_recovery > 0`；旧 bug（`control_refund=0`）会使 `shipped` 为空，`assertTrue(shipped)` 直接失败 | 真锁住，不是恒真 |
| offer 字段一致性测试 | `test_model.py:482-496`：control 无 offer；treated 有 offer 时 `offer_refund_ratio ∈ {0.30, 0.50}`；无 offer 时 `None` 且 `refund_amount ∈ {0, order_value}`；旧 bug（realized ratio 冒充 offer ratio）会使拒收者的 ratio=0/1，`assertIn` 失败 | 真锁住 |
| 测试数量 41 | 实跑 `Ran 41 tests`，41/41 OK；卡片 ③ 与台账 `skill-impl-unit-tests` 均为 41 | 一致 |
| Table 2 locator | `32647-35247` 包含 `0.633@32976`、`0.352@32988`、`0.277@33000`、`Notes@33617`、`Standard errors@33624` | 覆盖系数行与表注 |
| Table 5 locator | `47951-50251` 包含 `1.916`、`0.251@48242`、`0.046`、`1.711@48264`、`Notes@48645` | 覆盖系数行与表注 |
| frontmatter | 卡片 3-4 行 `doc_type: knowledge`、`module: 23-运营财务` | 与仓库约定一致 |
| 卡片 ③ 未回归 | 当前 ③ 代码块与上一版逐字节相同，独立运行仍输出 22.34 / 27.32 / +4.98 | 无回归 |

### 8.3 残留与新增不一致

1. **台账 ROI statement 仍是旧口径（P2，原 P1-1 的台账部分未关闭）**。卡片 158 行已写「5,976 = NTV+LCV，5,616 才是 NTV」，并给出扣 528 后的 5,448；但 `claim-ledger.json` 的 `skill-roi-maternal-baby-example` 仍写「净交易价值增量约 5,976 元/月」，未提 5,448，也未改口径。这是卡片与台账的直接不一致。它是 `BUSINESS_ASSUMPTION` / `supports_candidate_verification: false`，不影响证据门禁，但「3 条残留全部修复」不成立。
2. **测试回执哈希仍不可独立复现（P2）**。回执 `output_sha256=3e0de0b...`，`hash_normalization` 只写「剥离 unittest 耗时行后计算」。我按替换耗时、删除整行、压缩空白、排序、只保留测试行、只保留 summary 等多种归一化均未复现该哈希；示例回执哈希 `6a02a41a...` 与实跑逐字节一致。测试 41/41 通过是独立事实，但回执哈希仍只能算弱证据，建议在回执里附归一化命令或归一化后文本。
3. **⑤「净额 +5,448」只扣了逐单核验成本，未扣 3–5 人日与 5 小时/月人工**（P3，非阻断）。卡片 159 行的「净额」是扣 528 后的数，161 行才列实施成本；两句连读不会误导，但「净额」一词最好改为「扣核验成本后」。
4. **⑤ 仍保留「把 1.44 美元 NTV 折成 0.19 美元利润」的旧措辞**（P3，原报告已列）。后半句「折算关系并非直接相乘」已纠偏；不影响增量结论。

### 8.4 结论

**7.55/10 的通过结论仍成立，不撤回。**

- 五维硬门未变：算法 7.5、应用 7.5、代码 8.0、技能 7.5、商业 7.0；总分 7.55；代码 ≥7；各维 ≥6。
- 增量修复实质有效：⑤ 算术自洽，DGP 两条新测试真锁住旧 bug，locator 覆盖系数行与表注，frontmatter 已对齐。
- 但协调者「3 条残留已全部修复」应修正为「2 条完整关闭 + 1 条部分关闭」：P1-2（② IV 字段）、P1-3（DGP 回归测试）完整关闭；P1-1 的卡片部分关闭，台账 statement 仍是旧口径。测试回执哈希也未达到可独立复现。
- 这两项是 P2 级一致性与弱证据问题，不构成五维硬门失败，因此不撤回通过；若同步要求「卡片、台账、回执三者严格一致」，则同步前应改台账一行并补回执归一化说明。

### 8.5 两条 P2 关闭确认（2026-11-05 补审）

| P2 | 现场核验 | 结论 |
|---|---|---|
| 台账 `skill-roi-maternal-baby-example` 仍是旧口径 | ledger 哈希 `b1635e18a5c9f6d1`；statement 已改为「NTV 5,616 + LCV 360 = 5,976（NTV+LCV）；扣逐单核验成本 528 后净额 5,448；不是利润」；assumptions 新增「逐单核验成本按 0.80 元 × 55% 接受率估」；卡片 ⑤ 158-159 行为同一口径；卡片哈希仍 `76468b0b0662227d`（未改） | **关闭** |
| 测试回执 `output_sha256` 不可独立复现 | 回执新增 `normalized_output`、`hash_recipe`、`hash_normalization`；现场 `sha256(normalized_output.encode('utf-8')) = 3e0de0b041d9989551fc9d7fe81013aee3e65bb052f66e12f6fcb6315657cf58`，与 `output_sha256` **完全一致**；实跑 41/41 后按同一正则归一化，结果与回执 `normalized_output` **逐字节一致** | **关闭** |

- **未发现本次改动引入新不一致**：`bundle-manifest.json` 的 ledger 哈希已同步为 `b1635e18...`，与实际文件一致；ledger validator 仍为 `valid: true`、`gate_status: pass`、20 claims、`errors: []`；卡片 ③ 代码块未变，仍可独立运行。
- **7.55/10 的通过结论不变**。原 §8.3 的两条 P2 残留均已关闭；§8.3 第 3、4 条为既有 P3，不在本次两项 P2 范围内，仍作记录但不阻断。
