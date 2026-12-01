---
title: R1 候选验证报告
doc_type: analysis
module: operations_finance
topic: returnless-partial-refund-policy
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: ai
---

# 候选验证报告

- 候选：`recent-journal-20261104-r1`
- 卡片：`Skill-Returnless-Partial-Refund-Policy`
- 状态：`reviewed`（2026-11-05 晋级，经 `code_created → verified → reviewed` 两跳校验）
- 证据门禁 `pass`（目标状态 `reviewed`）；五维审核 7.55/10 通过（`review-report-round2.md`）
- 允许的下一状态：`synced`（需人工 signoff 后执行，未执行）

## 已验证

| 项 | 方法 | 结果 |
|---|---|---|
| 卡片结构 | `card_structure.py --vault` | PASS：五模块齐全、标题层级正确、frontmatter 必填键齐全、无 `hash()` 调用 |
| ① 字数 | 非空白字符计数 | 300（上限 300） |
| ③ 代码块 | 抽取首块独立执行 | 退出码 0，打印 `[✓] 最小内核自检通过` |
| 代码测试 | `test_model.py`（unittest） | 41 项全过，仅标准库，Python 3.12 |
| 证据台账 | `validate_evidence_ledger.py --target-state extracted` | `valid: true`，20 条声明，0 错误 |
| 台账回执路径 | 校验器解析 | 两个回执均在 `project-root/receipts/` 内存在 |

测试覆盖的关键行为：

- 净交易价值 = 交易额 − 退款 − 处理成本，并显式标注「不等于利润」。
- ITT 分母为全部被分配客户（构造 100 名处理组、仅 40 人收到退款，仍有 200 个观测）。
- per-protocol 比较在存在选择时高估效应（构造对照，差异 > 10）。
- 分阶段效应可精确恢复（−12 / +3）。
- 以阶段为工具的 Wald 比可恢复精确线性关系；常数工具被拒绝。
- 校准在观测区间内找到内点最优；单调情形被标为边界解；区间外求值被拒绝，不外推。
- 单一阶段数据被明确拒绝，不会落入奇异矩阵。
- 弱工具按第一阶段相关系数拒绝，非有限值直接报错。
- 逐单核验成本可从政策收益中显式扣除。
- 安全/召回/卫生/证据不清/高频索赔一律转人工。

## 未验证

| 项 | 原因 | 影响 |
|---|---|---|
| 原始出版版 PDF | 直连 HTTP 403，未取得 | 公式符号、表格版式、权利声明均基于抽取文本 |
| 在线附录 A–D | 未取得 | 随机化平衡、AI 流程、校准参数、90 天附表无法复核 |
| 研究数据与作者代码 | 未定位/未授权 | 未做任何复现，代码是独立实现 |
| 论文数值的独立复现 | 无数据、无代码 | 卡片只引用作者报告值，`extract.md` 已逐条声明差异 |
| 真实母婴数据 | 无 | ROI 全部为 `BUSINESS_ASSUMPTION`，不可对外承诺 |
| 独立审核 | 本轮不执行 | 状态停在 `code_created`，不得标记 `verified`/`reviewed` |

## 对抗性自审发现并已修复的缺陷

首轮实现存在 7 个真实缺陷，均已修复并补测试：

1. 弱工具用绝对阈值 `1e-12` 判定，且 NaN 会绕过 → 改为相关系数阈值 + 有限值校验。
2. `simulate_study` 扣了逐单核验成本，但 `policy_payoff` 没有对应参数 → 增加 `claim_handling_cost`，默认 0 表示与论文口径一致。
3. `summarize(records, outcome)` 把任意 outcome 写进 `total_ntv_itt` → 移除该参数，口径固定为总 NTV。
4. `validate_records` 未校验 `treated` 类型，`"False"` 会被当成处理组 → 强制布尔。
5. `fit_linear_response` 无调用方且与 `ols_hc1` 的最小样本要求冲突 → 删除。
6. `estimate_phase_effects` 的 `treated` 计数用了两阶段总数 → 按阶段统计。
7. 单一阶段数据会让 `summarize` 触发奇异矩阵 → 明确拒绝并要求两阶段齐全。

同时删除了两个恒真测试（断言常量、只验证 best 落在自身区间），替换为手算均值差、边界解标记、HC1 尺度、阶段主效应不平衡单元等真实断言。

## 审核后修复（第二轮）

首轮五维审核 7.00（擦线、有条件），阻断项与 P1 已修：

1. **① 补 MasterPrompt 强制项**：写明方法出自市场营销学与服务运营的收益管理，并给出跨境母婴的降维理由（单值低、退货成本由运费与质检主导）。
2. **模拟器 DGP 修正**：控制组原本 `control_refund = 0.0`（等于「不退款」），改为按论文传统退货建模——寄回则全额退款并回收残值；处理组补上「未收到 offer」分支（约 65% 收到）；IV 改用 offer 比例而非已实现退款比例。
3. **补残值字段**：`immediate_ntv` 增加 `salvage_recovery`，与式 (1) 的 `s` 对齐；默认 0 即 Table 2 脚注口径。
4. **比例口径拆分**：`realized_refund_ratio`（实付/交易额）与 `offer_refund_ratio`（offer 水平）分开，避免把接受决策混进第一阶段。
5. **③ 补 LCV**：最小内核现在输出 NTV+LCV，与完整模块一致。
6. **措辞降级**：②④ 的「策略性索赔分层」改为「高风险索赔标记」，与代码里的二值路由一致。
7. **⑤ 解释差异**：说明示例脚本与卡片表格用的是两组不同参数，方向不同不构成矛盾。

## 第二轮审核后修复

第二轮五维审核 **7.55/10 通过**（代码 8.0），审核者另列三条残留，均已修：

1. **⑤ 口径更正**：原文把 +5,976 写成「NTV 增量」，实际 5,616 是当期 NTV、360 是 LCV，5,976 是二者之和；已分列，并补扣逐单核验成本 −528 元/月，净额约 +5,448 元/月。
2. **② 数据清单补 IV 字段**：增加 `received_offer` 与 `offer_refund_ratio`；并补两条 DGP 回归测试（控制组寄回必须全额退款且计残值；offer 字段一致性），测试数 39 → 41。
3. **元数据与证据层**：frontmatter 改为仓库惯例的 `doc_type: knowledge` + `module: 23-运营财务`；Table 2 / Table 5 的 ledger locator 放宽到覆盖系数行与表注；测试回执哈希剥离 unittest 耗时行，便于跨机复核。

## 与论文的已知差异

1. **控制变量**：论文的 ITT 含人口统计、历史购买与退货、初始退货特征等控制；本实现只做单变量 ITT + 阶段主效应。
2. **2SLS 设定**：论文用阶段作为退款比例的工具做完整两阶段估计；本实现只提供恰好识别的一元 Wald 比。
3. **校准**：论文用估计出的响应函数构造收益曲线；本实现只在观测到的 α 区间内分段线性插值，拒绝外推。
4. **不包含**：平台多模态 AI 裁定流程、碳排放估算、个性化退款比例。

## 复现命令

```bash
cd drafts/skill-candidates/recent-journal-20261104-r1/project-root
python3 paper2skills-code/operations_finance/returnless_partial_refund_policy/test_model.py
python3 paper2skills-code/operations_finance/returnless_partial_refund_policy/example.py
```

```bash
# 在仓库根执行
python3 paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py \
  --root drafts/skill-candidates/recent-journal-20261104-r1/project-root \
  --ledger "paper2skills-vault/papers/23-运营财务/10.1287-mksc.2025.0618/claim-ledger.json" \
  --expected-candidate-id recent-journal-20261104-r1 \
  --target-state extracted --json
```

## 下一步

1. 补齐原始 PDF 与在线附录 A–D，核对平衡性、校准参数与 90 天附表；补齐后按附录修正 `notes.md` 与台账中的 `UNKNOWN` 条目。
2. ~~由非萃取者执行五维评分~~ → 已完成：7.55/10 通过（第二轮）。
3. 再考虑本地镜像构建、图谱关系与业务归属裁决；同步前需人工 signoff（`sync.py` 本身没有证据门）。
4. 未经明确授权，不执行同步与发布。