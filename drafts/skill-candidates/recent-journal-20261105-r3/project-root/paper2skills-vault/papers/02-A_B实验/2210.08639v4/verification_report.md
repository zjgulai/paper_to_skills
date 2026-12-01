---
title: R3 候选验证报告
doc_type: analysis
module: ab_testing
topic: design-based-confidence-sequences
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: ai
---

# 候选验证报告

- 候选：`recent-journal-20261105-r3`
- 卡片：`Skill-Design-Based-Confidence-Sequences`
- 状态：`synced`（2026-11-05 由 owner 授权同步到正式 vault 与 paper2skills-code；`extracted → code_created → verified → reviewed → synced` 四跳均由 `validate_status_transition` 放行）
- 证据门禁 `pass`（目标状态 `reviewed`，19 条声明，0 错误）
- 允许的下一状态：无（`synced` 是终态）

## 已验证

| 项 | 方法 | 结果 |
|---|---|---|
| 冻结源完整性 | `sha256sum sources/paper.pdf` | 一致：`583134e3a6c9684c…`，563,353 字节 |
| 许可 | 检查 arXiv v4 全文是否含 INFORMS AI 使用限制 | 未含；若改用出版版必须重新核对 |
| 卡片结构 | `card_structure.py --vault` | 见下 |
| ① 字数 | 非空白字符计数 | 299（上限 300） |
| ③ 代码块 | 抽取首块独立执行 | 退出码 0，打印 `[✓] 最小内核自检通过` |
| 代码测试 | `test_model.py`（unittest） | 43 项全过，仅标准库，Python 3.12 |
| 示例 | `example.py` | 退出码 0，三个场景均按预期停时 |
| 证据台账 | `validate_evidence_ledger.py --target-state extracted` | `valid: true`，19 条声明，0 错误 |

测试覆盖的关键行为：

- Lambert W₋₁ 满足 `w·e^w = z` 且 `w ≤ −1`；越界参数被拒。
- η² 在 α=0.05、t*=10 时为 0.8212，满足一阶条件 `t·η²+1 = -W₋₁(-α²/e)`，且是半宽在 t* 处的数值极小点。
- IPW 在随机分配下无偏（20,000 次抽样均值落在 0 附近）。
- 方差上界按 Theorem 2.1 的公式逐项核对（手算三组）。
- 倾向分贴 0/1 直接报错（Assumption 2.1），不静默放大权重。
- **半宽按 1/√(n·t) 收缩**：4 倍样本半宽约减半（0.53）、16 倍约 0.28；若错实现成 1/(n·t) 会是 0.25 与 0.0625。
- 总单元格相同时，分几期不影响半宽（1/(t·n) 与单元格总数一一对应）。
- 每期单元数不一致直接报错，不静默算错（staggered adoption 未实现）。
- 零效应下 200 次模拟的 time-uniform 路径覆盖通过 ≥95% 的断言（实测约 0.99；把半宽压到 0.7 倍时降到约 0.93，说明该测试能区分逐点 CI）。
- 真实负效应在 16 期内被检出（循环上限 60 期，断言 ≤25）。
- 决策规则四个分支与 t_min 闸门各自有独立断言。

## 五维审核（第一轮）发现的缺陷与处置

五维评分 7.55（有条件通过），另有三方核验与对抗复核，共提出 6 个阻断项与若干建议。逐条处置：

1. **η 公式符号错（会改变所有区间宽度与停时）**：实现用 `-α²·e`，按 Appendix F 的 `∂f/∂x=0` 推导应为 `-α²/e`。已用 Appendix F 原文（char 179824）与独立数值 argmin 双重确认，改为 `-α²/e`；α=0.05、t*=10 时 η² 从 0.5927 变为 **0.8212**。顺带修掉了 α≥1/e 无解的契约违反。
2. **测试自证**：`test_reproduces_paper_setting` 把实现输出 0.5927 当论文值写死 → 改为验证一阶条件 `S·η²+1 = -W₋₁(-α²/e)` 与数值极小点。
3. **覆盖率测试只查末期**：`test_zero_effect_path_coverage` 声称 time-uniform 却只检查最后一次区间 → 改为检查每个前缀，任一漏掉即失败。
4. **附录可得性陈述错误**：原文称「在线附录 A–F 未取得」，实际提取文本包含完整 A–F（char 129989 起；D 在 153698、E 在 158536，标题前有换页符）。η 公式正是从附录 F 核对出来的。
5. **manifest 路径错**：`paper_id` 取 arXiv id（`2210.08639v4`），但目录名写成了 `arxiv-2210.08639v4`，导致 `claim_ledger_path` 等四个指针指向不存在的文件 → 目录改名为 `2210.08639v4`。
6. **ROI 高估约 2 倍**：原算法把 2,000 单元/期全部计入受损，但只有 50% 在处理组。改为只算处理组用户-天 × 真实效应 −2.0pp（而非停时观测值）≈ 3.2 万元 GMV。该轮先写成 9,000 用户-天/0.97 万元，第三轮按 10 seed 中位 10.5 天校正为 **8,750 用户-天 / 0.95 万元**（当前值）。同时补上「假设效应持续」与「14 天窗口只够判有害」两条边界。
7. **输入校验缺口**：`eta_squared=inf`、NaN 区间、NaN 阈值原来被接受；倾向分只查 `0<p<1`，`p=1e-300` 会溢出或除零。已补 `MIN_PROPENSITY=1e-6` 与有限性校验，并各补一条测试。
8. **示例无断言**：`example.py` 无条件打印 `[✓] demo ok`，且文档说无效场景「应判停」但实际跑满 40 期 → 补断言，并把文档改成「本设定下判不了」。
9. **④ 关系方向错**：`Skill-Sequential-AB-Testing` 被写成「前置」，实为替代方案；switchback 被写成「延伸」但论文原生支持且本卡实现未处理序列相关；geo DML 被写成「可组合」但它的输出不是逐期 cell。三处均改写并补了限制说明。
10. **① 缺「反直觉/迁移」说明**：补上有限总体（design-based）与主流超总体 A/B 的对照。

## 对抗复核（第二轮）发现并修复

对抗复核判定 `survives=false`，5 条阻断项。其中两条是第一轮漏掉的**逻辑/事实错误**：

1. **回滚判定过宽（逻辑错误）**：原条件 `upper < 0 且 lower < -δ_harm` 只证明「显著为负」且「最坏端点超阈值」。区间 [−1.8pp, −0.2pp]、δ_harm=1pp 会被判回滚，而真实效应可能只有 −0.2pp，仍在可接受范围内。改为 `upper < -δ_harm`（整个区间都在阈值以下）。**修复后有害场景的中位停时从 5 期推迟到 11 期**——原来看起来「早停很快」，其实是判定太松。
2. **附录陈述仍然错**：第一轮改成「A/B/C/F 有、D/E 缺」，实际 A–F 全部在文本里（D 在 char 153698、E 在 158536，标题前有换页符，正则会漏）。已在 notes / extract / 台账 / manifest 四处改为全部可得。
3. **样本量口径错**：② 原写「CS 约 35 天」，那是把固定时点检验的 1.8 万/臂直接套到 CS 上。10 seed 实测：每期 5,000 用户时有害约 11 期、无差异约 15 期、+1.5pp 约 19 期；若真效应只有 +0.8pp，120 期内基本停不下来。已改写并明确「δ_gain 是决策阈值，不是 14 天内的检出承诺」。
4. **台账与卡片不一致**：卡片 ⑤ 与台账对同一条 ROI 差约 2 倍。最终统一为 8,750 处理组用户-天 / 3.2 万元 GMV / 0.95 万元毛利（中间曾用过 9,000/0.97 万，已废弃）。
5. **`p` 与多市场口径**：固定 50/50 分流时 `p` 就是设计常数，不需要逐次记录；只有自适应分配才需要。场景二把「市场」当 unit 不可行（3 个市场半宽约 26pp）。两处均已改写。

另修复：`stop_futile` 的措辞（不是「没有损失」而是「损失在容忍带内」）、`active` 字段与实现等长期约束的冲突（已删）、switchback 的方差处理说明（应走 Theorem 4.1 单序列而非粗化）、模型 docstring 的「渐近」措辞与 Lambert 注释。

## 自审阶段发现的缺陷（萃取时）

1. **半宽分母写错**：初版用 `1/(t·总单元格数)`，等于多除了一次 t，会让区间随期数变窄而虚报精度。按 Theorem 4.3 的 `1/(t·n)` 改为按单元格总数归一，并补了「同总单元格、不同期数应同宽」的测试。
2. **没有拒绝非等长期**：`1/(t·n)` 假定每期单元数相同。补了等长校验，遇到 staggered 数据直接报错——宁可拒绝，也不悄悄算错。

## 未验证

| 项 | 原因 | 影响 |
|---|---|---|
| 出版版 PDF | 订阅墙 | 公式编号与版面基于 arXiv v4 |
| 出版版 | 订阅墙 | 公式编号与卷期信息无法核对（在线附录 A–F 已在 arXiv v4 中） |
| 作者代码 | 未定位 | 未做任何复现 |
| Netflix 数据 | 未公开 | 未复现论文的停时案例 |
| 真实母婴数据 | 无 | ROI 全部为 `BUSINESS_ASSUMPTION` |

## 与论文的已知差异

1. **只做 asymptotic 档**：exact 置信序列（Theorem 3.2）需 Kummer 合流超几何并对 τ 反演，未实现。
2. **不做协变量降方差**：Theorem 5.1/5.2 需要预训练预测值，未实现。
3. **不支持 staggered adoption**：论文允许每期单元数变化，本实现要求等长。
4. **决策规则是业务层**：论文只给统计保证，「停并回滚 / 停并放量 / 判无效」四档与 δ_harm/δ_gain/t_min 都是本项目定义。

## 复现命令

```bash
cd drafts/skill-candidates/recent-journal-20261105-r3/project-root
python3 paper2skills-code/ab_testing/design_based_confidence_sequences/test_model.py
python3 paper2skills-code/ab_testing/design_based_confidence_sequences/example.py
```

## 状态迁移记录

| 跳 | 结果 |
|---|---|
| `extracted → code_created` | 放行 |
| `code_created → verified` | 放行（12 条 `PAPER_RESULT` + 3 条 `LOCAL_REPRO` 支撑） |
| `verified → reviewed` | 放行 |
| `reviewed → synced` | 放行（owner 授权同步到正式 vault 与 paper2skills-code；业务映射已先补录） |

同步清单与逐文件哈希见 `sync-receipt.json`。`github` / `feishu` / `production` 未同步。

晋级依据：第四轮五维 **8.63 通过（无阻断）**、对抗复核 `survives=true`（独立复评 8.62）、代码复验通过、跨文档一致性核对无误。**晋级后未重新评分。**

## 下一步

1. 由非萃取者执行五维评分与对抗复核。
2. 取得出版版后核对公式编号与卷期信息；exact 档与协变量降方差的细节已在附录 C/D 中，可继续补实现。
3. 同步前需 owner 明确授权。
