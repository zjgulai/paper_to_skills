---
title: R2 候选验证报告
doc_type: analysis
module: supply_chain
topic: ising-basket-assortment-optimization
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: ai
---

# 候选验证报告

- 候选：`recent-journal-20261104-r2`
- 卡片：`Skill-Ising-Basket-Assortment-Optimization`
- 状态：`synced`（2026-11-05 由 owner 授权同步到正式 vault 与 paper2skills-code；`extracted → code_created → verified → reviewed → synced` 四跳均由 `validate_status_transition` 放行）
- 证据门禁 `pass`（目标状态 `reviewed`，21 条声明，0 错误）
- 独立五维审核：7.63/10，有条件通过（`review-report.md`），6 个阻断项已全部修复
- 允许的下一状态：无（`synced` 是终态）

## 已验证

| 项 | 方法 | 结果 |
|---|---|---|
| 冻结源完整性 | `sha256sum sources/paper.pdf` 对比 receipt | 一致：`ea864f04e31779c0…`，869,971 字节 |
| 卡片结构 | `card_structure.py --vault` | PASS：五模块齐全、标题层级正确、frontmatter 必填键齐全、无 `hash()` 调用 |
| ① 字数 | 非空白字符计数 | 295（上限 300） |
| ③ 代码块 | 抽取首块独立执行 | 退出码 0，打印 `[✓] 最小内核自检通过` |
| 代码测试 | `test_model.py`（unittest） | 47 项全过，仅标准库，Python 3.12 |
| 示例 | `example.py` | 退出码 0，断言通过 |
| 证据台账 | `validate_evidence_ledger.py --target-state reviewed` | `valid: true`，21 条声明，0 错误 |
| 台账回执路径 | 校验器解析 | 两个回执均在 `project-root/receipts/` 内存在 |

测试覆盖的关键行为：

- 篮子概率归一；θ_ij=0 时退化为各商品独立；成对项确实带因子 2（手算三组权重核对）。
- 空组合只含空篮、期望毛利为 0；负毛利商品在强互补下仍可能最优（亏损引流品）。
- 互补提升、替代压低联合毛利，方向与论文符号约定一致。
- 互补品的边际贡献高于自身毛利，替代品的边际贡献为负——这是本卡的核心论点，单独成测。
- 穷举最优在「两个弱单品 + 强互补」下选中成对组合；全部亏损时返回空组合。
- 毛利排序基准是**扫前缀取最优**；3 商品实例上它落在全上架，而最优是 {A,B}（前缀族无法表达「跳过 C、保留 B」）。
- 模拟退火在 5 商品实例上、三个随机种子下都命中穷举最优值；同种子可复现；非法温度/接受概率被拒。
- Gibbs 估计与精确值：独立模型误差 <10%，强耦合模型（6 商品链）误差 <5%；超过枚举上限时按解析值校验无系统偏差。
- 精确 MLE 能估回生成参数（真值 θ_(0,1)=1.2 → 估计 1.14，误差 0.055）；从未共现的商品对被排除而非驱向 −∞，单品项收敛到 logit(1/3)。
- 规模上限、越界索引、非有限值、margins 长度不匹配一律报错，不静默兜底。
- `profit()` 接受生成器输入（回归测试：曾被 `len(frozenset(...))` 提前消费，导致静默返回 0）。

## 未验证

| 项 | 原因 | 影响 |
|---|---|---|
| POM 出版版 PDF | 出版商需订阅，直连 403 | 公式编号、附录、图表版式均基于 arXiv v3 |
| 在线附录与复现包 | 未随 arXiv 提供 | 额外数值实验无法复核 |
| 作者代码 | 未定位 | 未做任何复现，代码是独立实现 |
| 论文数值的独立复现 | 无数据、无代码 | 卡片只引用作者报告值，`extract.md` 已逐条声明差异 |
| 真实母婴购物篮数据 | 无 | ROI 全部为 `BUSINESS_ASSUMPTION`，不可对外承诺 |

## 对抗性自审发现并已修复的缺陷

实现过程中发现 9 个真实缺陷，均已修复并补测试：

1. **固定步长梯度上升发散**：强互补参数下矩匹配迭代振荡，永远达不到容差 → 改为带回溯线搜索的似然上升，步长只在似然上升时接受。
2. **伪似然估计器有偏且慢**：3 商品 20,000 篮要跑 29 秒，且线型参数系统性偏高（θ_A 真值 0.8 → 估计 1.08）。它不是论文的方法，交付它会让人误以为可以扩展到真实目录 → **整体删除**，改为只提供小规模精确 MLE 并声明规模上限。
3. **基准实现与论文不符**：原 `revenue_ordered_assortment` 返回「按毛利取 top-k」，而论文的基准是「按权重排序后扫所有前缀取期望毛利最高的 k」→ 改为前缀扫描。
4. **退火温度调度顺序错**：原实现在接受判定前用 `step/temperatures` 算温度，与 Algorithm 3 的「初始 T=−d_obj/log(p_max)，每轮末更新」不一致 → 按伪代码重写。
5. **利润估计派发条件错**：原按 `self.n`（商品总数）决定用精确值还是 Gibbs，导致商品数 >10 时连 4 个商品的子集也走采样，白白引入 1% 误差 → 改为按在售商品数派发。
6. **`profit()` 消费生成器**：`len(frozenset(assortment))` 把生成器耗尽，随后 `expected_profit` 看到空集合，静默返回 0.0——所有组合都像不赚钱。→ 先固化一次再分派，补回归测试。
7. **未共现商品对的 MLE 没有有限解**：似然随 θ_ij → −∞ 单调上升 → 明确固定为 0，在 docstring 与测试中声明这是正则化而不是 MLE 的解。
8. **测试断言错**：`test_unobserved_pair_is_pinned_at_zero` 断言 `.get()` 返回 0.0，实际是键不存在 → 改为断言字典为空，并补「单品项 = logit(1/3)、边际概率 = 1/3」两条真断言。
9. **示例与叙述不符**：初版 4 商品示例中，相对毛利排序基准的增量有 65% 来自一个独立低毛利品，而不是互补效应，②「该砍替代品、保留互补品」被自己的示例反证 → 换成 3 商品实例（低毛利互补品 B 边际贡献 +2.85、正毛利替代品 C 边际贡献 −0.45），让示例真正支撑论文论点。

## 与论文的已知差异

1. **估计器**：论文用稀疏近似 MLE（ℓ₁，ρ 由交叉验证选）与 DC；本实现只做精确 MLE，上限 10 个商品。论文本身指出标准 MLE 在很小的问题实例上也不可行，因此本实现的规模上限不是实现缺陷，而是方法选择。
2. **参数化路径**：论文在自旋（±1）模型上拟合再用 Proposition 1 变换；本实现直接在 0/1 参数上拟合。两模型等价，数值路径不同。
3. **利润估计**：论文每次候选估值用 10,000 次 Gibbs 采样；本实现在 ≤10 个商品时用精确枚举，更大时默认 800 次全扫（误差约 1%）。
4. **基准**：只实现 revenue-ordered 一个基准，Parameter / Katz 权重未实现。
5. **d_obj**：论文在数值实验里固定 d_obj=0.25；本实现未给值时取最大单品毛利的绝对值，量纲一致但不等价。
6. **不包含**：容量约束（坑位数上限）、§5.2 的删边稀疏化分析、真实交易数据实验。

## 复现命令

```bash
cd drafts/skill-candidates/recent-journal-20261104-r2/project-root
python3 paper2skills-code/supply_chain/ising_basket_assortment_optimization/test_model.py
python3 paper2skills-code/supply_chain/ising_basket_assortment_optimization/example.py
```

```bash
# 在仓库根执行
python3 paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py \
  --root drafts/skill-candidates/recent-journal-20261104-r2/project-root \
  --ledger "paper2skills-vault/papers/04-供应链/2502.16260v3/claim-ledger.json" \
  --expected-candidate-id recent-journal-20261104-r2 \
  --target-state extracted --json
```

## 状态迁移记录

| 跳 | 结果 |
|---|---|
| `extracted → code_created` | 放行（台账 `target_state=code_created` 校验通过） |
| `code_created → verified` | 放行（需至少一条 substantiating claim，本卡有 12 条 `PAPER_RESULT` + 1 条 `LOCAL_REPRO`） |
| `verified → reviewed` | 放行（同上） |
| `reviewed → synced` | 放行（owner 授权同步到正式 vault 与 paper2skills-code） |

同步清单与逐文件哈希见 `sync-receipt.json`。`github` / `feishu` / `production` 未同步。

## 下一步

1. 补齐 POM 出版版与附录后，核对公式编号与是否有额外真实数据实验；据此修正 `notes.md` 与台账。
2. 再考虑本地镜像构建、图谱关系与业务归属裁决；同步前需人工 signoff（`sync.py` 本身没有证据门）。
3. 未经明确授权，不执行同步与发布。
