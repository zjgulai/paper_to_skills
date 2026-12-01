---
title: R3 萃取映射 — 论文内容到五模块
doc_type: analysis
module: ab_testing
topic: design-based-confidence-sequences
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: ai
---

# 萃取映射

本文件记录卡片每个模块的依据与改写边界。**字符偏移相对 `paper-text.txt`**（arXiv v4 提取文本），不是 PDF 页码；出版版未取得，公式编号与版面未与出版版核对。

## ① 算法原理

| 卡片说法 | 论文依据 | 处理方式 |
|---|---|---|
| design-based，只对随机分配做推断 | §2 与 Assumption 2.1 | 用自己的话重述 |
| CTE 的 running mean | Definition 4.1 与式 (8) | 保留 estimand 名称，不用「累计效应」替代 |
| 半宽公式 | Theorem 4.1（char 51329）与 Theorem 4.3（char 69547） | 保留结构，把 `1/(t·n)` 与 `S` 的关系写清楚 |
| 按 1/√(nt) 收缩 | Theorem 4.3 后的原文 "width further scale approximately with 1/√n" | 明确写「不是 1/(n·t)」，防止实现时把区间做窄 √n 倍 |
| Ville 不等式 ⇒ 任意停时合法 | §4 引言 | 概括，不展开证明 |
| 假设清单 | Assumption 2.1 / 4.1–4.4 | 只列对实现有约束的五条 |
| 母婴降维点 | 无（本项目构造） | 见下节 |

## ② 应用案例

| 卡片场景 | 来源 | 改写边界 |
|---|---|---|
| Listing / 价格测试每日巡检 | 论文的「随时看」动机（Fig.1） | 场景、阈值、金额均为**本项目构造** |
| 多市场滚动上线 | 论文的 panel / staggered adoption 讨论（Theorem 4.3 后） | 论文支持单元进出，但**本实现不支持**，卡里已写明 |

三轨验证（成本／合规／风险）是 MasterPrompt 强制项，论文未涉及；其中「CTE 不是累计效应」「单元间干扰需粗化」是本项目加的约束。

## ③ 代码模板

| 实现 | 对应论文 | 差异声明 |
|---|---|---|
| `lambert_w_minus_one` | Appendix F（char 181956） | Newton 迭代；论文未给数值算法 |
| `eta_squared_for` | Appendix F（char 179824） | 由 `tη²+1 = -W₋₁(-α²/e)` 解出；`α=0.05`、`t*=10` 时 η²=0.8212。**注意是 `-α²/e`，不是正文提取文本里看似 `-α²·e` 的写法** |
| `ipw_estimate` / `variance_bound` | Theorem 2.1（式 5） | 逐单元格实现；面板版按单元求和 |
| `ConfidenceSequence` | Theorem 4.1 / Lemma 4.2 / Theorem 4.3 | 三者合一：前置系数 1/(t·n)、S 为单元格方差之和 |
| `decide` | 无直接对应 | **纯业务规则**，四个动作由本项目定义，论文只给统计保证 |

**未实现的论文方法**：

1. **Exact 置信序列（Theorem 3.2）**——需要 Kummer 合流超几何并对 τ 反演，纯标准库数值不稳；只做 asymptotic 档。附录 C（char 141039）给了闭式 exact 版本、附录 D（char 153698）是其证明，本实现均未采用。
2. **协变量降方差（Theorem 5.1/5.2）**——需要预训练预测值 `Ŷ`，本卡不做。
3. **Staggered adoption**——论文支持每期单元数变化，本实现要求每期单元数固定，遇到不等长直接报错而不是悄悄算错；卡片 ③ 已声明该限制。

`example.py` 的合成数据是自造的（已知分配概率 0.5、二值结果），用于验证停时行为；论文的 Netflix 数据未取得。

## ④ 技能关联

| 关联 | 依据 |
|---|---|
| [[Skill-Sequential-AB-Testing]] | alpha-spending 要求事前定看几次；本卡是 anytime-valid。二者是替代关系，不是互补 |
| [[Skill-Switchback-Experiment-Design]] | 处理时间共享与遗留效应，补本卡的「单元间无干扰」假设 |
| [[Skill-CUPED-Variance-Reduction]] | 先用 CUPED 降低每期方差，再喂进本卡的序列，区间更窄、停得更早；两层可叠加 |
| [[Skill-Geo-Incrementality-DML]] | 概念相关（同为面板增量），但它的输出是单个估计而非逐期 cell，不是现成配方 |

五张卡在活动库中各存在一份（含前置 [[Skill-AB-Experimental-Design]]），关系方向待 owner 审核，不自动写入图谱。

## ⑤ 商业价值

卡片中的停时分布（10.5 / 15 / 19 期）来自合成模拟，8,750 处理组用户-天、3.2 万元 GMV、0.95 万元毛利全部是**本项目假设**，论文没有对应数字。论文报告的是方法性质（渐近 time-uniform 覆盖、停时）与一个 Netflix 案例，不能换算成母婴跨境收益。**Table 2 把 coverage 写成 Type-1 Error（98/97/96），数值上应为覆盖率，卡片不引用该列。**

## 未采用的内容

- 多臂老虎机下的应用（Appendix A）——超出本卡范围。
- 模拟中 AR(1) / Cauchy 噪声的完整对比——属于方法性质验证，不是业务决策。
