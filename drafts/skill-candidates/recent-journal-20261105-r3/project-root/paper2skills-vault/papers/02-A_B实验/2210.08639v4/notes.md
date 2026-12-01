---
title: R3 论文阅读笔记 — Design-Based Confidence Sequences
doc_type: knowledge
module: ab_testing
topic: design-based-confidence-sequences
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: ai
---

# 阅读笔记

- **论文**：Design-Based Confidence Sequences: A General Approach to Risk Mitigation in Panel Experiments
- **作者**：Dae Woong Ham、Michael Lindon、Martin Tingley、Iavor Bojinov
- **期刊**：Management Science
- **DOI**：[10.1287/mnsc.2024.08235](https://doi.org/10.1287/mnsc.2024.08235)
- **首次在线**：2026-08-10（Crossref 冻结快照）
- **本次可读来源**：arXiv:2210.08639v4（2026-08-20）的 PDF 与提取文本（187,089 字符）。**在线附录 A–F 全部在这份文本里**（char 129989 起）：A 多臂老虎机示例 130165、B Theorem 2.1 证明 132574、C exact 序列闭式 141039、D Theorem 3.2 证明 153698、E Theorem 4.1 证明 158536、F η 优化 179824。出版版仍未取得。

## 问题

实验在跑，运营想每天看、看到不好就停。按固定时点反复做检验会把第一类错误抬高（Fig.1：α=0.10、500 次观测时达 70%）。已有的 anytime-valid 方法只覆盖独立用户的普通 A/B，处理不了同一单元跨期重复观测与 carryover。

## 方法

- **设计型（design-based）**：把潜在结果当固定常数，只对随机分配做推断。估计目标是样本内的**同期处理效应 CTE**——在已观测到的历史分配路径下，今天多给一次处理的短期效应。
- **估计量**：每期逆概率加权 `τ̂_t`，再对 1..t 取累积平均。
- **方差上界**（Theorem 2.1）：`σ̂²_{t|t-1} = 1{W=1}Y²/p(1)² + 1{W=0}Y²/p(0)²`。用 `a²+b² ≥ 2ab` 把不可同时观测的 `Y(1)Y(0)` 换成上界。
- **序列**（Theorem 4.1）：`(1/t)Στ̂_j ± (1/t)·sqrt(((S·η²+1)/η²)·log((S·η²+1)/α²))`，由 Ville 极大不等式给出 `Pr(∀t, τ̄_t∈V_t) ≥ 1−α`。
- **标准 A/B**（Lemma 4.2）：同一形式，`1/n` 与 `S_n`。
- **面板**（Theorem 4.3）：`1/(t·n)` 前置系数，`S_{·,t}` 为全部单元格方差上界之和；因此净收缩约 `1/sqrt(n·t)`（论文原文 "scale approximately with 1/√n"）。
- **η 选择**（Appendix F，char 179824）：令 `f(x)=((tx+1)/(t²x))·log((tx+1)/α²)`，`x=η²`；由 `∂f/∂x=0` 得 `tη²+1 = -W₋₁(-α²/e)`。论文全部算例取 `t*=10`，但**论文没有报告具体 η² 数值**；本实现按 `-α²/e` 算得 `α=0.05`、`t*=10` 时 `η²≈0.8212`。**参数是 `-α²/e` 不是 `-α²·e`**——正文 §4 的叙述与提取文本的排版容易读错，Appendix F 的推导是准的。
- **协变量降方差**（Theorem 5.1/5.2）：用只依赖 `t−1` 及以前信息的预测 `Ŷ` 构造 proxy outcome，对残差做 IPW；本实现未覆盖。

## 主要结论

- 区间随时间演化，**任何数据依赖的停时都合法**，不需要事前规定看几次。
- 面板情形下带子宽度按 `1/sqrt(n·t)` 收缩。
- 论文自述局限：CATE 线性于潜在因子、无尖锐理论保证、**有成本约束时实验仍优于算法**。

## 不能从现有来源确认的部分

- 出版版的公式编号与卷期信息。
- 作者是否公开实现与复现包。
- 论文 Table 2 把 coverage 写成 Type-1 Error（98/97/96），按数值应为覆盖率；卡片不引用该列。

## 对萃取的直接影响

- Theorem 4.1 / Lemma 4.2 / Theorem 4.3 与 Appendix F 的公式在提取文本里可读，足以做**独立实现**。
- exact 置信序列（Theorem 3.2）需要 Kummer 函数并对 τ 反演，纯标准库数值不稳，**不实现**，在卡与 `extract.md` 里声明。
- 卡片必须写死三条边界：CTE 不是累计效应、`p` 必须是分配时点已知的（固定比例分流由设计给出，自适应分配才需逐期记录）、指标应为二值或有界。
