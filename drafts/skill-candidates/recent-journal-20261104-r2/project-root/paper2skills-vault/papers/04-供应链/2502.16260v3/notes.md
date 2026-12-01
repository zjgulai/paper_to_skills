---
title: R2 论文阅读笔记 — Ising 购物篮组合优化
doc_type: knowledge
module: supply_chain
topic: ising-basket-assortment-optimization
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: ai
---

# 阅读笔记

- **论文**：Assortment Optimization Given Basket Shopping Behavior Using the Ising Model
- **作者**：Andrey Vasilyev（EPFL）、Sebastian Maier（UCL）、Ralf W. Seifert（EPFL / IMD）
- **期刊**：Production and Operations Management
- **DOI**：[10.1177/10591478261502217](https://doi.org/10.1177/10591478261502217)
- **首次在线**：2026-10-18
- **本次可读来源**：arXiv:2502.16260v3 [math.OC]（2026-10-20）的 PDF 与提取文本（164,394 字符）。POM 出版版、在线附录与作者代码均未取得。

## 模型

- 顾客购买的是**商品子集**：篮子 {i₁,…,i_k} ⊆ N，用二元向量 x 表示；每个商品最多买一件。
- 二元 Ising 模型（式 3a/3b）：

  `p_θ(x|S) = exp( Σ_{i∈S} θ_ii x_i + Σ_{i≠j, i,j∈S} x_i θ_ij x_j − A_θ(S) )`
  `A_θ(S) = log Σ_{x∈X(S)} exp( 同上 )`

- θ_ii 是单品吸引力；θ_ij（i≠j）是成对需求依赖，**互补为正、替代为负**。
- 在售集合缩到 S ⊆ N 时，只需把求和限制在 S 上——这正是「下架一个商品会改变其他商品概率」的来源。
- 经典 Ising 用 ±1 自旋变量；本文用 0/1。Proposition 1 给出两者之间的参数变换，估计可以在自旋侧做完再变换过来。

## 目标函数与难度

- 单件毛利 r_j；随机顾客在组合 S 下的期望毛利 `R(S) = Σ_{x∈X(S)} p_θ(x|S) · Σ_{j∈S} r_j x_j`。
- 优化问题 `max_{S⊆N} R(S)`（式 9）。目标函数乘正数不改变最优解，所以不需要顾客数。
- **Theorem 1：该问题是 NP-hard**；加容量约束仍然是 NP-hard（Remark 1）。

## 参数估计（本卡未实现）

- §4.1 Approximate Sparse MLE：ℓ₁ 正则化，ρ=0.015 用于稀疏网络可视化，ρ=0 由交叉验证选。
- §4.2 Density Consistency (DC)：闭式估计。
- 两者都先在自旋侧拟合全组合 N 下的销售数据，再用 Proposition 1 变换到 0/1 参数。
- 论文明确写：直接标准 MLE **即使在很小的问题实例上也不可行**（分区函数不可算）。

## 数值证据（作者报告，未独立复现）

- **Bakery 数据集（真实数据，§4.3）**：相对可分离模型的测试集**似然比**为 Δ_DC=e^{LL_DC−LL_BM}=1.93、Δ_SML=2.09、Δ_ML=2.64，约合平均对数似然提高 0.66 / 0.74 / 0.97。这是**拟合优度**，不是利润提升；三种估计都明显优于「各商品需求独立」的基准。
- **启发式对比（§6.1，合成数据）**：n=50、100 个随机实例，θ_ii∈[2,4]，成对边以 p_edge=0.2 生成，|θ_ij|∈[1,2] 并以 p_neg=0.8 取负，r_j∈[0.01,1]。
  - 平均毛利提升：模拟退火 **14.9%**、Revenue Weights 9.5%、Katz Weights 9.1%、Parameter Weights 2.8%。
  - 平均组合规模：SA 31.8、Revenue 38.8、Katz 39.5、Parameter 40.5 个单品。
  - 论文明确说明用**模拟数据而非真实数据**是为了在大量实例上得到稳健比较，不是单数据集结论。SA 参数：p_min=0.001、p_max=0.999、k_temps=10,000、d_obj=0.25、S_start=N、每次估值 10,000 次采样。

## 启发式算法

- Algorithm 3：单商品增删邻域、每个温度一次迭代、接受概率随迭代线性下降：
  `T ← −d_obj / log(p_max + (p_min − p_max)·i/k_temps)`，初始 `T = −d_obj/log(p_max)`。
- 三个基准都先给商品打分再扫前缀取最优 k：
  - Revenue：w_j = r_j
  - Parameter：w_j = r_j·exp(θ_jj + Σ_{i≠j} θ_ij)
  - Katz：w_j = r_j·C_Katz(j)

## 不能从现有来源确认的部分

- POM 出版版的排版、公式编号与附录（出版商页面与 PDF 均未取得）。
- 论文的在线附录、复现包与作者代码是否存在。
- 除 Bakery 之外是否还有真实交易数据的应用。
- §6.1 图 7/图 8 的具体数值分布（只有正文报告的平均值与规模）。

## 对萃取的直接影响

- 模型、目标函数、NP-hard 结论、SA 骨架、基准定义，主文足够支持**独立实现**。
- 但**估计器**只能做到小规模精确 MLE：论文自己的方法（稀疏近似 MLE / DC）未实现，论文也承认标准 MLE 不可扩展。因此卡片把「优化器」与「估计器」的适用规模分开写，不暗示本实现能直接上 50 个 SKU。
- 14.9% 与 9.5% 都是**合成实例**上的平均值，不是真实零售数据；卡片在 ⑤ 里明确标注了这一点，只把它当作方向旁证，不作收益承诺。
