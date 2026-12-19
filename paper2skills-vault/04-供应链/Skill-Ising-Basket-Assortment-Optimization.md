---
title: Ising 购物篮组合优化（Ising Basket Assortment Optimization）
doc_type: knowledge
module: 04-供应链
topic: ising-basket-assortment-optimization
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill Card: Ising 购物篮组合优化

## ① 算法原理

源自统计物理：Ising 模型由 Lenz（1920）与 Ising（1925）为磁性相变提出；本文把成对马尔可夫随机场迁到零售选品。顾客买的是一篮子：θ_ii 是单品吸引力，θ_ij 是成对耦合（互补为正、替代为负），p(x|S) ∝ exp(Σθ_ii x_i + Σ_{i≠j} x_iθ_ij x_j)，期望毛利 R(S)=Σ_x p(x|S)·Σ_{j∈x} r_j。下架一个商品会改变其余商品的购买概率，按单品毛利排序会选错；最大化 R(S) 是 NP-hard，用模拟退火搜。假设：每单每品一件、只有成对交互、θ 于全集估得且期内稳定、无容量约束、r_j 是毛利非净利。降维点：奶瓶—奶嘴天然互补，砍长尾常连带主销。

## ② 母婴出海应用案例

**场景一：喂养小类的在售组合瘦身**

- 业务问题：奶瓶小类铺了 12 个 SKU。运营按「单品毛利排序」砍尾部：低毛利的配件先被砍，高毛利的替代款留下。结果主推款连带掉量——配件是主推款的使用前提，而替代款在蚕食主推款。单品毛利这个指标同时高估了替代品、低估了互补品。
- 数据要求：订单级购物篮（同一订单内的 SKU 集合，另需未购买会话的曝光基数）；每个 SKU 的单件毛利 r_j（售价 − 采购 − 头程 − 平台佣金 − 履约）；退货率与退货后残值；样本需覆盖被评估的全部 SKU，不要求覆盖所有组合——按「商品对的共现覆盖率」和参数稳定性决定样本量；SKU 编号与 listing 一一对应。
- 预期产出：当前组合、毛利排序基准、Ising 最优三者的期望毛利对比；每个 SKU 的**边际贡献**（加入或移除它对整体期望毛利的影响）与自身毛利的差；建议下架清单及其 θ_ij 依据（哪几对互补、哪几对替代）。
- 业务价值：把「砍哪个 SKU」从单品指标改成组合指标，避免砍掉低毛利但高贡献的配件。

**场景二：低价新品的引进评估**

- 业务问题：供应商推一款低价奶瓶，单品毛利只有 2 元。单看毛利不值得上架；但它会不会把 9 元毛利的主推款吃掉，只有把替代关系估出来才知道。
- 数据要求：在场景一基础上，用同类目的历史替代关系作先验；新品没有历史 θ，必须标注为外推而不是估计。
- 预期产出：引进前后的组合期望毛利差；若为负，给出「不引进」或「只做引流位、不进主推组」的结论；新品 θ 的先验区间与敏感性。
- 业务价值：把新品评估从「单品毛利够不够」改成「对现有组合是净增益还是净侵蚀」。

**三轨验证（两个场景都适用）**

- 成本验证：毛利 r_j 必须扣全链路成本（采购、头程、佣金、FBA/履约、退货处理），只算采购差价会把亏损品算成盈利品；下架还要计库存清理与 listing 权重损失。
- 合规验证：奶嘴、牙胶等入口品类涉及材质与认证（如 CPC、FDA），下架不等于免责，上架未经认证的 SKU 换组合收益也不允许；组合优化不能突破品类合规边界。
- 风险验证：缺货时组合会退化成子集，必须验证「主推款断货 + 只剩替代品」的兜底收益；新品与季节性 SKU 的 θ 是外推值，不得当作估计值使用；本实现只能对不超过 10 个 SKU 精确估计参数，更多 SKU 需先用论文方法估好 θ 再优化。

## ③ 代码模板

最小决策内核（标准库即可运行）。下方是**独立实现，不是论文复现**：论文的稀疏近似 MLE 与 DC 估计未实现，SKU 超过 10 个时请先用论文方法估好 θ 再喂给优化器。完整实现（Gibbs 采样估利润、精确 MLE、毛利排序基准与 47 项单元测试）见 `paper2skills-code/supply_chain/ising_basket_assortment_optimization/`，演示与测试全部使用合成数据。

```python
"""最小内核：Ising 购物篮模型下的组合优化（精确枚举 + 模拟退火）。"""

import math
import random


def basket_probabilities(linear, pair, assortment):
    """枚举在售组合 S 下所有购物篮的概率（含空篮）。pair[(i,j)] 需 i<j。"""
    subsets, weights = [()], [0.0]
    for item in sorted(assortment):
        added_s, added_w = [], []
        for subset, weight in zip(subsets, weights):
            coupling = 2.0 * sum(pair.get((min(item, j), max(item, j)), 0.0) for j in subset)
            added_s.append(subset + (item,))
            added_w.append(weight + linear[item] + coupling)
        subsets += added_s
        weights += added_w
    peak = max(weights)
    exps = [math.exp(w - peak) for w in weights]
    total = sum(exps)
    return {s: e / total for s, e in zip(subsets, exps)}


def expected_profit(linear, pair, assortment, margins):
    """R(S)：随机顾客在组合 S 下带来的期望毛利。不是净利润。"""
    if not assortment:
        return 0.0
    return sum(
        p * sum(margins[i] for i in basket)
        for basket, p in basket_probabilities(linear, pair, assortment).items()
    )


def best_assortment(linear, pair, margins, temperatures=800, seed=0):
    """模拟退火：单商品增删邻域，温度按论文的线性接受概率下降。"""
    n = len(linear)
    rng = random.Random(seed)
    scale = max(abs(m) for m in margins) or 1.0
    current = frozenset(range(n))
    current_r = expected_profit(linear, pair, current, margins)
    best, best_r = current, current_r
    temperature = -scale / math.log(0.6)
    for step in range(1, temperatures + 1):
        item = rng.randrange(n)
        candidate = current - {item} if item in current else current | {item}
        candidate_r = expected_profit(linear, pair, candidate, margins)
        if candidate_r > current_r or rng.random() < math.exp((candidate_r - current_r) / temperature):
            current, current_r = candidate, candidate_r
        if current_r > best_r:
            best, best_r = current, current_r
        temperature = -scale / math.log(0.6 + (0.01 - 0.6) * step / temperatures)
    return best, best_r


def main():
    # A 奶瓶(毛利9) B 奶嘴(1) 互补; C 低价奶瓶(2) 替代 A
    linear = [0.9, 0.6, 0.5]
    pair = {(0, 1): 1.0, (0, 2): -1.4}
    margins = [9.0, 1.0, 2.0]
    chosen, profit = best_assortment(linear, pair, margins)
    all_in = expected_profit(linear, pair, frozenset(range(3)), margins)
    alone = expected_profit(linear, pair, frozenset({0}), margins)
    with_b = expected_profit(linear, pair, frozenset({0, 1}), margins)
    print(f"全部上架 {all_in:6.3f} 元/顾客")
    print(f"最优组合 {sorted(chosen)} {profit:6.3f} 元/顾客")
    print(f"B 的边际贡献 {with_b - alone:+.3f}（自身毛利 1.0）")
    print(f"C 的边际贡献 {all_in - with_b:+.3f}（自身毛利 2.0）")
    assert chosen == frozenset({0, 1}), chosen
    assert with_b - alone > 1.0 > all_in - with_b
    print("[✓] 最小内核自检通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置技能**：[[Skill-Bundle-Recommendation-Complementary]]——用共购数据给出互补关系，可作为 θ_ij 的先验或冷启动值；本卡需要它的商品对信号，但最终的 θ 必须用购物篮似然重新估计。
- **延伸技能**：[[Skill-Dynamic-Bundle-Pricing]]——本卡决定「哪些商品同时在售」，该卡决定「打包卖什么价」；先定组合再定价，顺序反了会把替代品捆成一个包。
- **对照技能**：[[Skill-PASTA-Offline-Assortment]]——同为组合优化，但它假设顾客只买一件（MNL）。两者结论在互补品上会分歧；当购物篮平均件数明显大于 1 时以本卡为准，接近 1 时用 PASTA 更稳。

## ⑤ 商业价值评估

**ROI 预估（示例假设，不是论文结果，也不是已验证的客户收益）**

3 个 SKU、单件毛利 9 / 1 / 2 元的合成示例：

| 方案 | 期望毛利（元/顾客） | 相对全上架 |
|---|---|---|
| 全部上架 A+B+C | 8.79 | — |
| 毛利排序基准（前缀扫描，本例落在 k=3） | 8.79 | 0 |
| **Ising 最优 A+B** | **9.25** | **+5.2%** |

同一组数据里，单品毛利与实际边际贡献方向相反：

| 商品 | 自身毛利 | 对组合的边际贡献 |
|---|---|---|
| B 配套奶嘴（互补） | 1.0 | **+2.85** |
| C 低价奶瓶（替代） | 2.0 | **−0.45** |

- 若该小类月访问 60,000 次（每次访问视为一次篮子决策），+0.45 元/顾客 ≈ **+27,200 元/月期望毛利**。
- **这是毛利，不是净利润**，未扣流量成本与固定费用。
- **本表的 θ 与毛利全部是 `BUSINESS_ASSUMPTION`**。论文 §6.1 在其 **n=50 的合成实例**上报告模拟退火平均毛利提升 14.9%、revenue-ordered 9.5%；§4.3 在真实 Bakery 数据上报告的是**拟合改进**而非利润提升。两者都不能直接换算到母婴跨境，也不能当作本卡的预期收益。
- 下架 SKU 还有一次性成本：库存清理、listing 权重损失、广告计划重建，通常需要 2–4 周观察期；上表不含这部分。
- 与示例脚本一致：`example.py` 用同一组参数，并额外打印参数恢复结果（θ_(0,1) 真值 +1.00 → 估计 +1.02）。
- 实施成本：一次性数据准备与建模约 3–5 人日；每月重估一次 θ 约 0.5 人日。**净收益必须用自家毛利口径与访问量重算。**

**实施难度**：⭐⭐⭐⭐☆（4/5）——优化器不难，难在拿到订单级购物篮数据、把毛利算全，以及 SKU 超过 10 个时的参数估计（本实现未覆盖）。

**优先级评分**：⭐⭐⭐☆☆（3/5）——组合决策的收益真实但幅度中等，且需要先有可信的 θ；在没有购物篮数据之前，先做 `Skill-Bundle-Recommendation-Complementary` 的共购分析更划算。

**评估依据**：增量来自「按边际贡献而非单品毛利决定去留」这一条通道；如果品类里商品之间基本独立，本卡退化为按毛利排序，收益趋近于零。判断是否适用，先看平均购物篮件数与该小类的互补关系强度。
