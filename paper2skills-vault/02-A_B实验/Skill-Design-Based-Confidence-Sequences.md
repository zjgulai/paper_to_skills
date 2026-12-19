---
title: 设计型置信序列（Design-Based Confidence Sequences）
doc_type: knowledge
module: 02-A_B实验
topic: design-based-confidence-sequences
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: ai
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill Card: 设计型置信序列

## ① 算法原理

源自抽样调查的随机化推断传统（Fisher–Neyman 的 design-based 分支）：主流 A/B 把用户当成从总体抽样的 i.i.d. 样本，只要求随机分配、不要求抽样，反直觉。估计量是同期效应 CTE 的 running mean：每期逆概率加权后累积平均，半宽 = sqrt(((S·η²+1)/η²)·log((S·η²+1)/α²))/单元格数，按 1/√(nt) 收缩，S 为单元格方差上界之和。Ville 不等式给出渐近 (1−α) 序列，任意停时合法。假设：p 被 ε 夹住、结果有界、估的是同期非累计效应、单元无干扰、方差非消失。降本点：母婴品类同质化，实验是主要差异化手段，先做到「边跑边判」就先拿到下一轮迭代。

## ② 母婴出海应用案例

**场景一：Listing / 价格测试的每日巡检**

- 业务问题：吸奶器、婴儿监视器、推车这类高客单新品，主图或价格带测试要跑 14 天。运营第 2 天看到 CVR 掉了就想停，第 5 天看到涨了又想全量。按固定时点反复做 t 检验，第一类错误会从 5% 抬到几十个百分点；等到第 14 天再看，已经亏了两周流量。
- 数据要求：`unit_id`（用户 ID；若按会话随机化则是 `session_id`，两者不能混写）、`period_id`（天）、`W`（该单元该期实际分配）、`Y`（二值或有界）、`p`（该单元该期分配时点已知的概率）。`p` 的取法取决于分配机制：当期固定比例分流（如 50/50）时 p 是设计常数；但**「后台设置的分流比例」不一定等于实际分配概率**——有资格过滤、预算 pacing、频控或节流时，真实 p 会偏离名义值，必须用实际的分配比例，否则 IPW 有偏。自适应/bandit 分配必须逐次记录条件概率。
- **数据形态要求「每个 (unit, period) 都重新随机分配」**：Assumption 4.3 要求逐单元逐期的条件分配概率被 ε 夹住、远离 0/1。同一批用户每期重新随机（论文的标准面板）、或每天有新用户进入后当场分流，两种都满足；后者要求**每期单元格数相同**（本卡完整实现会拒绝不等长的期，真实新客流量每天不同时需先对齐或改用论文的 staggered 扩展）。**不满足的是「分配一次、之后只观察」**：同一批用户只被分配一次、随后连续观察 14 天时，t>1 的条件分配概率已经退化成 0 或 1，Assumption 2.1 / 4.3 都不成立，**Theorem 4.1 也救不了**。唯一正确的做法是把每个用户在整个窗口内的结果聚合成一次观测，按 Lemma 4.2 的 ATE 处理（相当于 t=1）；要逐日看，就必须每期重新随机。
- **η 的默认值偏保守**：卡片内核算出的 η² 是「单序列、每期单位方差」归一化下的最优点。面板有 n 个单元时最优点约小 n·σ² 倍，用默认值只会让区间更宽、停得更晚（本卡的停时数字因此是保守上界）。要在面板上取最窄，把 `t_star` 传成 `n × t_star × σ²`（σ² 为单个单元格的方差；取不到就保持默认，只是区间更宽）。
- **不要把 geo 市场混作用户级 unit**——市场通常只有几个到几十个，方差结构完全不同；switchback 的每个时段是一个 cell，走的是单序列口径，不要与用户级 unit_id 混在同一张表里。
- 预期产出：每天一条区间 `[L_t, U_t]` 与一个动作（停并回滚 / 停并放量 / 停 / 继续）；停时不需要事前约定看几次。**样本量要按置信序列算，不能套固定时点检验的公式**：CVR 8%、每期 5,000 用户（2,500/臂/天）时，10 seed 实测中位停时为——有害 −2pp 约 11 天、无差异约 15 天（判「停」）、+1.5pp 约 19 天。同样的 δ_gain=0.8pp 若真效应只有 +0.8pp，120 期内基本停不下来：**δ_gain 是决策阈值，不是「14 天内一定检得出」的承诺**。
- 业务价值：把「什么时候可以停」从人的判断变成事前写死的规则，早停的每一天都是省下的流量。

**场景二：多市场滚动上线的统一口径**

- 业务问题：同一套改法在 DE / US / JP 分批上线（例如纸尿裤的尺码表改版），每个市场各自看数、各自决定停不停，最后无法横向比较，也无法解释为什么某个市场提前停了。
- 数据要求：在场景一基础上增加 `market` 字段用于**分组汇报**，单元仍然是用户/会话；各市场的指标定义与归因窗口必须一致。**不能把市场本身当作 unit**：DE/US/JP 只有 3 个市场，区间宽度会到几十个百分点，判不了 1pp 级效应；粗算下即使 50 个市场，14 天的半宽仍有几个百分点（量级估算，未做回执）。
- 预期产出：按市场分组的置信序列与动作，以及「哪些市场已经可以判、哪些还要继续」的清单。**多个市场各跑一条 95% 序列属于多重比较**：3 个市场的族系覆盖只有约 86%，市场越多越低。要么按市场数分摊 α（Bonferroni），要么明确「各市场独立判断、不合并成总体结论」。
- 业务价值：让分批上线有一致的停时口径，而不是谁先看到显著谁先动。

**三轨验证（两个场景都适用）**

- 成本验证：早停省的是流量成本，但要计入「样本不足导致误判」的代价；`δ_harm` 与 `δ_gain` 必须由业务亏损与最小可感知增益反推，不能拍脑袋。
- 合规验证：实验分流要符合平台规则与消费者权益要求；不得对同一批用户重复分配造成体验伤害。
- 风险验证：**禁止把 CTE 当累计效应**。一次性活动（大促、单次投放）不能用本卡做「永久放量」决策；单元间存在干扰（同品类共享预算、跨 ASIN 蚕食）时必须先粗化单元（switchback 按时间段聚合）；重尾指标（GMV、客单价）会让方差上界极宽、区间失去决策价值，应改用二值或有界指标。

## ③ 代码模板

最小决策内核（标准库即可运行）。下方是**独立实现，不是论文复现**：只实现 asymptotic 档（Theorem 4.1 / Lemma 4.2 / Theorem 4.3）与 Appendix F 的 η 选择，未实现 exact 置信序列、协变量降方差，也不支持每期单元数变化的 staggered adoption（遇到某期单元数与首期不同会直接报错（完整实现与下面的内联内核都会））。完整实现（含逐前缀 time-uniform 覆盖率的蒙特卡洛自检、43 项单元测试）见 `paper2skills-code/ab_testing/design_based_confidence_sequences/`。

```python
"""最小内核：随时可看的置信序列 + 停/继续决策。"""

import math


def lambert_w_minus_one(z):
    """W₋₁(z)，用于 Appendix F 的 η 选择；定义域 [-1/e, 0)。"""
    log_neg = math.log(-z)
    w = log_neg - math.log(-log_neg)
    for _ in range(100):
        ew = math.exp(w)
        step = (w * ew - z) / (ew * (w + 1.0))
        w -= step
        if abs(step) < 1e-14:
            break
    return w


def eta_squared(alpha=0.05, t_star=10):
    """Appendix F 的 η²（单序列、每期单位方差归一化下的最优点）。"""
    # 注意是 -α²/e 而不是 -α²·e：论文按每期单位方差归一，S=t* 时由一阶条件解出
    return (-lambert_w_minus_one(-(alpha ** 2) / math.e) - 1.0) / t_star


def ipw(treated, outcome, propensity):
    """单个 (单元, 期) 的逆概率加权增量估计。"""
    return outcome / propensity if treated else -outcome / (1.0 - propensity)


def variance_bound(treated, outcome, propensity):
    """Theorem 2.1 的方差上界：不可同时观测的 Y(1)Y(0) 用 a²+b²≥2ab 换掉。"""
    return outcome ** 2 / (propensity ** 2 if treated else (1.0 - propensity) ** 2)


class ConfidenceSequence:
    def __init__(self, alpha=0.05, eta2=None, t_star=10):
        self.alpha = alpha
        self.eta2 = eta_squared(alpha, t_star) if eta2 is None else eta2
        self.est = 0.0
        self.var = 0.0
        self.cells = 0
        self.last_n = 0

    def update(self, estimates, variances):
        if len(estimates) != len(variances):
            raise ValueError("estimates and variances must align")
        if self.last_n and len(estimates) != self.last_n:
            raise ValueError("every period must have the same number of units")
        self.last_n = len(estimates)
        self.est += math.fsum(estimates)
        self.var += math.fsum(variances)
        self.cells += len(estimates)
        scaled = self.var * self.eta2 + 1.0
        half = math.sqrt(scaled / self.eta2 * math.log(scaled / self.alpha ** 2)) / self.cells
        estimate = self.est / self.cells
        return estimate, estimate - half, estimate + half


def decide(lower, upper, delta_harm, delta_gain, period, t_min=5):
    """区间 → 动作。t_min 之前不下结论。"""
    if period < t_min:
        return "continue"
    if upper < -delta_harm:          # 整个区间都在可接受损失之下
        return "stop_rollback"
    if lower > delta_gain:
        return "stop_scale"
    if lower > -delta_harm and upper < delta_gain:
        return "stop_futile"
    return "continue"


def main():
    seq = ConfidenceSequence(alpha=0.05)
    # 每期 2000 个单元，真实效应 CVR 8% → 6%
    n, effect = 2000, -0.02
    import random
    rng = random.Random(0)
    for period in range(1, 15):
        est, var = [], []
        for _ in range(n):
            treated = rng.random() < 0.5
            rate = 0.08 + (effect if treated else 0.0)
            y = 1.0 if rng.random() < rate else 0.0
            est.append(ipw(treated, y, 0.5))
            var.append(variance_bound(treated, y, 0.5))
        estimate, lo, hi = seq.update(est, var)
        action = decide(lo, hi, 0.010, 0.008, period)
        print(f"第 {period:2d} 期  {estimate:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {action}")
        if action != "continue":
            break
    assert action == "stop_rollback", action
    print("[✓] 最小内核自检通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置技能**：[[Skill-AB-Experimental-Design]]——随机化与分层设计。**注意它教的样本量公式是固定时点检验的，不能直接套到本卡**：置信序列的样本量要按 ② 的实测停时估，两者不是一回事。
- **替代／对照**：[[Skill-Sequential-AB-Testing]]——alpha-spending（Pocock / O'Brien-Fleming）要求事前规定看几次；本卡是 anytime-valid。能事前定好看几次就用它，定不下来才用本卡，**不是前置关系**。
- **延伸技能**：[[Skill-Switchback-Experiment-Design]]——它负责切分与遗留效应设计。推断侧走 Theorem 4.1 的单序列版：把每个时段当一个 cell（每期 1 个观测），论文的鞅论证本身就处理了跨期序列相关。**不要**把多个时段的用户当作互相独立的 cell 直接求和，那会低估方差；也不要「按用户把跨期结果聚合成一次观测」——switchback 里同一用户在不同时段经历了不同处理，聚合后没有单一的 W_i。
- **对照技能**：[[Skill-Geo-Incrementality-DML]]——它输出的是**单个**增量估计（不是逐期 cell 序列）；geo 数量通常只有几十个，直接喂进本卡区间会极宽。**概念相关，但不是现成配方。**
- **可组合**：[[Skill-CUPED-Variance-Reduction]]——先用 CUPED 降低每期结果的方差，再喂进本卡的序列，区间会更窄、停得更早；两者作用在不同层（降方差 vs 控错误率），可以叠加。

## ⑤ 商业价值评估

**ROI 预估（示例假设，不是论文结果，也不是已验证的客户收益）**

合成示例（每期 5,000 用户、50% 处理、α=0.05、δ_harm=1.0pp、δ_gain=0.8pp、t_min=5），10 个种子的停时分布：

| 场景 | 中位停时 | 范围 | 动作 |
|---|---|---|---|
| 有害 CVR 8%→6.0% | 10.5（表中取整 11） | 5–21 | 停并回滚 |
| 无效 CVR 8%→8.0% | 15 | 13–35 | 停（落在无差异带内） |
| 有效 CVR 8%→9.5% | 19 | 5–25 | 停并放量 |

- 单 seed 结果会明显偏离中位数，**不要把某一次跑出来的期数当承诺**。
- 有害场景按 14 天计划跑满：中位在第 10.5 天停，省下 3.5 天 × 2,500 处理组用户/天 = **8,750 处理组用户-天**（对照组不受损，不能把 5,000 全算进去）。按数据生成的真实效应 −2.0pp（不是单次停时估计；10 seed 停时估计均值约 −1.99pp）≈ 175 单，客单 180 元 ≈ **3.2 万元 GMV**，毛利 30% 约 **0.95 万元**。
- 该数字假设效应在剩余天数**保持不变**；若 CTE 衰减（新品 novelty 消退），实际损失更小，但也说明**不能用前期 CTE 判断长期放量**。
- **这是毛利口径的示意，不是净利润**；未扣实验平台成本、误判（假停）代价、以及上一条说的等待成本。
- 论文的 Netflix 案例（约第 70 个单位检出显著负效应、约第 80 个确认至少 5% 损害、最终约 −20%）只作方法可行性证据，不能换算成母婴跨境收益。
- **口径**：停时来自合成模拟（`SIMULATION`，seeds 0–9）；金额参数（客单 180 元、毛利 30%、每期 5,000 用户）是 `BUSINESS_ASSUMPTION`。
- 实施成本（`BUSINESS_ASSUMPTION`）：一次性接入约 3–5 人日（未给人力单价）；每轮实验配置约 0.5 人日。
- **这张表只算了有害场景的收益**。无差异场景中位 15 天、有效场景中位 19 天，都超过 14 天计划——多等的天数有成本，本表没有扣。要判断「几次实验能收回接入成本」，还需要有害实验的发生频率，本卡没有这个数据。

**实施难度**：⭐⭐⭐☆☆（3/5）——公式与代码不复杂。难点在于**分配机制**：当期固定比例分流时 `p` 由设计给出，接入容易；分层或不等概率分流的 `p` 也能由设计按层/单元直接给出；只有自适应/bandit 分配才依赖历史、必须逐次记录条件概率。**完全拿不到 `p` 时本卡不适用**——没有 `p` 连 IPW 估计和方差上界都算不出来。

**优先级评分**：⭐⭐⭐⭐☆（4/5）——实验天天看是普遍行为，误停的代价直接体现为流量浪费；但前提是 `p` 可得，否则不要用。

**评估依据**：增量来自两条通道：早停省下的负效应暴露、以及避免「看到显著就停」带来的假阳性上线。两条都依赖分配时点已知的 `p`；完全拿不到 `p` 时连 IPW 与方差上界都算不出来，**本卡不适用**，不是退化成普通区间。
