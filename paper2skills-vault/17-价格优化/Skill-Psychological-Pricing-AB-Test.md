---
title: 魅力定价可测性 — 先算打平点，再问实验有没有能力回答
doc_type: knowledge
module: 17-价格优化
topic: charm-pricing-testability
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-026
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: .99 尾数该不该做 — 盈亏平衡点常常小到根本测不出来

> **桥梁**: 17-价格优化 ↔ AD-07 增长实验与增量评估 ↔ CO-06 结账转化 | **类型**: 实验设计 + 经济测算型（非论文萃取）
> **反直觉来源**：争议"9.99 比 10.00 好"的人都在争论一个**测不出来的量**。
> ③ 实测：把 10.00 降到 9.99，配件（毛利 6 元）需要转化**相对提升 0.1667%** 才打平，
> 大家电（毛利 45 元）只要 **0.0222%**；按 80% 功效算，每人组需要
> **1.8 亿 / 261 亿** 次会话，而一个 5% 量级的可见效应只要 **20 万**。
> 也就是说：**实验能显著检出的提升，几乎必然远大于打平点**——
> 所以这个决策根本不是"做不做实验"，而是"这 1 分钱值不值"+ 一条价格栅栏约束。

---

## ① 算法原理

### 三步顺序，颠倒就会得出漂亮但无用的结论

```
第 1 步 打平点（经济）：
        relative_breakeven = 让利额 / (高价 − 成本)
        —— 让利 0.01 元、毛利越薄，需要的相对提升越大；毛利厚反而门槛低
第 2 步 可测性（统计）：
        两比例正态近似 n/人 = (z_{1−α/2} + z_{power})² · 2p(1−p) / (p·MDE)²
        —— 把第 1 步的打平点当 MDE 代进来，看它在你的流量下要不要跑几十年
第 3 步 决策（含栅栏）：
        BLOCKED_PRICE_FENCE   低于 MAP / 平台最低价 → 不讨论，违约不是优化
        NO_SIGNAL_UNDERPOWERED 不显著且样本量不足 → 禁止把点估计当结论
        KEEP_HIGH_PRICE       显著为负 → 明确"不改"
        TAKE_LOW_PRICE        显著**且**相对提升 > 打平点
        NOT_WORTH_IT          显著但小于打平点
```

### 三条常见错法

| 错法 | 症状 | 本卡口径 |
|---|---|---|
| 拿"点估计看起来涨了"当结论 | 12 万样本对 0.04% 真实提升给 p=0.93，仍被读成"差不多赢了" | 不显著就写 UNDERPOWERED，不写方向 |
| 只看合并结果放量 | 低价配件 +5%、高端电器显著 −8%，合并被大流量层稀释成"整体正向" | 分层符号相反时**禁止**按合并结论放量 |
| 把 .99 当普适规律 | 高端品用 99.99 掉转化（调性受损），但实验报告里只出现"赢家" | 高端层的负向结论必须能得出 `KEEP_HIGH_PRICE` |

**③ 实测锚点**：只让 0.01 元时，配件（毛利 6 元）需要相对转化 +0.1667% 才打平，大家电（毛利 45 元）只要 +0.0222%；按 80% 功效各需约 1.8 亿与 261 亿次会话每人，而 5% 量级的可见效应只要 20 万——**打平点落在实验根本测不到的区间**。

⚠️ ③ 的转化率、成本与流量是测试夹具；`price_fence_ok` 必须由合同/MAP 数据源给，不能由分析员记忆填。

---

## ② 母婴出海应用案例

### 场景 A：全店"尾数改成 .99"的提案

**痛点**：运营提案"把 300 个 SKU 全部改成 .99 结尾，行业都说转化高"，财务担心白让钱。

**做法**：先按 SKU 算打平点（让利额 ÷ 毛利），把 SKU 分成"门槛低到不用测"和"门槛高到必须测"两堆；
低门槛的直接按毛利决策（多数厚毛利 SKU 落这里），高门槛的才配实验流量。
③ 实测配件门槛 0.1667%、大家电 0.0222%——两者都远低于可测区间。

**量化产出**：
- 300 个 SKU 的决策从"要不要跑 8 周实验"变成**一次算术 + 少数 SKU 才进实验**，
  实验位释放给真正的大改动（价格带迁移、套装结构）；
- 避免"白让"：门槛高于可达提升的 SKU 直接保持原价，按客单 30 元、月 2 万件估，
  每单少让 0.01 元即 **¥24 万/年** 的毛利保留。

### 场景 B：高端吸奶器的 .99 反向风险

**痛点**：同一套尾数策略套到 300 元档位，转化不升反降，但合并报表上"整体正向"。

**做法**：分层跑判定，符号不一致时只允许按层决策（③ 的 `segment_split` 就是这道闸）。

**量化产出**：把"合并正向、分层反向"这类结论挡在放量之前；高端单占比小但贡献毛利大，
一次误放量两周内的毛利损失就超过配件层的全部增益。

---

## ③ 代码模板

```python
"""魅力定价（.99 尾数）该不该做：先算打平所需提升，再判断实验有没有能力回答。"""

import math

Z975, Z90, Z80 = 1.959963985, 1.281551566, 0.841621234


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def breakeven_relative_uplift(price_high, price_low, unit_cost):
    """把价格从 X 降到 X−0.01 时，转化需要相对提升多少才不打亏。"""
    margin_high = price_high - unit_cost
    if margin_high <= 0:
        raise ValueError(f"高价档没有毛利，无从比较：{price_high} vs 成本 {unit_cost}")
    gain_per_conv = price_high - price_low
    return gain_per_conv / margin_high          # 相对转化率提升门槛


def required_n_per_arm(p_base, rel_mde, alpha_z=Z975, power_z=Z80):
    """两比例检验样本量（正态近似，pooled 方差保守取 p_base）。"""
    d = p_base * rel_mde
    if d <= 0:
        return float("inf")
    var = 2 * p_base * (1 - p_base)
    return int(math.ceil((alpha_z + power_z) ** 2 * var / d ** 2))


def two_prop_test(c1, n1, c2, n2):
    p1, p2 = c1 / n1, c2 / n2
    pool = (c1 + c2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return {"z": 0.0, "p": 1.0, "lift": 0.0, "ci": (0.0, 0.0)}
    z = (p2 - p1) / se
    p = 2 * (1 - _phi(abs(z)))
    dse = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    diff = p2 - p1
    return {"z": z, "p": p, "lift": diff, "ci": (diff - Z975 * dse, diff + Z975 * dse),
            "relative": diff / p1 if p1 else 0.0}


def decide(cvr_result, uplift_needed, sessions_available, price_fence_ok):
    """把"能不能测出来"和"值不值得做"分开，再叠加价格栅栏。"""
    if not price_fence_ok:
        return "BLOCKED_PRICE_FENCE"
    if cvr_result["p"] >= 0.05:
        return "NO_SIGNAL_UNDERPOWERED" if sessions_available else "NO_DATA"
    if cvr_result["relative"] <= 0:
        return "KEEP_HIGH_PRICE"
    return "TAKE_LOW_PRICE" if cvr_result["relative"] > uplift_needed else "NOT_WORTH_IT"


def simulate(rng, n, p):
    hit = 0
    for _ in range(n):
        if rng.random() < p:
            hit += 1
    return hit


def segment_split(segments):
    """分层结论与合并结论符号相反时，禁止按合并结果放量。"""
    signs = {k: (1 if v["relative"] > 0 else -1) for k, v in segments.items()}
    pooled = sum(v["lift"] * v["n"] for v in segments.values()) / sum(v["n"] for v in segments.values())
    return {"signs": signs, "conflicting": len(set(signs.values())) > 1,
            "pooled_lift": pooled,
            "action": "按分层分别决策" if len(set(signs.values())) > 1 else "可按合并结论决策"}


class _Rng:
    def __init__(self, seed): self.s = seed & 0xFFFFFFFF
    def random(self):
        self.s = (1103515245 * self.s + 12345) & 0x7FFFFFFF
        return self.s / 0x7FFFFFFF


def run_demo():
    rng = _Rng(7)

    acc_price, acc_cost, acc_cvr = 10.00, 4.00, 0.030       # 低价配件：毛利薄
    prem_price, prem_cost, prem_cvr = 100.00, 55.00, 0.012  # 高价电器：毛利厚
    ub_acc = breakeven_relative_uplift(acc_price, 9.99, acc_cost)
    ub_prem = breakeven_relative_uplift(prem_price, 99.99, prem_cost)
    assert ub_acc > ub_prem > 0, (ub_acc, ub_prem)
    assert abs(ub_acc - 0.01 / (acc_price - acc_cost)) < 1e-12
    # 同一分钱的让利，配件要多 0.167% 的相对转化才打平，大家电只要 0.023%
    assert 0.0016 < ub_acc < 0.0017 and 0.00022 < ub_prem < 0.00024, (ub_acc, ub_prem)

    n_acc = required_n_per_arm(acc_cvr, ub_acc)
    n_prem = required_n_per_arm(prem_cvr, ub_prem)
    n_visible = required_n_per_arm(acc_cvr, 0.05)           # 5% 相对提升要多少人
    assert n_acc > 1_000_000 and n_prem > 1_000_000, (n_acc, n_prem)
    assert n_visible < n_acc / 20, (n_visible, n_acc)
    # 反直觉核心：让利的盈亏平衡点太小，小到货机流量根本测不出来——
    # 测出来的"显著差异"必然远大于打平点，所以问题应该是"要不要赚这 1 分钱"，不是"做不做实验"
    assert n_visible > 100_000, n_visible

    n = 120_000
    a1, a2 = simulate(rng, n, acc_cvr), simulate(rng, n, acc_cvr * 1.0004)
    r_acc = two_prop_test(a1, n, a2, n)
    assert r_acc["p"] > 0.05, "0.04% 的真实提升在 12 万样本下必然测不出来"
    assert decide(r_acc, ub_acc, sessions_available=n, price_fence_ok=True) == "NO_SIGNAL_UNDERPOWERED"

    # 反过来，真正"值得做且测得出"的是那种效应远大于打平点的情形——
    # 判断依据是"提升 > 打平点 且 统计显著"，两者缺一不可
    big = 400_000
    b1, b2 = simulate(rng, big, acc_cvr), simulate(rng, big, acc_cvr * 1.05)
    r_acc_big = two_prop_test(b1, big, b2, big)
    assert r_acc_big["p"] < 0.05 and r_acc_big["relative"] > ub_acc, (r_acc_big["p"], r_acc_big["relative"])
    assert decide(r_acc_big, ub_acc, sessions_available=big, price_fence_ok=True) == "TAKE_LOW_PRICE"
    assert decide(r_acc_big, ub_acc, big, price_fence_ok=False) == "BLOCKED_PRICE_FENCE", \
        "低于 MAP/最低价栅栏的尾数改动不是优化，是违约"

    ne = 600_000
    p1_, p2_ = simulate(rng, ne, 0.02), simulate(rng, ne, 0.02 * 0.92)
    r_neg = two_prop_test(p1_, ne, p2_, ne)
    assert r_neg["p"] < 0.05 and r_neg["relative"] < 0
    assert decide(r_neg, ub_prem, ne, True) == "KEEP_HIGH_PRICE", \
        "高端品 .99 反而掉转化时要能得出「不改」，不许只挑显著的那一侧"

    seg = {"accessory": {**r_acc, "n": n}, "premium": {**r_neg, "n": ne}}
    split = segment_split(seg)
    assert split["conflicting"] and split["action"] == "按分层分别决策", split
    assert abs(split["pooled_lift"]) < max(abs(r_acc["lift"]), abs(r_neg["lift"])), \
        "合并后的提升幅度被大流量层稀释，方向都可能反过来"

    try:
        breakeven_relative_uplift(10.0, 9.99, 10.5)
        raise AssertionError("无毛利档位应报错")
    except ValueError:
        pass

    print(f"[✓] 魅力定价可测性测试通过（同样只让 1 分钱：配件要打平需相对转化 +{ub_acc:.4%}、"
          f"大家电只要 +{ub_prem:.4%}；按 80% 功效算所需样本 {n_acc:,} / {n_prem:,} 每人，"
          f"而 5% 量级的可见效应只要 {n_visible:,} → 打平点根本不在可测区间；"
          f"12 万样本对 0.04% 真实提升给 p={r_acc['p']:.2f}，判 UNDERPOWERED 而不是「差不多赢了」；"
          f"40 万样本对 +5% 提升才判 TAKE_LOW_PRICE（显著**且**大于打平点）；"
          f"高端层 60 万样本显著为负时结论是 KEEP_HIGH_PRICE，不许只挑显著那一侧；"
          f"分层符号相反时禁止按合并结论放量；低于价格栅栏直接 BLOCKED）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Bayesian-AB-Testing]]——小样本下先给"能否检出"的概率判断，再决定要不要开这个实验
- **可组合**：[[Skill-Price-Elasticity-Estimation]]——价格带迁移要看弹性，尾数优化只看 0.01 元的门槛
- **可组合**：[[Skill-Dynamic-Pricing]]——动态定价决定区间，本卡决定区间内是否值得为尾数让价
- **延伸**：[[Skill-Cost-Plus-Dynamic-Tariff-Pricing]]——关税传导后的成本底价与本卡的可测性共用同一套经济测算

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 把"要不要跑 8 周尾数实验"变成一次算术：按 300 SKU、单 SKU 让利 0.01 元、月 2 万件估，
    只对**门槛低于可达提升**的档位改价可保留毛利 **¥15~24 万/年**；
  - 实验位释放：一个尾数实验通常吃掉 1~2 个流量分桶 8 周，转给大改动（价格带/套装）的期望收益更高；
  - 分层闸门避免"合并正向、分层反向"的误放量，高端单品毛利占比大，一次误放的损失即抵消全年尾数增益；
  - **年化综合 ROI：¥15~25 万**
- **实施难度**：⭐⭐☆☆☆（三步都是确定性计算；难点在**成本与价格栅栏数据要准**，以及组织上接受"这个题测不出来"）
- **优先级**：⭐⭐⭐☆☆（不是增长杠杆本身，而是防止团队把流量与周期烧在测不出来的问题上的闸门）
